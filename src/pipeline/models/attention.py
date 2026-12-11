"""One transformer over the rounds of every source: the prediction model (B).

The same inputs as the AttentionMoE (:mod:`.tokens`: the same history rows, candidate rows, person row,
access counts and market columns) and the same pieces, but no source is kept apart and the score is
free: B - AttentionMoE is what keeping the sources apart costs.

- **Context**: the rows of person, org and network together (each token plus its source's embedding),
  after a ``[SUM]`` row that also carries the person row, through ``layers`` blocks of attention on the
  column (with the time bias) and on the row (:class:`.tokens.History`): the rows of one source see the
  others'.
- **Candidate**: its cells (``row_layers``, shared with the history rows). The market shares m, through a
  linear map, are added to its ``[ROW]`` token (when the market is active), and the popularity g(c) is read
  from that token (:class:`.tokens.Popularity`): what the round is and the market, never the access, the
  histories or the person. Then the access counts of the active sources (``prior_network`` with the
  network, ``prior_org`` with the org) are added to the ``[ROW]`` token, and every cell passes through an
  MLP, q; each cell of q attends to the same column of the context (:func:`.tokens.column_readout`), never
  to the other candidates: a.
- **Score**: an MLP (3d -> d -> 1, GELU) of [mean a | mean a * q | u] (the means over the candidate's cells,
  u the person) plus g(c). The only term of the candidate alone is g(c), one number per candidate; q
  enters only with the readout. Unlike the AttentionMoE, the score is free to combine readout and person.

Trained with a softmax over each event's training candidates (``candidates.train_sampler``), one example per
chosen round, the event's other chosen rounds left out, weighted 1/n so that every event weighs 1. The epoch
count is chosen by NDCG@10 on the last ``early_stopping_quarters`` quarters of the training events (trained on the
others), then the model is trained again on all of them for that many epochs: the validation set is
never seen. Ablations drop the rows of a source (the market: its shares and their linear map, so g reads
the ``[ROW]`` token alone; the network: also ``prior_network``; the org: also ``prior_org``). Runs on the GPU
when there is one.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import polars as pl
import torch
from torch import nn

from pipeline.features.candidate import PRIORS
from pipeline.histories import SOURCES
from pipeline.models.base import ChoiceData
from pipeline.models.tokens import (
    PERSON_CATEGORICAL,
    PERSON_NUMERIC,
    TOKEN_SOURCES,
    Cells,
    History,
    MultiHead,
    Popularity,
    RoundTokenizer,
    alone,
    chosen_pairs,
    column_readout,
    eval_step,
    event_weights,
    ndcg_at_10,
    row_tokens,
)

log = logging.getLogger(__name__)


class _Net(nn.Module):
    def __init__(self, tok: RoundTokenizer, active, d, layers, row_layers, heads, dropout):
        super().__init__()
        self.categorical, self.numeric = tok.categorical, tok.numeric
        self.priors = [s for s in PRIORS if s in active]  # the access counts of the active sources
        T = 1 + len(self.categorical) + len(self.numeric)
        self.cells = Cells(tok.cat_sizes, tok.edges, d, row_layers, heads, dropout)
        self.src = nn.Embedding(len(TOKEN_SOURCES), d)
        self.context = History(T, d, heads, layers, dropout, len(tok.edges["years_before"]) - 1)
        self.popularity = Popularity(tok.n_market, d, "market" in active)
        self.cand = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        self.read = MultiHead(d, heads, dropout)
        self.out = nn.Sequential(nn.Linear(3 * d, d), nn.GELU(), nn.Linear(d, 1))

    def forward(self, b):
        one = torch.ones(b["U_cat"].shape[0], 1, dtype=torch.bool, device=b["U_cat"].device)
        u = {k: v.unsqueeze(1) for k, v in b.items() if k.startswith("U_")}
        user = row_tokens(self.cells, u, "U_", one, PERSON_CATEGORICAL, PERSON_NUMERIC)[0][:, :, 0]  # (B, 1, d)
        h, _ = row_tokens(self.cells, b, "H_", b["H_mask"], self.categorical, self.numeric)
        h = h + self.src(b["H_src"]).unsqueeze(2)
        years = b["H_num"][..., self.numeric.index("years_before")]
        x, bias = self.context(h, years, b["H_mask"], self.cells.edges_years_before, extra=user)
        c, on = row_tokens(self.cells, b, "C_", b["C_mask"], self.categorical, self.numeric)
        on[..., 0] = True
        row, g = self.popularity(c[:, :, 0], b["C_mkt"])  # g before the access counts
        for s in self.priors:
            row = row + self.cells.numeric_cell(f"prior_{s}", b[f"C_prior_{s}"])
        q = self.cand(torch.cat([row.unsqueeze(2), c[:, :, 1:]], 2))
        a = column_readout(self.read, q, x, bias)
        w = on.unsqueeze(-1).float()
        mean = lambda z: (z * w).sum(2) / w.sum(2)  # noqa: E731  over the candidate's cells
        s = self.out(torch.cat([mean(a), mean(a * q), user.expand(-1, q.shape[1], -1)], -1)).squeeze(-1) + g
        return s.masked_fill(~b["C_mask"], float("-inf"))


class AttentionRanker:
    def __init__(
        self,
        d_model: int = 64,
        layers: int = 2,
        row_layers: int = 1,
        heads: int = 4,
        dropout: float = 0.1,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 64,
        max_epochs: int = 8,
        early_stopping_quarters: int = 4,
        ple_bins: int = 8,
        seed: int = 0,
        name: str = "Attention",
        device: str | None = None,
    ):
        if d_model % heads:
            raise ValueError("d_model must be a multiple of heads")
        self.d, self.layers, self.row_layers, self.heads, self.dropout = d_model, layers, row_layers, heads, dropout
        self.lr, self.weight_decay, self.batch_size = lr, weight_decay, batch_size
        self.max_epochs, self.early_stopping_quarters = max_epochs, early_stopping_quarters
        self.ple_bins = ple_bins
        self.seed, self.name = seed, name
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.active: tuple[str, ...] = SOURCES
        self.epochs = 0
        self.net: _Net | None = None

    # ------------------------------------------------------------------ training

    def _batch(self, t: dict[str, Any], idx: np.ndarray, pos: np.ndarray | None = None) -> dict[str, torch.Tensor]:
        """The arrays of events ``idx`` on the device; with ``pos``, one example per chosen round (the event's
        other chosen rounds are not candidates: :func:`.tokens.alone`)."""
        b = {}
        for k, v in t.items():
            if k[:2] in ("H_", "C_", "U_"):
                x = torch.from_numpy(v[idx])
                b[k] = (x.long() if x.dtype == torch.int32 else x).to(self.device)
        return b if pos is None else alone(b, torch.from_numpy(pos).to(self.device))

    def _predict(self, t: dict[str, Any], idx: np.ndarray | None = None, pos: np.ndarray | None = None) -> np.ndarray:
        """The scores of events ``idx`` (default all; with ``pos``, the examples of :meth:`_batch`)."""
        self.net.eval()
        idx = np.arange(len(t["C_mask"])) if idx is None else idx
        if not len(idx):
            return np.zeros((0, t["C_mask"].shape[1]), np.float32)
        step = eval_step(self.batch_size, t["C_mask"].shape[1])
        with torch.no_grad():
            return np.concatenate(
                [
                    self.net(self._batch(t, idx[i : i + step], None if pos is None else pos[i : i + step]))
                    .float()
                    .cpu()
                    .numpy()
                    for i in range(0, len(idx), step)
                ]
            )

    def _ndcg(self, t: dict[str, Any], events: np.ndarray) -> float:
        """NDCG@10 of ``events``, all their chosen rounds among the candidates (:func:`.tokens.ndcg_at_10`)."""
        return ndcg_at_10(self._predict(t, events), t["C_chosen"][events], t["C_mask"][events])

    def _train(self, t: dict[str, Any], idx: np.ndarray, epochs: int, check: np.ndarray | None = None) -> list[float]:
        """A new net trained for ``epochs`` on the examples ``idx`` (of :func:`.tokens.chosen_pairs`: one per
        chosen round, the event's other chosen rounds left out, weighted 1/n so that every event weighs 1:
        :func:`.tokens.event_weights`); the NDCG@10 of the events ``check`` after each epoch."""
        E, P = chosen_pairs(t)
        w = event_weights(t, E)
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self.net = _Net(self.tok, self.active, self.d, self.layers, self.row_layers, self.heads, self.dropout).to(
            self.device
        )
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        curve = []
        for epoch in range(epochs):
            self.net.train()
            total = 0.0
            for b in np.array_split(rng.permutation(idx), max(1, len(idx) // self.batch_size)):
                y = torch.from_numpy(P[b]).to(self.device)
                wb = torch.from_numpy(w[b]).to(self.device)
                ce = nn.functional.cross_entropy(self.net(self._batch(t, E[b], P[b])), y, reduction="none")
                loss = (ce * wb).sum() / wb.sum()
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += loss.item() * len(b)
            if check is not None and len(check):
                curve.append(self._ndcg(t, check))
            msg = f", NDCG@10 {curve[-1]:.4f}" if curve else ""
            log.info("%s epoch %d: loss %.4f%s", self.name, epoch + 1, total / max(len(idx), 1), msg)
        return curve

    # ------------------------------------------------------------------ Ranker

    def fit(self, train: ChoiceData, val: ChoiceData | None, active_sources: tuple[str, ...] = SOURCES) -> None:
        if train.events.height == 0:
            raise ValueError("AttentionRanker: no training events")
        self.active = tuple(s for s in SOURCES if s in active_sources)
        self.tok = RoundTokenizer(self.ple_bins)
        self.tok.learn(train)
        t = self.tok.stack(
            [self.tok.encode(b, self.active, with_label=True) for b in train.sampled_batches() if b.events.height]
        )
        self.tok.learn_priors(t)
        E, _ = chosen_pairs(t)
        keep = np.arange(len(E))
        quarter = t["quarter"][E]
        last = sorted(set(quarter))[-self.early_stopping_quarters :] if self.early_stopping_quarters else []
        inner = keep[np.isin(quarter, last)]
        if len(last) and len(inner) < len(keep):
            curve = self._train(t, keep[~np.isin(keep, inner)], self.max_epochs, check=np.unique(E[inner]))
            self.epochs = int(np.argmax(curve)) + 1
        else:
            self.epochs = self.max_epochs
        log.info("%s: %d epochs, trained on %d chosen rounds", self.name, self.epochs, len(keep))
        self._train(t, keep, self.epochs)

    def score(self, data: ChoiceData) -> pl.DataFrame:
        if self.net is None:
            raise ValueError("AttentionRanker: fit first")
        t = self.tok.encode(data, self.active, with_label=False)
        s = self._predict(t)
        r = t["rows"].sort("row")
        return data.candidates.select("event_id", "round_id").with_columns(
            pl.Series("score", s[r["e"].to_numpy(), r["pos"].to_numpy()], dtype=pl.Float64)
        )
