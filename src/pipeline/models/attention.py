"""One transformer over the rounds of every source: the prediction model (B).

**Tokens are cells** (:mod:`.tokens`, shared with :mod:`.neural_moe`): every cell of a row is a token, its
value's embedding plus its column's embedding; attention runs first inside a row (one summary token per
row) and then across the rows of an event.

- A **history row** is a past round of the person, the org or the network (date < ``cut``; all the
  past with ``history_years: null``, the ``max_len`` most recent per source). Its cells: sector,
  stage, country, path, lead (categories); amount, company age, team size, years before the cut
  (numbers: piecewise linear encoding on ``ple_bins`` bins from training quantiles, a learned vector
  when missing); one cell per co-investing org (the orgs with at least ``min_investor_rounds`` rounds
  before the last training cut, at most ``max_investors`` per round: leads first, then the most active).
- The **person row**: :func:`event_features` (numbers and categories), tokenized the same way.
- A **candidate row**: the same cells as a history row, without lead and years before the cut, and
  with the orgs of its company's rounds dated before the cut as cells (never the investors of the
  candidate round itself, which is the answer).

The person row and the history rows (each with its source's embedding) go through a transformer
encoder; each candidate row attends to the result and a small network gives its score. The market is
a summary of the candidate (the market match columns of
:func:`pipeline.features.match.match_features`; ~13,000 rounds per event). Trained with a softmax over
each event's training candidates (``candidates.train_sampler``).

The epoch count is chosen on the last ``early_stopping_quarters`` quarters of the training events
(trained on the others), then the model is trained again on all of them for that many epochs: the
validation set is never seen. Ablations drop the rows of a source (the market: its columns). Runs on
the GPU when there is one.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import polars as pl
import torch
from torch import nn

from pipeline.features.event import EVENT_CATEGORICAL, EVENT_NUMERIC
from pipeline.histories import SOURCES
from pipeline.models.base import ChoiceData
from pipeline.models.tokens import ROUND_CATEGORICAL, ROUND_NUMERIC, TOKEN_SOURCES, Cells, RoundTokenizer, rows

log = logging.getLogger(__name__)


class _Net(nn.Module):
    def __init__(self, cat_sizes, edges, n_investors, n_market, d, layers, row_layers, heads, dropout):
        super().__init__()
        self.d = d
        self.cells = Cells(cat_sizes, edges, n_investors, d, row_layers, heads, dropout)
        self.src = nn.Embedding(len(TOKEN_SOURCES), d)
        self.market = nn.Linear(n_market, d)
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.cand = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        self.cross = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.out = nn.Sequential(nn.Linear(4 * d, d), nn.GELU(), nn.Linear(d, 1))

    def forward(self, b):
        h = rows(self.cells, b, "H_", b["H_mask"], "coinvestor", ROUND_CATEGORICAL, ROUND_NUMERIC) + self.src(
            b["H_src"]
        )
        one = torch.ones(b["U_cat"].shape[0], 1, dtype=torch.bool, device=h.device)
        u = {k: v.unsqueeze(1) for k, v in b.items() if k.startswith("U_")}
        user = rows(self.cells, u, "U_", one, "coinvestor", EVENT_CATEGORICAL, EVENT_NUMERIC)
        mask = torch.cat([one, b["H_mask"]], 1)
        x = self.enc(torch.cat([user, h], 1), src_key_padding_mask=~mask)
        c = rows(self.cells, b, "C_", b["C_mask"], "prior_investor", ROUND_CATEGORICAL, ROUND_NUMERIC)
        c = self.cand(c + self.market(b["C_mkt"]))
        a, _ = self.cross(c, x, x, key_padding_mask=~mask, need_weights=False)
        s = self.out(torch.cat([a, c, a * c, x[:, :1].expand_as(c)], -1)).squeeze(-1)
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
        history_years: float | None = None,
        max_len: dict[str, int] | None = None,
        max_investors: int = 8,
        min_investor_rounds: int = 5,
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
        self.history_years = history_years
        self.max_len = {"person": 64, "org": 128, "network": 128, **(max_len or {})}
        self.max_investors, self.min_investor_rounds, self.ple_bins = max_investors, min_investor_rounds, ple_bins
        self.seed, self.name = seed, name
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.active: tuple[str, ...] = SOURCES
        self.epochs = 0
        self.net: _Net | None = None

    # ------------------------------------------------------------------ training

    def _batch(self, t: dict[str, Any], idx: np.ndarray) -> dict[str, torch.Tensor]:
        b = {}
        for k, v in t.items():
            if k[:2] in ("H_", "C_", "U_"):
                x = torch.from_numpy(v[idx])
                b[k] = (x.long() if x.dtype == torch.int32 else x).to(self.device)
        return b

    def _predict(self, t: dict[str, Any]) -> np.ndarray:
        self.net.eval()
        n = len(t["C_mask"])
        if not n:
            return np.zeros((0, t["C_mask"].shape[1]), np.float32)
        step = 4 * self.batch_size
        with torch.no_grad():
            return np.concatenate(
                [
                    self.net(self._batch(t, np.arange(i, min(i + step, n)))).float().cpu().numpy()
                    for i in range(0, n, step)
                ]
            )

    def _mrr(self, t: dict[str, Any], idx: np.ndarray) -> float:
        s = self._predict({k: v[idx] for k, v in t.items() if k[:2] in ("H_", "C_", "U_")})
        y = t["y"][idx]
        return float(np.mean(1 / (1 + (s > s[np.arange(len(y)), y][:, None]).sum(1))))

    def _train(self, t: dict[str, Any], idx: np.ndarray, epochs: int, check: np.ndarray | None = None) -> list[float]:
        """A new net trained on events ``idx`` for ``epochs``; the MRR on ``check`` after each epoch."""
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self.net = _Net(
            self.tok.cat_sizes,
            self.tok.edges,
            self.tok.n_investors,
            self.tok.n_market,
            self.d,
            self.layers,
            self.row_layers,
            self.heads,
            self.dropout,
        ).to(self.device)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        curve = []
        for epoch in range(epochs):
            self.net.train()
            total = 0.0
            for b in np.array_split(rng.permutation(idx), max(1, len(idx) // self.batch_size)):
                y = torch.from_numpy(t["y"][b]).to(self.device)
                loss = nn.functional.cross_entropy(self.net(self._batch(t, b)), y)
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += loss.item() * len(b)
            if check is not None and len(check):
                curve.append(self._mrr(t, check))
            msg = f", MRR {curve[-1]:.4f}" if curve else ""
            log.info("%s epoch %d: loss %.4f%s", self.name, epoch + 1, total / max(len(idx), 1), msg)
        return curve

    # ------------------------------------------------------------------ Ranker

    def fit(self, train: ChoiceData, val: ChoiceData | None, active_sources: tuple[str, ...] = SOURCES) -> None:
        if train.events.height == 0:
            raise ValueError("AttentionRanker: no training events")
        self.active = tuple(s for s in SOURCES if s in active_sources)
        self.tok = RoundTokenizer(
            self.max_len, self.history_years, self.max_investors, self.min_investor_rounds, self.ple_bins
        )
        self.tok.learn(train)
        t = self.tok.stack(
            [self.tok.encode(b, self.active, with_label=True) for b in train.sampled_batches() if b.events.height]
        )
        keep = np.flatnonzero(t["y"] >= 0)
        last = sorted(set(t["quarter"][keep]))[-self.early_stopping_quarters :] if self.early_stopping_quarters else []
        inner = keep[np.isin(t["quarter"][keep], last)]
        if len(last) and len(inner) < len(keep):
            curve = self._train(t, keep[~np.isin(keep, inner)], self.max_epochs, check=inner)
            self.epochs = int(np.argmax(curve)) + 1
        else:
            self.epochs = self.max_epochs
        log.info("%s: %d epochs, trained on %d events", self.name, self.epochs, len(keep))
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
