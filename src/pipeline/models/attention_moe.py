"""AttentionMoE: a mixture of experts, one transformer expert per source with a history and a learned gate (its
weights are the answer to the research question).

For an event with gate inputs x and a candidate c, over the active sources with a history (person, org,
network):

    log P(c) = logsumexp_s ( log w_s(x) + log P_s(c) ),   P_s = softmax over the event's candidates of s_s(c) + g(c)

Every expert does **one thing**: it compares *what* is chosen with its own source, so that its gate weight
reads as "how much this person follows that source". What any investor of the period would choose is not an
expert: it is the popularity g(c), the same in every expert and outside the gate.

- **Rows** (:mod:`.tokens`, one tokenizer for history and candidate rows, so both live in the same
  space): attributes only, the same as the match features (sector, stage, country, path; amount,
  company age, team size, the stage as a number; years before the cut in the histories). **No
  investor ids**: with them the person's expert could learn "choose where my network already
  invested" and take the network's weight.
- **Candidate** (one copy for every expert): its cells attend to each other (``row_layers``, shared,
  :class:`.tokens.Cells`). g(c) is read from the ``[ROW]`` token plus, with the market active, its shares m
  as numeric cells (PLE, as every number; :class:`.tokens.Popularity`): what the round is and the market, never the
  histories or the person. The market enters only g: the experts read the ``[ROW]`` token without m, so
  a person who follows the market does not raise a source's weight.
- **Person, org, network experts** (as TabPFN v2 / TabICL, every cell stays a token): the source's own
  ``layers`` pre-norm blocks over ``[SUM_s]`` and its rows (``features.history``) alternate the
  attention on the **column** (each cell attends to the same column of the other rows) and on the
  **row**. No causal mask (the whole history is before the cut) and no positional encoding: the time is
  the ``years_before`` cell and a learned bias per head on it, added to the logits of every attention
  on the column (each expert learns how much old rounds count). The history is the context, the
  candidates are the test rows: each candidate cell, through the expert's own MLP, attends to the same
  column of the history (``[SUM_s]`` among the keys, so a one-round history always has a place to look),
  never to the other candidates; the score is bilinear per column and averaged over the candidate's
  cells, ``s_s(c) = mean_f q_f' a_f(c) / sqrt(d)``, q the candidate cells after the expert's MLP, a the
  readout, whose output projection is the bilinear map W_s (a second linear map after it would add nothing):
  the field-by-field comparison of the match features, learned. The candidate has no years before the cut,
  so its cells are the history's but that one (:func:`.tokens.candidate_tokens`). ``s_s`` has no term of the candidate alone: that is g(c), shared, so no expert can
  take a source's weight by learning popularity.
- **The person in each expert** (u_s): the person row (the cells of the gate inputs) through the shared
  cells and row attention with only the cells of source s on (:data:`PERSON_CELLS`: its own history size,
  for the org also the org's size and median round, the years since the person's last round, investor type
  and role group); its ``[ROW]`` token is added to every token of ``[SUM_s]``. An expert knows how large
  its history is and whose it is, and never how large the other sources' are.
- **Gate**: over the active sources with a history only, on the person's features x (:class:`GateInputs`);
  a source with an empty history has weight 0, and an event where no active source has one (an ablation)
  keeps them all, each reading only its ``[SUM_s]``. ``w(x) = softmax(W x + b)``, starting uniform (W = 0).
  ``gate="shared"``: ``w = softmax(b)``, the same learned weights for every person (the same mask): the control
  that says whether the weights by person also help the prediction (``AttentionMoE shared gate``).
  ``gate="mlp"``: ``w(x) = softmax(W2 GELU(W1 x) + b)``, one hidden layer ``d_model`` wide with the model's dropout,
  the same inputs and mask, starting uniform (W2 = 0, b = 0): the weights need not be linear in x (in the log1p of
  the history sizes).
  ``gate="row"``: ``w = softmax(W u + b)``, u the ``[ROW]`` token of the person row with every cell on (the
  cells of an inactive source off, :data:`.base.SOURCE_CELLS`), through the same shared cells and row attention as
  the experts' u_s (the person representation of :class:`.attention.AttentionRanker`); W (d_model x sources) starts
  at 0. Its gradient reaches the shared layers. It reads the person's descriptors only, never the histories or the
  candidates.

**Fit**: one example per chosen round, the event's other chosen rounds left out (neither positives nor
negatives), weighted 1/n so that every event weighs 1; the mixture is per chosen round. ``warmup_epochs`` with each expert alone (its cross-entropy, g included, on the events where
its source has a history), so that the expert favoured by the initialisation does not take all the
responsibilities; then everything together on ``-log sum_s w_s P_s(chosen)``. No load-balancing loss:
the weights are the answer. The number of joint epochs is chosen by NDCG@10 on the last ``early_stopping_quarters``
quarters of the training events (trained on the others), then the model is trained again on all of them
(warm-up included): the validation set is never seen. Runs on the GPU when there is one.

:meth:`source_weights` gives ``w_s(x)``, :meth:`responsibilities` log P_s of each chosen round next to w_s (the
posterior responsibilities), :meth:`alone` the AUC of g and of each expert alone, :meth:`placebo`
each expert with true and shuffled histories (both read the answer: analysis only).
"""

from __future__ import annotations

import logging
import math
from typing import Any

import numpy as np
import polars as pl
import torch
from torch import nn

from pipeline.features.event import EVENT_CATEGORICAL, event_features
from pipeline.histories import SOURCES
from pipeline.models.base import SOURCE_CELLS, ChoiceData, inactive_cells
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
    candidate_tokens,
    chosen_pairs,
    column_readout,
    eval_step,
    event_weights,
    ndcg_at_10,
    row_tokens,
)

log = logging.getLogger(__name__)

#: The gates: linear in the person's features, the same weights for everyone, an MLP of the features, linear in the
#: person row after the attention inside it.
GATES = ("personal", "shared", "mlp", "row")

#: The numeric cells of the person row each expert reads (u_s); investor type and role group always.
PERSON_CELLS = {
    "person": ("n_person", "years_since_last"),
    "org": ("n_org", "org_size", "org_median_round_amount", "years_since_last"),
    "network": ("n_network", "years_since_last"),
}


class GateInputs:
    """The inputs x of the gate and which sources an event can weigh. x: log1p of the history sizes of person, org
    and network; ``years_since_last``, log1p(``org_size``) and log1p(``org_median_round_amount``), each with a missing
    indicator (missing -> 0), without the cells of the sources not in ``sources`` (:data:`.base.SOURCE_CELLS`,
    an ablation); all standardised on the training events; ``investor_type`` and ``role_group`` one-hot
    (training categories; null and unseen -> all zero: a null role is an angel's, already in ``investor_type``). Means, standard deviations and categories
    from the training events (``fit=True``)."""

    def __init__(self):
        self.categories: dict[str, list[str]] = {}

    def __call__(
        self, data: ChoiceData, sources: tuple[str, ...], fit: bool = False
    ) -> tuple[pl.Series, np.ndarray, np.ndarray]:
        """``event_id``, design matrix X and availability mask (events x ``sources``, sources with a history: an
        empty history is masked), sorted by event. An event where no source of ``sources`` has a history (an
        ablation) keeps them all."""
        f = event_features(data).sort("event_id")
        gone = inactive_cells(sources)
        columns = {
            **{f"n_{s}": [pl.col(f"n_{s}").fill_null(0).log1p()] for s in TOKEN_SOURCES},
            **{
                c: [
                    (pl.col(c).fill_null(0.0) if c == "years_since_last" else pl.col(c).fill_null(0).log1p()).alias(c),
                    pl.col(c).is_null().cast(pl.Float64).alias(f"{c}_missing"),
                ]
                for c in ("years_since_last", "org_size", "org_median_round_amount")
            },
        }
        num = f.select(e for c, es in columns.items() if c not in gone for e in es).to_numpy().astype(float)
        cats = {c: f[c] for c in EVENT_CATEGORICAL}
        if fit:
            self.mean, self.std = num.mean(0), num.std(0)
            self.std[self.std == 0] = 1.0
            self.categories = {c: sorted(v.drop_nulls().unique().to_list()) for c, v in cats.items()}
        onehot = [
            np.stack([(cats[c] == v).fill_null(False).to_numpy() for v in vs], axis=1).astype(float)
            if vs
            else np.zeros((f.height, 0))
            for c, vs in self.categories.items()
        ]
        X = np.hstack([(num - self.mean) / self.std, *onehot])
        mask = np.stack([(f[f"n_{s}"].fill_null(0) > 0).to_numpy() for s in sources], axis=1)
        mask[~mask.any(1)] = True
        return f["event_id"], X, mask


class _Net(nn.Module):
    def __init__(self, tok: RoundTokenizer, sources, n_gate, d, layers, row_layers, heads, dropout, gate="personal"):
        super().__init__()
        self.d, self.shared, self.row = d, gate == "shared", gate == "row"
        self.categorical, self.numeric, self.max_len = tok.categorical, tok.numeric, tok.max_len
        T = 1 + len(self.categorical) + len(self.numeric)
        self.history = [s for s in sources if s in TOKEN_SOURCES]
        self.cells = Cells(tok.cat_sizes, tok.edges, d, row_layers, heads, dropout)
        self.popularity = Popularity(tok.market if "market" in sources else (), d)
        n_years = len(tok.edges["years_before"]) - 1
        hs = self.history
        self.context = nn.ModuleDict({s: History(T, d, heads, layers, dropout, n_years) for s in hs})
        self.cand = nn.ModuleDict({s: nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d)) for s in hs})
        self.read = nn.ModuleDict({s: MultiHead(d, heads, dropout) for s in hs})
        last = nn.Linear(d if gate in ("mlp", "row") else n_gate, len(hs))
        nn.init.zeros_(last.weight)  # uniform weights at the start
        nn.init.zeros_(last.bias)
        self.gate = nn.Sequential(nn.Linear(n_gate, d), nn.GELU(), nn.Dropout(dropout), last) if gate == "mlp" else last

    def _person(self, b: dict, s: str) -> torch.Tensor:
        """u_s: the ``[ROW]`` token of the person row with only the cells of source ``s`` on (:data:`PERSON_CELLS`):
        (B, 1, d)."""
        on = torch.tensor([c in PERSON_CELLS[s] for c in PERSON_NUMERIC], device=b["U_num_on"].device)
        u = {"U_cat": b["U_cat"][:, None], "U_num": b["U_num"][:, None], "U_num_on": (b["U_num_on"] & on)[:, None]}
        one = torch.ones(len(b["U_cat"]), 1, dtype=torch.bool, device=on.device)
        return row_tokens(self.cells, u, "U_", one, PERSON_CATEGORICAL, PERSON_NUMERIC)[0][:, :, 0]

    def person_row(self, b: dict) -> torch.Tensor:
        """u: the ``[ROW]`` token of the person row with all its cells on (those of an inactive source are off in
        ``U_num_on``): (B, d)."""
        u = {k: b[k][:, None] for k in ("U_cat", "U_num", "U_num_on")}
        one = torch.ones(len(b["U_cat"]), 1, dtype=torch.bool, device=b["U_cat"].device)
        return row_tokens(self.cells, u, "U_", one, PERSON_CATEGORICAL, PERSON_NUMERIC)[0][:, 0, 0]

    def _history(self, h: torch.Tensor, b: dict, s: str):
        """The rows of source ``s`` (packed after the earlier sources) through its :class:`.tokens.History`, u_s
        on its ``[SUM]`` row: tokens (B, 1 + max_len, T, d) and each row's time bias as a key (B, heads,
        1 + max_len)."""
        j = TOKEN_SOURCES.index(s)
        mine = b["H_mask"] & (b["H_src"] == j)
        offset = (b["H_mask"] & (b["H_src"] < j)).sum(1, keepdim=True)
        k = torch.arange(self.max_len[s], device=h.device)
        valid = k < mine.sum(1, keepdim=True)
        idx = (offset + k).clamp(max=h.shape[1] - 1)
        _, _, T, d = h.shape
        x = h.gather(1, idx[..., None, None].expand(-1, -1, T, d)) * valid[..., None, None]
        years = b["H_num"][..., self.numeric.index("years_before")].gather(1, idx)
        return self.context[s](x, years, valid, self.cells.edges_years_before, extra=self._person(b, s))

    def popularity_scores(self, b: dict) -> torch.Tensor:
        """g(c) alone: (B, candidates), -inf on padded candidates."""
        c, _ = row_tokens(self.cells, b, "C_", b["C_mask"], self.categorical, self.numeric)
        return self.popularity(self.cells, c[:, :, 0], b["C_mkt"]).masked_fill(~b["C_mask"], float("-inf"))

    def experts(self, b: dict) -> torch.Tensor:
        """log P_s(c): (B, candidates, sources with a history), -inf on padded candidates."""
        c, c_on = candidate_tokens(self.cells, b, self.categorical, self.numeric)
        g = self.popularity(self.cells, c[:, :, 0], b["C_mkt"])  # the market only in g, the same for every expert
        h, _ = row_tokens(self.cells, b, "H_", b["H_mask"], self.categorical, self.numeric)
        out = []
        for s in self.history:
            x, bias = self._history(h, b, s)
            q = self.cand[s](c)
            a = column_readout(self.read[s], q, x, bias)
            per_column = (q * a).sum(-1) / math.sqrt(self.d)  # (B, K, T); W_s is read[s]'s output projection
            score = (per_column * c_on).sum(-1) / c_on.sum(-1) + g
            out.append(torch.log_softmax(score.masked_fill(~b["C_mask"], float("-inf")), -1))
        return torch.stack(out, -1)

    def log_weights(self, b: dict) -> torch.Tensor:
        """log w_s(x): (B, sources with a history), -inf where masked."""
        if self.shared:
            z = self.gate.bias.expand(len(b["G_x"]), -1)
        else:
            z = self.gate(self.person_row(b) if self.row else b["G_x"])
        z = z.masked_fill(~b["G_mask"], float("-inf"))
        return torch.log_softmax(z, -1)

    def forward(self, b: dict) -> torch.Tensor:
        """log P(c) of the mixture: (B, candidates)."""
        return torch.logsumexp(self.log_weights(b).unsqueeze(1) + self.experts(b), -1)


class AttentionMoE:
    def __init__(
        self,
        *,
        d_model: int,
        layers: int,
        row_layers: int,
        heads: int,
        dropout: float,
        lr: float,
        weight_decay: float,
        batch_size: int,
        max_epochs: int,
        warmup_epochs: int,
        early_stopping_quarters: int,
        ple_bins: int,
        gate: str = "personal",
        seed: int = 0,
        name: str = "AttentionMoE",
        device: str | None = None,
    ):
        if d_model % heads:
            raise ValueError("d_model must be a multiple of heads")
        if gate not in GATES:
            raise ValueError(f"gate must be one of {GATES}, not {gate!r}")
        self.gate = gate
        self.d, self.layers, self.row_layers, self.heads, self.dropout = d_model, layers, row_layers, heads, dropout
        self.lr, self.weight_decay, self.batch_size = lr, weight_decay, batch_size
        self.max_epochs, self.warmup_epochs, self.early_stopping_quarters = (
            max_epochs,
            warmup_epochs,
            early_stopping_quarters,
        )
        self.ple_bins = ple_bins
        self.seed, self.name = seed, name
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.sources: tuple[str, ...] = SOURCES  # the active sources
        self.experts: tuple[str, ...] = TOKEN_SOURCES  # the active sources with a history: one expert each
        self.epochs = 0
        self.net: _Net | None = None

    # ------------------------------------------------------------------ inputs

    def _encode(self, data: ChoiceData, with_label: bool) -> dict[str, Any]:
        """The tokenizer's arrays of ``data`` (one quarter) plus the gate inputs ``G_x``, ``G_mask``."""
        t = self.tok.encode(data, self.sources, with_label)
        ids, X, mask = self.gate_inputs(data, self.experts)
        g = (
            pl.DataFrame({"event_id": t["event_id"]})
            .join(
                pl.DataFrame({"event_id": ids, "_g": np.arange(len(ids))}),
                on="event_id",
                how="left",
                maintain_order="left",
            )["_g"]
            .to_numpy()
        )
        t["G_x"], t["G_mask"] = X[g].astype(np.float32), mask[g]
        return t

    def _batch(self, t: dict[str, Any], idx: np.ndarray, pos: np.ndarray | None = None) -> dict[str, torch.Tensor]:
        """The arrays of events ``idx`` on the device; with ``pos``, one example per chosen round (the event's
        other chosen rounds are not candidates: :func:`.tokens.alone`)."""
        b = {}
        for k, v in t.items():
            if k[:2] in ("H_", "C_", "U_", "G_"):
                x = torch.from_numpy(v[idx])
                b[k] = (x.long() if x.dtype == torch.int32 else x).to(self.device)
        return b if pos is None else alone(b, torch.from_numpy(pos).to(self.device))

    def _apply(self, t: dict[str, Any], fn, idx: np.ndarray | None = None, pos: np.ndarray | None = None) -> np.ndarray:
        """``fn(net, batch)`` in eval mode on events ``idx`` (default all; with ``pos``, the examples of
        :meth:`_batch`), concatenated."""
        self.net.eval()
        idx = np.arange(len(t["C_mask"])) if idx is None else idx
        step = eval_step(self.batch_size, t["C_mask"].shape[1])
        with torch.no_grad():
            out = [
                fn(self.net, self._batch(t, idx[i : i + step], None if pos is None else pos[i : i + step]))
                .float()
                .cpu()
                .numpy()
                for i in range(0, len(idx), step)
            ]
        return np.concatenate(out) if out else np.zeros((0, t["C_mask"].shape[1]), np.float32)

    def _ndcg(self, t: dict[str, Any], events: np.ndarray) -> float:
        """NDCG@10 of ``events``, all their chosen rounds among the candidates (:func:`.tokens.ndcg_at_10`)."""
        s = self._apply(t, lambda net, b: net(b), events)
        return ndcg_at_10(s, t["C_chosen"][events], t["C_mask"][events])

    # ------------------------------------------------------------------ training

    def _loss(self, b: dict, y: torch.Tensor, w: torch.Tensor, warmup: bool) -> torch.Tensor:
        """The loss of the examples ``y``, each weighted ``w`` (:func:`.tokens.event_weights`). The mixture is per
        chosen round: each investment may follow a different source."""
        logp = self.net.experts(b)[torch.arange(len(y), device=y.device), y]  # (B, experts)
        if warmup:  # each expert alone, on the events where its source has a history
            m = b["G_mask"] * w[:, None]
            return -(logp * m).sum(0).div(m.sum(0).clamp(min=1e-12)).sum()
        return -(w * torch.logsumexp(self.net.log_weights(b) + logp, -1)).sum() / w.sum()

    def _train(self, t: dict[str, Any], idx: np.ndarray, epochs: int, check: np.ndarray | None = None) -> list[float]:
        """A new net: ``warmup_epochs`` of experts alone, then ``epochs`` joint ones on the examples ``idx`` (of
        :func:`.tokens.chosen_pairs`: one per chosen round, the event's other chosen rounds left out, weighted 1/n
        so that every event weighs 1: :func:`.tokens.event_weights`); the NDCG@10 of the events ``check`` after
        each joint epoch."""
        E, P = chosen_pairs(t)
        w = event_weights(t, E)
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self.net = _Net(
            self.tok,
            self.sources,
            t["G_x"].shape[1],
            self.d,
            self.layers,
            self.row_layers,
            self.heads,
            self.dropout,
            gate=self.gate,
        ).to(self.device)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        curve = []
        for epoch in range(self.warmup_epochs + epochs):
            warmup = epoch < self.warmup_epochs
            self.net.train()
            total, weights = 0.0, torch.zeros(len(self.experts), device=self.device)
            for b in np.array_split(rng.permutation(idx), max(1, len(idx) // self.batch_size)):
                y = torch.from_numpy(P[b]).to(self.device)
                batch = self._batch(t, E[b], P[b])
                loss = self._loss(batch, y, torch.from_numpy(w[b]).to(self.device), warmup)
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += loss.item() * len(b)
                if not warmup:  # the gate's mean weights, to see a collapse on one source (eval: no dropout draw)
                    self.net.eval()
                    with torch.no_grad():
                        weights += self.net.log_weights(batch).exp().sum(0)
                    self.net.train()
            if not warmup and check is not None and len(check):
                curve.append(self._ndcg(t, check))
            msg = f", NDCG@10 {curve[-1]:.4f}" if curve and not warmup else ""
            if not warmup:
                mean = (weights / max(len(idx), 1)).tolist()
                msg += ", gate " + " ".join(f"{s} {v:.3f}" for s, v in zip(self.experts, mean, strict=True))
            phase = "warm-up" if warmup else "joint"
            log.info("%s epoch %d (%s): loss %.4f%s", self.name, epoch + 1, phase, total / max(len(idx), 1), msg)
        return curve

    # ------------------------------------------------------------------ Ranker

    def fit(self, train: ChoiceData, val: ChoiceData | None, active_sources: tuple[str, ...] = SOURCES) -> None:
        if train.events.height == 0:
            raise ValueError("AttentionMoE: no training events")
        self.sources = tuple(s for s in SOURCES if s in active_sources)
        self.experts = tuple(s for s in self.sources if s in TOKEN_SOURCES)
        if not self.experts:
            raise ValueError("AttentionMoE: no active source with a history (person, org, network)")
        self.tok = RoundTokenizer(self.ple_bins)
        self.tok.learn(train)
        self.gate_inputs = GateInputs()
        self.gate_inputs(train, self.experts, fit=True)
        t = self.tok.stack([self._encode(b, with_label=True) for b in train.sampled_batches() if b.events.height])
        self.tok.learn_candidate_edges(t)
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
        log.info("%s: %d joint epochs, trained on %d chosen rounds", self.name, self.epochs, len(keep))
        self._train(t, keep, self.epochs)

    def _arrays(self, data: ChoiceData, with_label: bool) -> dict[str, Any]:
        if self.net is None:
            raise ValueError("AttentionMoE: fit first")
        return self._encode(data, with_label)

    def _per_candidate(self, data: ChoiceData, values: np.ndarray, t: dict[str, Any]) -> pl.DataFrame:
        r = t["rows"].sort("row")
        return data.candidates.select("event_id", "round_id").with_columns(
            pl.Series("score", values[r["e"].to_numpy(), r["pos"].to_numpy()], dtype=pl.Float64)
        )

    def score(self, data: ChoiceData) -> pl.DataFrame:
        """``score`` = log P(c) of the mixture."""
        t = self._arrays(data, with_label=False)
        return self._per_candidate(data, self._apply(t, lambda net, b: net(b)), t)

    # ------------------------------------------------------------------ reading the gate

    def _frame(self, data: ChoiceData, values: np.ndarray, ids: pl.Series, prefix: str) -> pl.DataFrame:
        cols = {
            f"{prefix}_{s}": values[:, self.experts.index(s)] if s in self.experts else np.zeros(len(ids), values.dtype)
            for s in TOKEN_SOURCES
        }
        return (
            data.events.select("event_id", "person_id")
            .join(pl.DataFrame({"event_id": ids, **cols}), on="event_id")
            .sort("event_id")
        )

    def source_weights(self, data: ChoiceData) -> pl.DataFrame:
        """``event_id``, ``person_id``, ``w_person``, ``w_org``, ``w_network``: the gate's weights (0 for masked and
        inactive sources)."""
        if self.gate == "row":  # the gate reads the person row: the tokenizer's arrays
            parts = [(t["event_id"], self._apply(t, lambda net, x: net.log_weights(x).exp()))
                     for t in (self._arrays(q, with_label=False) for q in data.for_scoring().batches())]  # fmt: skip
            return self._frame(data, np.concatenate([w for _, w in parts]), pl.concat([i for i, _ in parts]), "w")
        ids, X, mask = self.gate_inputs(data, self.experts)
        b = {
            "G_x": torch.from_numpy(X.astype(np.float32)).to(self.device),
            "G_mask": torch.from_numpy(mask).to(self.device),
        }
        with torch.no_grad():
            w = self.net.log_weights(b).exp().cpu().numpy()
        return self._frame(data, w, ids, "w")

    def responsibilities(self, data: ChoiceData) -> pl.DataFrame:
        """One row per chosen round c* of every event: ``event_id``, ``round_id``, ``log_p_<s>`` = log P_s(c*) of each
        expert (the event's other chosen rounds left out, as in the fit: the mixture is per chosen round) and ``w_<s>``
        the gate's weights; both null for a source without a history or inactive. The posterior responsibility of s
        is w_s P_s(c*) / sum_s' w_s' P_s'(c*). Reads the answer: analysis only."""
        parts = []
        for b in data.batches():
            t = self._arrays(b, with_label=True)
            E, P = chosen_pairs(t)
            if not len(E):
                continue
            logp = self._apply(t, lambda net, x: net.experts(x), E, P)[np.arange(len(E)), P]  # (chosen, experts)
            w = self._apply(t, lambda net, x: net.log_weights(x).exp(), E, P)
            on = t["G_mask"][E]
            r = t["rows"]
            rid = (
                pl.DataFrame({"e": E, "pos": P})
                .join(r.with_columns(b.candidates["round_id"].gather(r["row"]).alias("round_id")), on=["e", "pos"],
                      how="left", maintain_order="left")["round_id"]
            )  # fmt: skip
            cols = {"event_id": t["event_id"].gather(E), "round_id": rid}
            for prefix, v in (("log_p", logp), ("w", w)):
                for s in TOKEN_SOURCES:
                    j = self.experts.index(s) if s in self.experts else None
                    x = np.full(len(E), np.nan) if j is None else np.where(on[:, j], v[:, j], np.nan)
                    cols[f"{prefix}_{s}"] = pl.Series(x, dtype=pl.Float64).fill_nan(None)
            parts.append(pl.DataFrame(cols))
        return pl.concat(parts).sort("event_id", "round_id") if parts else pl.DataFrame()

    def placebo(self, data: ChoiceData, source: str) -> dict[str, float]:
        """AUC of expert ``source`` alone (the share of the other candidates scored below each chosen round, the
        RQ2 metric, mean over the chosen rounds) with the true histories and with the histories shuffled among the
        events of the same quarter that have one (seed ``seed``), together with the person-row cells that describe
        that history (:func:`shuffle_history`); the rest of the person row and g stay the
        event's. A small drop: the expert reads the candidate, not the history, and its weight says little.
        Reads the answer: analysis only."""
        rng = np.random.default_rng(self.seed)
        j = self.experts.index(source)
        auc = {"true": [], "shuffled": []}
        for b in data.batches():
            t = self._arrays(b, with_label=True)
            has = np.flatnonzero(t["G_mask"][:, j])
            E, P = chosen_pairs(t)
            sel = np.isin(E, has)
            if not sel.any():
                continue
            shuffled = shuffle_history(t, has, rng.permutation(has), source)
            for name, arrays in (("true", t), ("shuffled", shuffled)):
                s = self._apply(arrays, lambda net, x: net.experts(x)[..., j], E[sel], P[sel])
                auc[name].append(chosen_auc(s, P[sel]))
        out = {k: float(np.nanmean(np.concatenate(v))) if v else float("nan") for k, v in auc.items()}
        return {**out, "chosen_rounds": int(sum(len(v) for v in auc["true"]))}

    def alone(self, data: ChoiceData) -> pl.DataFrame:
        """For each expert, on the events where its source has a history: the AUC of g(c) alone (popularity only)
        and of the expert alone (s_s + g), as :meth:`placebo`. The gate weight of an expert that barely beats g
        says little: report this next to the weights. Reads the answer: analysis only."""
        auc = {s: {"g": [], "expert": []} for s in self.experts}
        for b in data.batches():
            t = self._arrays(b, with_label=True)
            E, P = chosen_pairs(t)
            g = self._apply(t, lambda net, x: net.popularity_scores(x), E, P)
            ex = self._apply(t, lambda net, x: net.experts(x), E, P)
            for j, s in enumerate(self.experts):
                sel = t["G_mask"][E, j]
                auc[s]["g"].append(chosen_auc(g[sel], P[sel]))
                auc[s]["expert"].append(chosen_auc(ex[sel][..., j], P[sel]))
        mean = lambda v: float(np.nanmean(np.concatenate(v))) if v else float("nan")  # noqa: E731
        return pl.DataFrame(
            [
                {"source": s, "g": mean(a["g"]), "expert": mean(a["expert"]), "chosen_rounds": sum(map(len, a["g"]))}
                for s, a in auc.items()
            ]
        )


def shuffle_history(t: dict[str, Any], rows: np.ndarray, perm: np.ndarray, source: str) -> dict[str, Any]:
    """The arrays ``t`` with events ``rows`` given the history of events ``perm`` and the person-row cells that
    describe it (source ``source``'s cells of :data:`.base.SOURCE_CELLS` but the years since the person's last
    round, which is the person's): an expert never reads a history together with another history's size."""
    out = dict(t)
    for k in ("H_cat", "H_num", "H_num_on", "H_src", "H_mask"):
        out[k] = t[k].copy()
        out[k][rows] = t[k][perm]
    cols = [PERSON_NUMERIC.index(c) for c in SOURCE_CELLS[source] if c != "years_since_last"]
    for k in ("U_num", "U_num_on"):
        out[k] = t[k].copy()
        out[k][np.ix_(rows, cols)] = t[k][np.ix_(perm, cols)]
    return out


def chosen_auc(s: np.ndarray, y: np.ndarray) -> np.ndarray:
    """AUC of each example: the share of its other candidates (finite scores; -inf is padding or the event's other
    chosen rounds) scored below the chosen one ``y``, ties counting half. ``s``: (examples, K)."""
    on = np.isfinite(s)
    sy = s[np.arange(len(y)), y][:, None]
    below = ((s < sy) & on).sum(1) + 0.5 * (((s == sy) & on).sum(1) - 1)
    n = on.sum(1) - 1
    return np.where(n > 0, below / np.maximum(n, 1), np.nan)
