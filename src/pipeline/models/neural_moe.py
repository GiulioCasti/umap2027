"""NeuralMoE: the MoE of :mod:`.moe` with a transformer expert per source with a history.

For an event with gate inputs x and a candidate c:

    log P(c) = logsumexp_s ( log w_s(x) + log P_s(c) ),   P_s = softmax over the event's candidates of s_s(c)

Every expert does **one thing**: it compares *what* is chosen with its own source, so that its gate weight
reads as "how much this person follows that source".

- **Rows** (:mod:`.tokens`, one tokenizer for history and candidate rows, so both live in the same
  space): attributes only, the same as the match features (sector, stage, country, path; amount,
  company age, team size, the stage as a number; years before the cut in the histories). **No
  investor ids**: with them the person's expert could learn "choose where my network already
  invested" and take the network's weight.
- **Person, org, network experts** (as TabPFN v2 / TabICL, every cell stays a token): the cells of a round
  first attend to each other (``row_layers``, shared, :class:`.tokens.Cells`); then the source's own
  ``layers`` pre-norm blocks over ``[SUM_s]`` and its ``max_len[s]`` most recent rows alternate the
  attention on the **column** (each cell attends to the same column of the other rows) and on the
  **row**. No causal mask (the whole history is before the cut) and no positional encoding: the time is
  the ``years_before`` cell and a learned bias per head on it, added to the logits of every attention
  on the column (each expert learns how much old rounds count). The history is the context, the
  candidates are the test rows: each candidate cell, through the expert's own MLP, attends to the same
  column of the history (``[SUM_s]`` among the keys, so a one-round history always has a place to look),
  never to the other candidates; the score is bilinear per column and averaged over the candidate's
  cells, ``s_s(c) = mean_f c_f' W_s a_f(c) / sqrt(d)``: the field-by-field comparison of the match
  features, learned. No term of the candidate alone, which would learn popularity instead of reading
  the history: the candidates read the history only there.
- The **network** expert also sees how many of the person's usual co-investors invested in the
  candidate's company before the cut (``prior_network``, added to its copy of the candidate). The org
  has no such indicator: the companies of the org's portfolio are not candidates
  (:mod:`pipeline.candidates`), so it would always be 0; nor does the person (same reason).
- **Market expert**: linear in the market match columns, ``s_M(c) = sum_j theta_j m_j(c)``, ``theta_j =
  softplus(phi_j) >= 0``: it stays "follow what is frequent in the market now". A flexible market would
  learn the average taste of the training investors and take weight from the sources with a history.
  No weight decay on ``phi``: it would pull every ``theta`` down alike.
- **Gate**: the MoE's (:class:`.moe.GateInputs`: same inputs, same masks; a source with an empty
  history has weight 0), ``w(x) = softmax(W x + b)``, starting uniform (W = 0).

**Fit**: ``warmup_epochs`` with each expert alone (its cross-entropy on the events where its source has
a history; the market on all), so that the expert favoured by the initialisation does not take all the
responsibilities; then everything together on ``-log sum_s w_s P_s(chosen)``. No load-balancing loss:
the weights are the answer. The number of joint epochs is chosen on the last ``early_stopping_quarters``
quarters of the training events (trained on the others), then the model is trained again on all of them
(warm-up included): the validation set is never seen. Runs on the GPU when there is one.

:meth:`source_weights` gives ``w_s(x)``, :meth:`responsibilities` the posterior shares (reads the answer:
analysis only), :meth:`expert_scores` one expert's ``log P_s``, :meth:`attribute_weights` the market's
``theta``, :meth:`placebo` each expert with true and shuffled histories.
"""

from __future__ import annotations

import logging
import math
from typing import Any

import numpy as np
import polars as pl
import torch
from torch import nn

from pipeline.features.match import attributes, column_name
from pipeline.histories import SOURCES
from pipeline.models.base import ChoiceData
from pipeline.models.moe import GateInputs
from pipeline.models.tokens import TOKEN_SOURCES, Cells, RoundTokenizer, ple, row_tokens

log = logging.getLogger(__name__)


class _Attention(nn.Module):
    """Multi-head attention of ``x`` (N, Lq, d) on ``mem`` (N, Lk, d), with an additive ``bias`` (N, heads, 1, Lk)
    (-inf on the keys not to look at) or none."""

    def __init__(self, d, heads, dropout):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.q, self.kv, self.out = nn.Linear(d, d), nn.Linear(d, 2 * d), nn.Linear(d, d)

    def _split(self, x: torch.Tensor) -> torch.Tensor:
        return x.unflatten(-1, (self.heads, -1)).transpose(1, 2)

    def forward(self, x: torch.Tensor, mem: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        k, v = self.kv(mem).chunk(2, -1)
        o = nn.functional.scaled_dot_product_attention(
            self._split(self.q(x)),
            self._split(k),
            self._split(v),
            attn_mask=bias,
            dropout_p=self.dropout if self.training else 0.0,
        )
        return self.out(o.transpose(1, 2).flatten(-2))


class _Block(nn.Module):
    """One layer over a history of rows of cell tokens (B, R, T, d), pre-norm: attention on the column (each
    cell looks at the same column of the other rows, with the time bias), then on the row (the cells of a
    round look at each other), then a feed-forward on every token."""

    def __init__(self, d, heads, dropout):
        super().__init__()
        self.col, self.row = _Attention(d, heads, dropout), _Attention(d, heads, dropout)
        self.norms = nn.ModuleList(nn.LayerNorm(d) for _ in range(3))
        self.ffn = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * d, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        """``bias``: (B, heads, R) the time bias of each row as a key (-inf = no row). Every cell of a history row
        is there (a missing value has its own vector), so the row attention has no mask."""
        B, R, T, d = x.shape
        h = self.norms[0](x).transpose(1, 2).reshape(B * T, R, d)
        cb = bias.unsqueeze(1).expand(-1, T, -1, -1).reshape(B * T, -1, 1, R)
        x = x + self.drop(self.col(h, h, cb).reshape(B, T, R, d).transpose(1, 2))
        h = self.norms[1](x).reshape(B * R, T, d)
        x = x + self.drop(self.row(h, h).reshape(B, R, T, d))
        return x + self.drop(self.ffn(self.norms[2](x)))


class _Net(nn.Module):
    def __init__(self, tok: RoundTokenizer, sources, n_gate, d, layers, row_layers, heads, dropout):
        super().__init__()
        self.sources, self.d, self.heads = sources, d, heads
        self.categorical, self.numeric, self.max_len = tok.categorical, tok.numeric, tok.max_len
        self.years = 1 + len(self.categorical) + self.numeric.index("years_before")  # its token in a row
        T = 1 + len(self.categorical) + len(self.numeric)
        self.history = [s for s in sources if s in TOKEN_SOURCES]
        self.cells = Cells(tok.cat_sizes, tok.edges, 1, d, row_layers, heads, dropout)
        n_years = len(tok.edges["years_before"]) - 1
        hs = self.history
        self.summary = nn.ParameterDict({s: nn.Parameter(0.02 * torch.randn(T, d)) for s in hs})
        self.blocks = nn.ModuleDict({s: nn.ModuleList(_Block(d, heads, dropout) for _ in range(layers)) for s in hs})
        self.norm = nn.ModuleDict({s: nn.LayerNorm(d) for s in hs})
        self.time = nn.ModuleDict({s: nn.Linear(n_years, heads) for s in hs})
        self.time_summary = nn.ParameterDict({s: nn.Parameter(torch.zeros(heads)) for s in hs})
        for s in hs:
            nn.init.zeros_(self.time[s].weight)
            nn.init.zeros_(self.time[s].bias)
        self.cand = nn.ModuleDict({s: nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d)) for s in hs})
        self.read = nn.ModuleDict({s: _Attention(d, heads, dropout) for s in hs})
        self.bilinear = nn.ModuleDict({s: nn.Linear(d, d, bias=False) for s in hs})
        self.phi = nn.Parameter(torch.zeros(tok.n_market))
        self.gate = nn.Linear(n_gate, len(sources))
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    def theta(self) -> torch.Tensor:
        return nn.functional.softplus(self.phi)

    def _history(self, h: torch.Tensor, b: dict, s: str):
        """The rows of source ``s`` (packed after the earlier sources) after its ``[SUM_s]`` row, through its
        blocks: tokens (B, 1 + max_len, T, d) and each row's time bias as a key (B, heads, 1 + max_len)."""
        j = TOKEN_SOURCES.index(s)
        mine = b["H_mask"] & (b["H_src"] == j)
        offset = (b["H_mask"] & (b["H_src"] < j)).sum(1, keepdim=True)
        k = torch.arange(self.max_len[s], device=h.device)
        valid = k < mine.sum(1, keepdim=True)
        idx = (offset + k).clamp(max=h.shape[1] - 1)
        B, _, T, d = h.shape
        x = h.gather(1, idx[..., None, None].expand(-1, -1, T, d)) * valid[..., None, None]
        years = b["H_num"][..., self.numeric.index("years_before")].gather(1, idx)
        bias = self.time[s](ple(years, self.cells.edges_years_before)).masked_fill(~valid[..., None], float("-inf"))
        bias = torch.cat([self.time_summary[s].expand(B, 1, -1), bias], 1).transpose(1, 2)
        x = torch.cat([self.summary[s].expand(B, 1, T, d), x], 1)
        for block in self.blocks[s]:
            x = block(x, bias)
        return self.norm[s](x), bias

    def experts(self, b: dict) -> torch.Tensor:
        """log P_s(c): (B, candidates, sources), -inf on padded candidates."""
        c, c_on = row_tokens(self.cells, b, "C_", b["C_mask"], self.categorical, self.numeric)
        c_on[..., 0] = True
        if self.history:
            h, _ = row_tokens(self.cells, b, "H_", b["H_mask"], self.categorical, self.numeric)
        out = []
        for s in self.sources:
            if s == "market":
                score = b["C_mkt"] @ self.theta()
            else:
                x, bias = self._history(h, b, s)
                q = c
                if s == "network":
                    prior = self.cells.numeric_cell("prior_network", b["C_prior_network"])
                    q = torch.cat([q[:, :, :1] + prior.unsqueeze(2), q[:, :, 1:]], 2)
                q = self.cand[s](q)
                B, K, T, d = q.shape
                R = x.shape[1]
                cb = bias.unsqueeze(1).expand(-1, T, -1, -1).reshape(B * T, -1, 1, R)
                a = self.read[s](q.transpose(1, 2).reshape(B * T, K, d), x.transpose(1, 2).reshape(B * T, R, d), cb)
                a = a.reshape(B, T, K, d).transpose(1, 2)
                per_column = (q * self.bilinear[s](a)).sum(-1) / math.sqrt(d)  # (B, K, T)
                score = (per_column * c_on).sum(-1) / c_on.sum(-1)
            out.append(torch.log_softmax(score.masked_fill(~b["C_mask"], float("-inf")), -1))
        return torch.stack(out, -1)

    def log_weights(self, b: dict) -> torch.Tensor:
        """log w_s(x): (B, sources), -inf where masked."""
        z = self.gate(b["G_x"]).masked_fill(~b["G_mask"], float("-inf"))
        return torch.log_softmax(z, -1)

    def forward(self, b: dict) -> torch.Tensor:
        """log P(c) of the mixture: (B, candidates)."""
        return torch.logsumexp(self.log_weights(b).unsqueeze(1) + self.experts(b), -1)


class NeuralMoE:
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
        warmup_epochs: int = 2,
        early_stopping_quarters: int = 4,
        history_years: float | None = None,
        max_len: dict[str, int] | None = None,
        ple_bins: int = 8,
        seed: int = 0,
        name: str = "NeuralMoE",
        device: str | None = None,
    ):
        if d_model % heads:
            raise ValueError("d_model must be a multiple of heads")
        self.d, self.layers, self.row_layers, self.heads, self.dropout = d_model, layers, row_layers, heads, dropout
        self.lr, self.weight_decay, self.batch_size = lr, weight_decay, batch_size
        self.max_epochs, self.warmup_epochs, self.early_stopping_quarters = (
            max_epochs,
            warmup_epochs,
            early_stopping_quarters,
        )
        self.history_years, self.ple_bins = history_years, ple_bins
        self.max_len = {"person": 64, "org": 128, "network": 128, **(max_len or {})}
        self.seed, self.name = seed, name
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.sources: tuple[str, ...] = SOURCES
        self.epochs = 0
        self.net: _Net | None = None

    # ------------------------------------------------------------------ inputs

    def _encode(self, data: ChoiceData, with_label: bool) -> dict[str, Any]:
        """The tokenizer's arrays of ``data`` (one quarter) plus the gate inputs ``G_x``, ``G_mask``."""
        t = self.tok.encode(data, self.sources, with_label)
        ids, X, mask = self.gate_inputs(data, self.sources)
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

    def _batch(self, t: dict[str, Any], idx: np.ndarray) -> dict[str, torch.Tensor]:
        b = {}
        for k, v in t.items():
            if k[:2] in ("H_", "C_", "G_"):
                x = torch.from_numpy(v[idx])
                b[k] = (x.long() if x.dtype == torch.int32 else x).to(self.device)
        return b

    def _apply(self, t: dict[str, Any], fn) -> np.ndarray:
        """``fn(net, batch)`` on all events of ``t`` in eval mode, concatenated."""
        self.net.eval()
        n = len(t["C_mask"])
        step = 4 * self.batch_size
        with torch.no_grad():
            out = [
                fn(self.net, self._batch(t, np.arange(i, min(i + step, n)))).float().cpu().numpy()
                for i in range(0, n, step)
            ]
        return np.concatenate(out) if out else np.zeros((0, t["C_mask"].shape[1]), np.float32)

    def _mrr(self, t: dict[str, Any], idx: np.ndarray) -> float:
        s = self._apply({k: v[idx] for k, v in t.items() if k[:2] in ("H_", "C_", "G_")}, lambda net, b: net(b))
        y = t["y"][idx]
        return float(np.mean(1 / (1 + (s > s[np.arange(len(y)), y][:, None]).sum(1))))

    # ------------------------------------------------------------------ training

    def _loss(self, b: dict, y: torch.Tensor, warmup: bool) -> torch.Tensor:
        logp = self.net.experts(b)[torch.arange(len(y), device=y.device), y]  # (B, sources)
        if warmup:  # each expert alone, on the events where its source has a history
            m = b["G_mask"]
            return -(logp * m).sum(0).div(m.sum(0).clamp(min=1)).sum()
        return -torch.logsumexp(self.net.log_weights(b) + logp, -1).mean()

    def _train(self, t: dict[str, Any], idx: np.ndarray, epochs: int, check: np.ndarray | None = None) -> list[float]:
        """A new net: ``warmup_epochs`` of experts alone, then ``epochs`` joint ones on events ``idx``; the MRR
        on ``check`` after each joint epoch."""
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self.net = _Net(
            self.tok, self.sources, t["G_x"].shape[1], self.d, self.layers, self.row_layers, self.heads, self.dropout
        ).to(self.device)
        decayed = [p for n, p in self.net.named_parameters() if n != "phi"]
        # no decay on the market's phi: it would pull every theta down alike, not towards what the data says
        groups = [{"params": decayed}, {"params": [self.net.phi], "weight_decay": 0.0}]
        opt = torch.optim.AdamW(groups, lr=self.lr, weight_decay=self.weight_decay)
        curve = []
        for epoch in range(self.warmup_epochs + epochs):
            warmup = epoch < self.warmup_epochs
            self.net.train()
            total = 0.0
            for b in np.array_split(rng.permutation(idx), max(1, len(idx) // self.batch_size)):
                y = torch.from_numpy(t["y"][b]).to(self.device)
                loss = self._loss(self._batch(t, b), y, warmup)
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += loss.item() * len(b)
            if not warmup and check is not None and len(check):
                curve.append(self._mrr(t, check))
            msg = f", MRR {curve[-1]:.4f}" if curve and not warmup else ""
            phase = "warm-up" if warmup else "joint"
            log.info("%s epoch %d (%s): loss %.4f%s", self.name, epoch + 1, phase, total / max(len(idx), 1), msg)
        return curve

    # ------------------------------------------------------------------ Ranker

    def fit(self, train: ChoiceData, val: ChoiceData | None, active_sources: tuple[str, ...] = SOURCES) -> None:
        if train.events.height == 0:
            raise ValueError("NeuralMoE: no training events")
        self.sources = tuple(s for s in SOURCES if s in active_sources)
        self.tok = RoundTokenizer(
            self.max_len,
            self.history_years,
            ple_bins=self.ple_bins,
            investors=False,
            lead=False,
            stage_ordinal=True,
            network_prior=True,
        )
        self.tok.learn(train)
        self.gate_inputs = GateInputs()
        self.gate_inputs(train, self.sources, fit=True)
        t = self.tok.stack([self._encode(b, with_label=True) for b in train.sampled_batches() if b.events.height])
        v = t["C_prior_network"][t["C_mask"]]
        v = v[v > 0]  # most candidates have none: the bins are the quantiles of the others, 0 below them
        self.tok.edges["prior_network"] = (
            np.unique(np.r_[0.0, self.tok._edges(pl.Series(v))]) if len(v) else np.array([0.0, 1.0])
        )
        self.columns = [column_name("market", a) for a in attributes(train.pipeline)]
        keep = np.flatnonzero(t["y"] >= 0)
        last = sorted(set(t["quarter"][keep]))[-self.early_stopping_quarters :] if self.early_stopping_quarters else []
        inner = keep[np.isin(t["quarter"][keep], last)]
        if len(last) and len(inner) < len(keep):
            curve = self._train(t, keep[~np.isin(keep, inner)], self.max_epochs, check=inner)
            self.epochs = int(np.argmax(curve)) + 1
        else:
            self.epochs = self.max_epochs
        log.info("%s: %d joint epochs, trained on %d events", self.name, self.epochs, len(keep))
        self._train(t, keep, self.epochs)

    def _arrays(self, data: ChoiceData, with_label: bool) -> dict[str, Any]:
        if self.net is None:
            raise ValueError("NeuralMoE: fit first")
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

    def expert_scores(self, data: ChoiceData, source: str) -> pl.DataFrame:
        """``score`` = log P_s(c) of expert ``source`` alone."""
        t = self._arrays(data, with_label=False)
        j = self.sources.index(source)
        return self._per_candidate(data, self._apply(t, lambda net, b: net.experts(b)[..., j]), t)

    # ------------------------------------------------------------------ reading the gate

    def _frame(self, data: ChoiceData, values: np.ndarray, ids: pl.Series, prefix: str) -> pl.DataFrame:
        cols = {
            f"{prefix}_{s}": values[:, self.sources.index(s)] if s in self.sources else np.zeros(len(ids))
            for s in SOURCES
        }
        return (
            data.events.select("event_id", "person_id")
            .join(pl.DataFrame({"event_id": ids, **cols}), on="event_id")
            .sort("event_id")
        )

    def source_weights(self, data: ChoiceData) -> pl.DataFrame:
        """``event_id``, ``person_id``, ``w_person``, ``w_org``, ``w_network``, ``w_market``: the gate's weights
        (0 for masked and inactive sources)."""
        ids, X, mask = self.gate_inputs(data, self.sources)
        b = {
            "G_x": torch.from_numpy(X.astype(np.float32)).to(self.device),
            "G_mask": torch.from_numpy(mask).to(self.device),
        }
        with torch.no_grad():
            w = self.net.log_weights(b).exp().cpu().numpy()
        return self._frame(data, w, ids, "w")

    def responsibilities(self, data: ChoiceData) -> pl.DataFrame:
        """``event_id``, ``person_id``, ``r_<source>``: each source's posterior share in explaining the chosen
        round. Reads the answer: for the analysis only."""
        parts = []
        for b in data.batches():
            t = self._arrays(b, with_label=True)
            if not len(t["y"]):
                continue
            logp = self._apply(t, lambda net, x: net.experts(x))[np.arange(len(t["y"])), t["y"]]
            joint = self._apply(t, lambda net, x: net.log_weights(x)) + logp
            r = np.exp(joint - np.logaddexp.reduce(joint, axis=1, keepdims=True))
            parts.append(self._frame(b, r, t["event_id"], "r"))
        return pl.concat(parts).sort("event_id")

    def attribute_weights(self) -> pl.DataFrame:
        """``source``, ``column``, ``theta``: the market expert's weights (the other experts have none)."""
        theta = self.net.theta().detach().cpu().numpy() if "market" in self.sources else []
        return pl.DataFrame(
            [("market", c, float(v)) for c, v in zip(self.columns, theta, strict=False)],
            schema=["source", "column", "theta"],
            orient="row",
        )

    def placebo(self, data: ChoiceData, source: str) -> dict[str, float]:
        """MRR of expert ``source`` alone with the true histories and with the histories shuffled among the
        events of the same quarter that have one (seed ``seed``). A small drop: the expert reads the
        candidate, not the history, and its weight says little. Reads the answer: analysis only."""
        rng = np.random.default_rng(self.seed)
        j = self.sources.index(source)
        hits = {"true": [], "shuffled": []}
        for b in data.batches():
            t = self._arrays(b, with_label=True)
            has = np.flatnonzero(t["G_mask"][:, j]) if source != "market" else np.arange(len(t["y"]))
            if not len(has):
                continue
            shuffled = dict(t)
            perm = rng.permutation(has)
            for k in ("H_cat", "H_num", "H_num_on", "H_src", "H_mask"):
                shuffled[k] = t[k].copy()
                shuffled[k][has] = t[k][perm]
            for name, arrays in (("true", t), ("shuffled", shuffled)):
                s = self._apply(arrays, lambda net, x: net.experts(x)[..., j])[has]
                y = t["y"][has]
                hits[name].append(1 / (1 + (s > s[np.arange(len(y)), y][:, None]).sum(1)))
        out = {k: float(np.mean(np.concatenate(v))) if v else float("nan") for k, v in hits.items()}
        return {**out, "events": int(sum(len(v) for v in hits["true"]))}
