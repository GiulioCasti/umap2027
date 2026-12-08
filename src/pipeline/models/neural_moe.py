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
- **Person, org, network experts**: ``[SUM_s]`` and the source's ``max_len[s]`` most recent rows go
  through the source's own transformer encoder (``layers`` pre-norm layers, no causal mask: the whole
  history is before the cut; no positional encoding: time is the ``years_before`` cell). The candidate
  row, through the expert's own MLP, attends to the result (``[SUM_s]`` among the keys, so a one-round
  history always has a place to look) and the score is bilinear, ``s_s(c) = c_s' W_s a_s(c) / sqrt(d)``:
  no term of the candidate alone, which would learn popularity instead of reading the history.
- The **network** expert also sees how many of the person's usual co-investors invested in the
  candidate's company before the cut (``prior_network``, added to its copy of the candidate). The org
  has no such indicator: the companies of the org's portfolio are not candidates
  (:mod:`pipeline.candidates`), so it would always be 0; nor does the person (same reason).
- **Market expert**: linear in the market match columns, ``s_M(c) = sum_j theta_j m_j(c)``, ``theta_j =
  softplus(phi_j) >= 0``: it stays "follow what is frequent in the market now". A flexible market would
  learn the average taste of the training investors and take weight from the sources with a history.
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
from pipeline.models.tokens import TOKEN_SOURCES, Cells, RoundTokenizer, rows

log = logging.getLogger(__name__)


class _Net(nn.Module):
    def __init__(self, tok: RoundTokenizer, sources, n_gate, d, layers, row_layers, heads, dropout):
        super().__init__()
        self.sources, self.d = sources, d
        self.categorical, self.numeric, self.max_len = tok.categorical, tok.numeric, tok.max_len
        self.history = [s for s in sources if s in TOKEN_SOURCES]
        self.cells = Cells(tok.cat_sizes, tok.edges, 1, d, row_layers, heads, dropout)
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout, batch_first=True, norm_first=True)
        self.summary = nn.ParameterDict({s: nn.Parameter(torch.zeros(d)) for s in self.history})
        self.enc = nn.ModuleDict(
            {s: nn.TransformerEncoder(layer, layers, enable_nested_tensor=False) for s in self.history}
        )
        self.cand = nn.ModuleDict({s: nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d)) for s in self.history})
        self.cross = nn.ModuleDict(
            {s: nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True) for s in self.history}
        )
        self.bilinear = nn.ModuleDict({s: nn.Linear(d, d, bias=False) for s in self.history})
        self.phi = nn.Parameter(torch.zeros(tok.n_market))
        self.gate = nn.Linear(n_gate, len(sources))
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    def theta(self) -> torch.Tensor:
        return nn.functional.softplus(self.phi)

    def _history(self, h: torch.Tensor, b: dict, s: str) -> tuple[torch.Tensor, torch.Tensor]:
        """``[SUM_s]`` and the rows of source ``s`` (packed after the earlier sources): (B, 1 + max_len, d), mask."""
        j = TOKEN_SOURCES.index(s)
        mine = b["H_mask"] & (b["H_src"] == j)
        offset = (b["H_mask"] & (b["H_src"] < j)).sum(1, keepdim=True)
        k = torch.arange(self.max_len[s], device=h.device)
        valid = k < mine.sum(1, keepdim=True)
        idx = (offset + k).clamp(max=h.shape[1] - 1)
        rows_s = h.gather(1, idx.unsqueeze(-1).expand(-1, -1, self.d)) * valid.unsqueeze(-1)
        one = torch.ones(h.shape[0], 1, dtype=torch.bool, device=h.device)
        return torch.cat([self.summary[s].expand(h.shape[0], 1, -1), rows_s], 1), torch.cat([one, valid], 1)

    def experts(self, b: dict) -> torch.Tensor:
        """log P_s(c): (B, candidates, sources), -inf on padded candidates."""
        c = rows(self.cells, b, "C_", b["C_mask"], "prior_investor", self.categorical, self.numeric)
        if self.history:
            h = rows(self.cells, b, "H_", b["H_mask"], "coinvestor", self.categorical, self.numeric)
        out = []
        for s in self.sources:
            if s == "market":
                score = b["C_mkt"] @ self.theta()
            else:
                x, m = self._history(h, b, s)
                x = self.enc[s](x, src_key_padding_mask=~m)
                q = c + self.cells.numeric_cell("prior_network", b["C_prior_network"]) if s == "network" else c
                q = self.cand[s](q)
                a, _ = self.cross[s](q, x, x, key_padding_mask=~m, need_weights=False)
                score = (q * self.bilinear[s](a)).sum(-1) / math.sqrt(self.d)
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
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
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
