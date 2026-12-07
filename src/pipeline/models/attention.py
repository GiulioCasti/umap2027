"""One transformer over the rounds of every source: the prediction model (B).

**Tokens are cells** (as in the Relational Transformer, TabPFN, TabICL and FT-Transformer): every cell
of a row is a token, its value's embedding plus its column's embedding; attention runs first inside
a row (one summary token per row) and then across the rows of an event.

- A **history row** is a past round of the person, the org or the network (date < ``cut``; all the
  past with ``history_years: null``, the ``max_len`` most recent per source). Its cells: sector,
  stage, country, path, lead (categories); amount, company age, team size, years before the cut
  (numbers: piecewise linear encoding on ``ple_bins`` bins from training quantiles, a learned vector
  when missing); one cell per co-investing org (the orgs with at least ``min_investor_rounds`` rounds
  before the last training cut, at most ``max_investors`` per round).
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

import copy
import logging
from typing import Any

import numpy as np
import polars as pl
import torch
from torch import nn

from pipeline.config import apply_override
from pipeline.features.event import EVENT_CATEGORICAL, EVENT_NUMERIC, event_features
from pipeline.features.match import attributes, match_features
from pipeline.histories import SOURCES
from pipeline.models.base import ChoiceData

log = logging.getLogger(__name__)

#: The sources read row by row (the market is a summary of the candidate).
TOKEN_SOURCES = ("person", "org", "network")
PAD, UNSEEN = 0, 1
#: The cells of a round (history and candidate rows); a candidate has no lead and no years before the cut.
ROUND_CATEGORICAL = ("sector", "stage", "country", "path", "lead")
ROUND_NUMERIC = ("amount", "company_age", "team_size", "years_before")
#: Column ids: the round cells, the two investor columns, the person's cells.
COLUMNS = (*ROUND_CATEGORICAL, *ROUND_NUMERIC, "coinvestor", "prior_investor", *EVENT_CATEGORICAL, *EVENT_NUMERIC)


def padded(lists: pl.Series, width: int) -> np.ndarray:
    """A list column (null = empty, each list at most ``width`` long) as an int32 matrix padded with 0."""
    lens = lists.list.len().fill_null(0).cast(pl.Int64).to_numpy()
    out = np.zeros((len(lists), width), np.int32)
    flat = lists.explode().drop_nulls().to_numpy()
    rows = np.repeat(np.arange(len(lists)), lens)
    out[rows, np.arange(len(flat)) - np.repeat(np.cumsum(lens) - lens, lens)] = flat
    return out


def prior_investors(candidates: pl.DataFrame, tables: dict[str, pl.DataFrame], codes: pl.DataFrame) -> pl.DataFrame:
    """``row``, ``inv``: the coded investors (``codes``: ``org_id``, ``code``) of the candidate's company's rounds
    dated before the event's ``cut`` (``candidates``: ``row``, ``round_id``, ``cut``). Never the candidate round."""
    rounds = tables["rounds"].select("round_id", "company_id", "date")
    return (
        candidates.select("row", "round_id", "cut")
        .join(rounds.select("round_id", "company_id"), on="round_id")
        .join(
            rounds.select("company_id", pl.col("round_id").alias("prev"), pl.col("date").alias("prev_date")),
            on="company_id",
        )
        .filter(pl.col("prev_date") < pl.col("cut"))
        .join(tables["org_rounds"].select(pl.col("round_id").alias("prev"), "org_id"), on="prev")
        .join(codes, on="org_id")
        .group_by("row")
        .agg(pl.col("code").unique().sort().alias("inv"))
    )


def round_cells(tables: dict[str, pl.DataFrame]) -> pl.DataFrame:
    """Every round's own cells: ``round_id``, ``date``, sector, stage, country, path (strings), amount
    (log1p of millions), company_age (years at the round), team_size (as of the year before the round)."""
    return (
        tables["rounds"]
        .select("round_id", "company_id", "date", "stage", "amount")
        .join(
            tables["companies"].select("company_id", "industry_group", "country", "year_founded"),
            on="company_id",
            how="left",
        )
        .join(tables["startups"].select("round_id", "path", "team_size"), on="round_id", how="left")
        .select(
            "round_id",
            "date",
            pl.col("industry_group").fill_null("na").alias("sector"),
            "stage",
            "country",
            pl.col("path").fill_null("na"),
            pl.col("amount").log1p().alias("amount"),
            (pl.col("date").dt.year() - pl.col("year_founded")).cast(pl.Float64).alias("company_age"),
            pl.col("team_size").cast(pl.Float64),
        )
    )


def ple(x: torch.Tensor, edges: torch.Tensor) -> torch.Tensor:
    """Piecewise linear encoding (Gorishniy et al., 2022): one component per bin, 0 below it, 1 above it,
    linear inside it. ``x``: any shape; ``edges``: the bins' edges (increasing)."""
    lo, hi = edges[:-1], edges[1:]
    return ((x.unsqueeze(-1) - lo) / (hi - lo)).clamp(0, 1)


class _Cells(nn.Module):
    """Rows of cells -> one vector per row: value + column embeddings, a row token, attention inside the row."""

    def __init__(
        self, cat_sizes: dict[str, int], edges: dict[str, np.ndarray], n_investors: int, d, layers, heads, dropout
    ):
        super().__init__()
        self.cat = nn.ModuleDict({c: nn.Embedding(n, d, padding_idx=PAD) for c, n in cat_sizes.items()})
        self.numeric = list(edges)
        for c, e in edges.items():
            self.register_buffer(f"edges_{c}", torch.tensor(e, dtype=torch.float32))
        self.num = nn.ModuleDict({c: nn.Linear(len(e) - 1, d) for c, e in edges.items()})
        self.missing = nn.ParameterDict({c: nn.Parameter(torch.zeros(d)) for c in edges})
        self.inv = nn.Embedding(n_investors, d, padding_idx=PAD)
        self.column = nn.Embedding(len(COLUMNS), d)
        self.row = nn.Parameter(torch.zeros(d))
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)

    def forward(self, cat: dict, num: dict, num_on: dict, inv: torch.Tensor, inv_column: str) -> torch.Tensor:
        """``cat``/``num``/``num_on``: column -> (N,) values (num NaN = missing, num_on False = no cell);
        ``inv``: (N, K) investor codes (0 = no cell). Returns (N, d)."""
        cells, on = [], []
        for c, v in cat.items():
            cells.append(self.cat[c](v) + self.column.weight[COLUMNS.index(c)])
            on.append(v != PAD)
        for c, v in num.items():
            x = self.num[c](ple(torch.nan_to_num(v), getattr(self, f"edges_{c}")))
            x = torch.where(torch.isnan(v).unsqueeze(-1), self.missing[c].expand_as(x), x)
            cells.append(x + self.column.weight[COLUMNS.index(c)])
            on.append(num_on[c])
        n = inv.shape[0]
        x = torch.cat(
            [
                self.row.expand(n, 1, -1),
                torch.stack(cells, 1),
                self.inv(inv) + self.column.weight[COLUMNS.index(inv_column)],
            ],
            1,
        )
        mask = torch.cat([torch.ones(n, 1, dtype=torch.bool, device=inv.device), torch.stack(on, 1), inv != PAD], 1)
        return self.enc(x, src_key_padding_mask=~mask)[:, 0]


class _Net(nn.Module):
    def __init__(self, cat_sizes, edges, n_investors, n_market, d, layers, row_layers, heads, dropout):
        super().__init__()
        self.d = d
        self.cells = _Cells(cat_sizes, edges, n_investors, d, row_layers, heads, dropout)
        self.src = nn.Embedding(len(TOKEN_SOURCES), d)
        self.market = nn.Linear(n_market, d)
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.cand = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        self.cross = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.out = nn.Sequential(nn.Linear(4 * d, d), nn.GELU(), nn.Linear(d, 1))

    def _rows(self, b: dict, prefix: str, mask: torch.Tensor, inv_column: str, cat_cols, num_cols) -> torch.Tensor:
        """The row vectors of the rows of ``mask`` (the others zero): (B, R, d)."""
        out = torch.zeros(*mask.shape, self.d, device=mask.device)
        if mask.any():
            cat = {c: b[f"{prefix}cat"][..., i][mask] for i, c in enumerate(cat_cols)}
            num = {c: b[f"{prefix}num"][..., i][mask] for i, c in enumerate(num_cols)}
            on = {c: b[f"{prefix}num_on"][..., i][mask] for i, c in enumerate(num_cols)}
            out[mask] = self.cells(cat, num, on, b[f"{prefix}inv"][mask], inv_column)
        return out

    def forward(self, b):
        h = self._rows(b, "H_", b["H_mask"], "coinvestor", ROUND_CATEGORICAL, ROUND_NUMERIC) + self.src(b["H_src"])
        one = torch.ones(b["U_cat"].shape[0], 1, dtype=torch.bool, device=h.device)
        u = {k: v.unsqueeze(1) for k, v in b.items() if k.startswith("U_")}
        user = self._rows(u, "U_", one, "coinvestor", EVENT_CATEGORICAL, EVENT_NUMERIC)
        mask = torch.cat([one, b["H_mask"]], 1)
        x = self.enc(torch.cat([user, h], 1), src_key_padding_mask=~mask)
        c = self._rows(b, "C_", b["C_mask"], "prior_investor", ROUND_CATEGORICAL, ROUND_NUMERIC)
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

    # ------------------------------------------------------------------ vocabularies (training only)

    def _learn(self, train: ChoiceData) -> None:
        """Vocabularies, investor codes and PLE edges, from the rounds before the last training cut and the
        training events."""
        tables = train.tables
        last_cut = train.events["cut"].max()
        self.n_market = len(attributes(train.pipeline))
        self.rounds = round_cells(tables)
        seen = self.rounds.filter(pl.col("date") < last_cut)
        self.vocab = {c: self._codes_of(seen[c]) for c in ROUND_CATEGORICAL if c != "lead"}
        self.vocab["lead"] = {"false": 2, "true": 3, "null": 4}
        counts = (
            tables["org_rounds"]
            .filter(pl.col("date") < last_cut)
            .group_by("org_id")
            .agg(pl.col("round_id").n_unique().alias("n"))
            .filter(pl.col("n") >= self.min_investor_rounds)
            .sort("org_id")
        )
        self.investor_codes = counts.select("org_id", pl.int_range(2, counts.height + 2, dtype=pl.Int32).alias("code"))
        self.round_investors = (
            tables["org_rounds"]
            .select("round_id", "org_id")
            .join(self.investor_codes, on="org_id")
            .group_by("round_id")
            .agg(pl.col("code").unique().sort().head(self.max_investors).alias("inv"))
        )
        ev = event_features(train)
        self.vocab.update({c: self._codes_of(ev[c]) for c in EVENT_CATEGORICAL})
        values = {c: seen[c] for c in ROUND_NUMERIC if c != "years_before"}
        values["years_before"] = (last_cut - seen["date"]).dt.total_days() / 365.25
        values |= {c: self._signed_log(ev[c]) for c in EVENT_NUMERIC}
        self.edges = {c: self._edges(v) for c, v in values.items()}

    @staticmethod
    def _codes_of(values: pl.Series) -> dict[str, int]:
        """2.. for every value seen (0 = no cell, 1 = unseen)."""
        return {v: i + 2 for i, v in enumerate(sorted(values.drop_nulls().cast(pl.String).unique().to_list()))}

    def _edges(self, values: pl.Series) -> np.ndarray:
        x = values.cast(pl.Float64).drop_nulls().drop_nans().to_numpy()
        e = np.unique(np.quantile(x, np.linspace(0, 1, self.ple_bins + 1))) if len(x) else np.array([0.0])
        return e if len(e) > 1 else np.array([e[0], e[0] + 1.0])

    @staticmethod
    def _signed_log(s: pl.Series) -> pl.Series:
        x = s.cast(pl.Float64)
        return x.sign() * x.abs().log1p()

    def _cat(self, df: pl.DataFrame, cols) -> np.ndarray:
        return np.stack(
            [
                df[c]
                .cast(pl.String)
                .replace_strict(self.vocab[c], default=UNSEEN, return_dtype=pl.Int32)
                .fill_null(UNSEEN)
                .to_numpy()
                for c in cols
            ],
            -1,
        )

    # ------------------------------------------------------------------ inputs

    def _encode(self, data: ChoiceData, with_label: bool) -> dict[str, Any]:
        """The arrays of ``data`` (one quarter), one row per event."""
        tables = data.tables
        ev = (
            data.events.select("event_id", "cut", "quarter")
            .unique("event_id", maintain_order=True)
            .with_columns(pl.int_range(pl.len(), dtype=pl.Int64).alias("e"))
        )
        n, K = ev.height, self.max_investors
        nc, nn_ = len(ROUND_CATEGORICAL), len(ROUND_NUMERIC)
        sources = [s for s in TOKEN_SOURCES if s in self.active]
        L = sum(self.max_len[s] for s in sources)
        histories = copy.copy(data.histories)
        histories.years = self.history_years
        parts = []
        for j, s in enumerate(TOKEN_SOURCES):
            if s in sources:
                h = histories.frame(s, ev["event_id"]).sort(["event_id", "date"], descending=[False, True])
                h = h.group_by("event_id", maintain_order=True).head(self.max_len[s])
                parts.append(h.with_columns(pl.lit(j, pl.Int64).alias("src")))
        H = {
            "H_cat": np.zeros((n, L, nc), np.int32),
            "H_num": np.zeros((n, L, nn_), np.float32),
            "H_num_on": np.zeros((n, L, nn_), bool),
            "H_inv": np.zeros((n, L, K), np.int32),
            "H_src": np.zeros((n, L), np.int64),
            "H_mask": np.zeros((n, L), bool),
        }
        if parts:
            h = (
                pl.concat(parts)
                .join(ev.select("event_id", "e", "cut"), on="event_id")
                .join(self.rounds.drop("date"), on="round_id", how="left")
                .join(self.round_investors, on="round_id", how="left")
                .with_columns(
                    ((pl.col("cut") - pl.col("date")).dt.total_days() / 365.25).alias("years_before"),
                    pl.col("is_lead").cast(pl.String).fill_null("null").alias("lead"),
                )
                .sort("e", "src", "date", descending=[False, False, True])
                .with_columns(pl.int_range(pl.len()).over("e").alias("pos"))
            )
            e, p = h["e"].to_numpy(), h["pos"].to_numpy()
            H["H_cat"][e, p] = self._cat(h, ROUND_CATEGORICAL)
            H["H_num"][e, p] = h.select(pl.col(ROUND_NUMERIC).cast(pl.Float32).fill_null(float("nan"))).to_numpy()
            H["H_num_on"][e, p] = True
            H["H_inv"][e, p] = padded(h["inv"], K)
            H["H_src"][e, p] = h["src"].to_numpy()
            H["H_mask"][e, p] = True

        cols = ["event_id", "round_id"] + (["is_chosen"] if with_label else [])
        c = (
            data.candidates.select(cols)
            .with_row_index("row")
            .join(ev.select("event_id", "e", "cut"), on="event_id")
            .join(self.rounds.drop("date"), on="round_id", how="left")
            .sort("row")
            .with_columns(
                pl.int_range(pl.len()).over("e").alias("pos"),
                pl.lit(None, pl.String).alias("lead"),
                pl.lit(None, pl.Float64).alias("years_before"),
            )
        )
        c = c.join(prior_investors(c, tables, self.investor_codes), on="row", how="left", maintain_order="left")
        c = c.with_columns(pl.col("inv").list.head(K))
        if "market" in self.active:
            p = apply_override(data.pipeline, {"features": {"match": {"sources": []}}})
            mk = match_features(c.select("event_id", "round_id"), data.events, tables, p, data.histories)
            mk = mk.select("event_id", "round_id", pl.selectors.starts_with("match_market_"))
            c = c.join(mk, on=["event_id", "round_id"], how="left", maintain_order="left")
            market = c.select(pl.selectors.starts_with("match_market_")).fill_null(0).to_numpy().astype(np.float32)
        else:
            market = np.zeros((c.height, self.n_market), np.float32)
        Kc = int(c["pos"].max()) + 1 if c.height else 1
        e, p = c["e"].to_numpy(), c["pos"].to_numpy()
        C = {
            "C_cat": np.zeros((n, Kc, nc), np.int32),
            "C_num": np.zeros((n, Kc, nn_), np.float32),
            "C_num_on": np.zeros((n, Kc, nn_), bool),
            "C_inv": np.zeros((n, Kc, K), np.int32),
            "C_mkt": np.zeros((n, Kc, self.n_market), np.float32),
            "C_mask": np.zeros((n, Kc), bool),
        }
        cat = self._cat(c, ROUND_CATEGORICAL)
        cat[:, ROUND_CATEGORICAL.index("lead")] = PAD  # a candidate has no lead cell
        C["C_cat"][e, p] = cat
        C["C_num"][e, p] = c.select(pl.col(ROUND_NUMERIC).cast(pl.Float32).fill_null(float("nan"))).to_numpy()
        C["C_num_on"][e, p] = np.array([col != "years_before" for col in ROUND_NUMERIC])
        C["C_inv"][e, p] = padded(c["inv"], K)
        C["C_mkt"][e, p] = market
        C["C_mask"][e, p] = True

        f = ev.select("event_id").join(event_features(data), on="event_id", how="left", maintain_order="left")
        f = f.with_columns(pl.lit(0).alias(f"n_{s}") for s in TOKEN_SOURCES if s not in self.active)
        U = {
            "U_cat": self._cat(f, EVENT_CATEGORICAL),
            "U_num": np.stack(
                [self._signed_log(f[col]).cast(pl.Float32).fill_null(float("nan")).to_numpy() for col in EVENT_NUMERIC],
                -1,
            ),
            "U_num_on": np.ones((n, len(EVENT_NUMERIC)), bool),
            "U_inv": np.zeros((n, 1), np.int32),
        }
        out = {**H, **C, **U, "quarter": ev["quarter"].to_numpy(), "rows": c.select("row", "e", "pos")}
        if with_label:
            y = np.full(n, -1, np.int64)
            ch = c.filter(pl.col("is_chosen"))
            y[ch["e"].to_numpy()] = ch["pos"].to_numpy()
            out["y"] = y
        return out

    @staticmethod
    def _stack(parts: list[dict[str, Any]]) -> dict[str, Any]:
        """The arrays of several quarters, the candidates padded to the longest list."""
        Kc = max(p["C_mask"].shape[1] for p in parts)
        out = {}
        for k in parts[0]:
            if k == "rows":
                continue
            arrays = []
            for p in parts:
                a = p[k]
                if k.startswith("C_") and a.shape[1] < Kc:
                    a = np.concatenate([a, np.zeros((a.shape[0], Kc - a.shape[1], *a.shape[2:]), a.dtype)], 1)
                arrays.append(a)
            out[k] = np.concatenate(arrays)
        return out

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
        s = self._predict({k: v[idx] for k, v in t.items() if k != "rows"})
        y = t["y"][idx]
        return float(np.mean(1 / (1 + (s > s[np.arange(len(y)), y][:, None]).sum(1))))

    def _train(self, t: dict[str, Any], idx: np.ndarray, epochs: int, check: np.ndarray | None = None) -> list[float]:
        """A new net trained on events ``idx`` for ``epochs``; the MRR on ``check`` after each epoch."""
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        cat_sizes = {c: len(self.vocab[c]) + 2 for c in (*ROUND_CATEGORICAL, *EVENT_CATEGORICAL)}
        self.net = _Net(
            cat_sizes,
            self.edges,
            self.investor_codes.height + 2,
            self.n_market,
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
        self._learn(train)
        t = self._stack([self._encode(b, with_label=True) for b in train.sampled_batches() if b.events.height])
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
        t = self._encode(data, with_label=False)
        s = self._predict(t)
        r = t["rows"].sort("row")
        return data.candidates.select("event_id", "round_id").with_columns(
            pl.Series("score", s[r["e"].to_numpy(), r["pos"].to_numpy()], dtype=pl.Float64)
        )
