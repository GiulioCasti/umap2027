"""Rounds as rows of cell tokens and the attention blocks over them, shared by the transformer models
(:mod:`.attention_moe`, :mod:`.attention`): both see the same inputs, through the same pieces.

**Tokens are cells** (the feature tokenizer of FT-Transformer, Gorishniy et al., 2021): every cell of a
row is a token, its value's embedding plus its column's embedding. Categories get a learned embedding
(0 = no cell, 1 = a value never seen in training); numbers a piecewise linear encoding (Gorishniy et
al., 2022) on ``ple_bins`` bins from training quantiles, and a learned vector when missing. A ``[ROW]``
token and the cells of a row attend to each other through ``row_layers`` layers (:class:`Cells`).

**Blocks over a history** (as TabPFN v2 / TabICL, every cell stays a token): :class:`History` puts a
learned ``[SUM]`` row before the rows and alternates, in each :class:`RowColumnBlock`, the attention on
the **column** (each cell attends to the same column of the other rows, with a learned bias per head
on the years before the cut added to the logits) and on the **row**. :func:`column_readout`: each
candidate cell attends to the same column of a history, never to the other candidates. :class:`Popularity`:
the market added to the candidate's ``[ROW]`` token and the popularity g(c) read from it.

:class:`RoundTokenizer` learns the vocabularies and bin edges on the training set only (rounds before
the last training cut) and turns a :class:`ChoiceData` (one quarter) into arrays, one row per event:

- ``H_*``: the history rows of person, org and network (``data.histories``: ``features.history``, the
  same for every model; packed by source, ``H_src`` the source), each a past round: sector, stage, country, path; amount, company
  age, team size, the stage as a number (its place in ``pitchbook.round_types``, Angel < Seed < Early <
  Later), years before the cut. No lead and no investor ids (see :mod:`.attention_moe`);
- ``C_*``: the candidate rows, the same cells without years before the cut; ``C_chosen`` (with the labels),
  the chosen rounds; ``C_prior_network`` and ``C_prior_org``, log1p of how many of the usual co-investors of
  the person, and of the person's org at the cut, invested in the candidate's company before the cut
  (:data:`pipeline.features.candidate.PRIORS`; unused without the network, without the org); ``C_mkt``, the
  market match columns (one numeric cell each, ``market_<attribute>``, read only by g; unused without the
  market);
- ``U_*``: the person row: the history sizes of person, org and network, years since the last round, org size,
  the org's median round amount, investor type, role group; the cells of an inactive source
  (:data:`pipeline.models.base.SOURCE_CELLS`) off.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl
import torch
from torch import nn

from pipeline.config import apply_override
from pipeline.features.candidate import PRIORS, round_cells
from pipeline.features.event import EVENT_CATEGORICAL, event_features
from pipeline.features.match import attributes, match_features
from pipeline.models.base import ChoiceData, inactive_cells

#: The sources read row by row (the market is a summary of the candidate).
TOKEN_SOURCES = ("person", "org", "network")
#: Category codes: no cell (padding, or a cell that does not exist), a value not seen in training, a missing value.
PAD, UNSEEN, MISSING = 0, 1, 2
#: The cells of a round (history and candidate rows); a candidate has no years before the cut.
ROUND_CATEGORICAL = ("sector", "stage", "country", "path")
#: ``years_before`` last: the candidates have no such cell and drop the last token (:func:`candidate_tokens`).
ROUND_NUMERIC = ("amount", "company_age", "team_size", "stage_rank", "years_before")
#: The cells of the person row: the inputs of the AttentionMoE's gate.
PERSON_CATEGORICAL = tuple(EVENT_CATEGORICAL)
PERSON_NUMERIC = ("n_person", "n_org", "n_network", "years_since_last", "org_size", "org_median_round_amount")
#: Every attribute ``features.match.attributes`` can list: one market cell each.
MARKET_ATTRIBUTES = ("sector", "stage", "country", "size", "age", "path", "team_size")
#: Column ids.
COLUMNS = (
    *ROUND_CATEGORICAL,
    *ROUND_NUMERIC,
    *PERSON_CATEGORICAL,
    *PERSON_NUMERIC,
    "prior_network",
    "prior_org",
    *(f"market_{a}" for a in MARKET_ATTRIBUTES),
)


def ple(x: torch.Tensor, edges: torch.Tensor) -> torch.Tensor:
    """Piecewise linear encoding (Gorishniy et al., 2022): one component per bin, 0 below it, 1 above it,
    linear inside it. ``x``: any shape; ``edges``: the bins' edges (increasing)."""
    lo, hi = edges[:-1], edges[1:]
    return ((x.unsqueeze(-1) - lo) / (hi - lo)).clamp(0, 1)


class Cells(nn.Module):
    """Rows of cells -> tokens: value + column embeddings, a row token, attention inside the row."""

    def __init__(self, cat_sizes: dict[str, int], edges: dict[str, np.ndarray], d, layers, heads, dropout):
        super().__init__()
        self.cat = nn.ModuleDict({c: nn.Embedding(n, d, padding_idx=PAD) for c, n in cat_sizes.items()})
        for c, e in edges.items():
            self.register_buffer(f"edges_{c}", torch.tensor(e, dtype=torch.float32))
        self.num = nn.ModuleDict({c: nn.Linear(len(e) - 1, d) for c, e in edges.items()})
        self.missing = nn.ParameterDict({c: nn.Parameter(torch.zeros(d)) for c in edges})
        self.column = nn.Embedding(len(COLUMNS), d)
        self.row = nn.Parameter(torch.zeros(d))
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout, "gelu", batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)

    def numeric_cell(self, c: str, v: torch.Tensor) -> torch.Tensor:
        """The token of numeric column ``c`` for values ``v`` (any shape, NaN = missing): shape (*v.shape, d)."""
        x = self.num[c](ple(torch.nan_to_num(v), getattr(self, f"edges_{c}")))
        x = torch.where(torch.isnan(v).unsqueeze(-1), self.missing[c].expand_as(x), x)
        return x + self.column.weight[COLUMNS.index(c)]

    def tokens(self, cat: dict, num: dict, num_on: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """``cat``/``num``/``num_on``: column -> (N,) values (num NaN = missing, num_on False = no cell). Every
        token after the row attention, ``[ROW]`` first then the cells in the order of ``cat``, ``num``:
        (N, 1 + cells, d), and which are there (N, 1 + cells)."""
        cells, on = [], []
        for c, v in cat.items():
            cells.append(self.cat[c](v) + self.column.weight[COLUMNS.index(c)])
            on.append(v != PAD)
        for c, v in num.items():
            cells.append(self.numeric_cell(c, v))
            on.append(num_on[c])
        n = cells[0].shape[0]
        x = torch.cat([self.row.expand(n, 1, -1), torch.stack(cells, 1)], 1)
        mask = torch.cat([torch.ones(n, 1, dtype=torch.bool, device=x.device), torch.stack(on, 1)], 1)
        return self.enc(x, src_key_padding_mask=~mask), mask


def _inputs(b: dict, prefix: str, mask: torch.Tensor, cat_cols, num_cols):
    cat = {c: b[f"{prefix}cat"][..., i][mask] for i, c in enumerate(cat_cols)}
    num = {c: b[f"{prefix}num"][..., i][mask] for i, c in enumerate(num_cols)}
    on = {c: b[f"{prefix}num_on"][..., i][mask] for i, c in enumerate(num_cols)}
    return cat, num, on


def row_tokens(cells: Cells, b: dict, prefix: str, mask: torch.Tensor, cat_cols, num_cols):
    """Every token of the rows of ``mask``: (B, R, 1 + cells, d) (zero on the other rows) and which are there
    (B, R, 1 + cells) (False on the other rows)."""
    n = 1 + len(cat_cols) + len(num_cols)
    out = torch.zeros(*mask.shape, n, cells.row.shape[0], device=mask.device)
    on = torch.zeros(*mask.shape, n, dtype=torch.bool, device=mask.device)
    if mask.any():
        out[mask], on[mask] = cells.tokens(*_inputs(b, prefix, mask, cat_cols, num_cols))
    return out, on


class MultiHead(nn.Module):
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


def _per_column(bias: torch.Tensor, T: int) -> torch.Tensor:
    """(B, heads, R) -> (B * T, heads, 1, R): the same bias for every column."""
    B, H, R = bias.shape
    return bias.unsqueeze(1).expand(-1, T, -1, -1).reshape(B * T, H, 1, R)


class RowColumnBlock(nn.Module):
    """One layer over rows of cell tokens (B, R, T, d), pre-norm: attention on the column (each cell looks at
    the same column of the other rows, with the time bias), then on the row (the cells of a round look at
    each other), then a feed-forward on every token."""

    def __init__(self, d, heads, dropout):
        super().__init__()
        self.col, self.row = MultiHead(d, heads, dropout), MultiHead(d, heads, dropout)
        self.norms = nn.ModuleList(nn.LayerNorm(d) for _ in range(3))
        self.ffn = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * d, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        """``bias``: (B, heads, R) the time bias of each row as a key (-inf = no row). Every cell of a history row
        is there (a missing value has its own vector), so the row attention has no mask."""
        B, R, T, d = x.shape
        h = self.norms[0](x).transpose(1, 2).reshape(B * T, R, d)
        x = x + self.drop(self.col(h, h, _per_column(bias, T)).reshape(B, T, R, d).transpose(1, 2))
        h = self.norms[1](x).reshape(B * R, T, d)
        x = x + self.drop(self.row(h, h).reshape(B, R, T, d))
        return x + self.drop(self.ffn(self.norms[2](x)))


class History(nn.Module):
    """A learned ``[SUM]`` row (plus ``extra``, if given) before the rows of a history, ``layers``
    :class:`RowColumnBlock` with a learned time bias per head on the years before the cut (starting at 0),
    then a final norm. ``[SUM]`` is always a key, so a one-round history always has a place to look."""

    def __init__(self, n_cells: int, d, heads, layers, dropout, n_year_bins: int):
        super().__init__()
        self.summary = nn.Parameter(0.02 * torch.randn(n_cells, d))
        self.time = nn.Linear(n_year_bins, heads)
        nn.init.zeros_(self.time.weight)
        nn.init.zeros_(self.time.bias)
        self.time_summary = nn.Parameter(torch.zeros(heads))
        self.blocks = nn.ModuleList(RowColumnBlock(d, heads, dropout) for _ in range(layers))
        self.norm = nn.LayerNorm(d)

    def forward(self, x, years, valid, edges, extra: torch.Tensor | None = None):
        """``x``: (B, L, T, d) the rows; ``years``: (B, L) years before the cut; ``valid``: (B, L) which rows are
        there; ``extra``: (B, 1, d) added to the ``[SUM]`` tokens. Returns the tokens (B, 1 + L, T, d) and each
        row's time bias as a key (B, heads, 1 + L)."""
        B, _, T, d = x.shape
        bias = self.time(ple(years, edges)).masked_fill(~valid[..., None], float("-inf"))
        bias = torch.cat([self.time_summary.expand(B, 1, -1), bias], 1).transpose(1, 2)
        s = self.summary.expand(B, 1, T, d)
        if extra is not None:
            s = s + extra.unsqueeze(2)
        x = torch.cat([s, x], 1)
        for block in self.blocks:
            x = block(x, bias)
        return self.norm(x), bias


def candidate_tokens(cells: Cells, b: dict, categorical, numeric) -> tuple[torch.Tensor, torch.Tensor]:
    """The candidates' tokens after the row attention without the last one, years before the cut, which a
    candidate does not have (B, K, T - 1, d), and which are there, the ``[ROW]`` token always (B, K, T - 1)."""
    c, on = row_tokens(cells, b, "C_", b["C_mask"], categorical, numeric)
    on = on[:, :, :-1].clone()
    on[..., 0] = True
    return c[:, :, :-1], on


def column_readout(attn: MultiHead, q: torch.Tensor, x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """Each candidate cell ``q`` (B, K, T, d) attends to the same column of the history ``x`` (B, R, T', d), with
    the history's time ``bias`` (B, heads, R), never to the other candidates: (B, K, T, d). The history's
    columns past T (years before the cut, which the candidates lack) are not read."""
    B, K, T, d = q.shape
    x = x[:, :, :T]
    R = x.shape[1]
    a = attn(q.transpose(1, 2).reshape(B * T, K, d), x.transpose(1, 2).reshape(B * T, R, d), _per_column(bias, T))
    return a.reshape(B, T, K, d).transpose(1, 2)


class Popularity(nn.Module):
    """The popularity g(c): an MLP (d -> d -> 1, GELU) of the candidate's ``[ROW]`` token plus, with the market
    active, one numeric cell per market share (``C_mkt``: PLE, linear map, column embedding, as every number
    of the transformers); one number per candidate. The market enters only here: the ``[ROW]`` token the rest
    of the model reads stays without it, so the market moves every expert's candidates alike and never a
    source's own comparison. g sees what the round is and the market, never the access counts, the histories
    or the person."""

    def __init__(self, market: tuple[str, ...], d: int):
        super().__init__()
        self.market = market  # the market attributes, () without the market
        self.g = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))

    def forward(self, cells: Cells, row: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        """``row``: (B, K, d) the candidates' ``[ROW]`` tokens; ``m``: (B, K, attributes). g: (B, K)."""
        for i, a in enumerate(self.market):
            row = row + cells.numeric_cell(f"market_{a}", m[..., i])
        return self.g(row).squeeze(-1)


def chosen_pairs(t: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """(event, position) of every chosen round of the encoded arrays ``t``: one training example each."""
    return np.nonzero(t["C_chosen"])


def event_weights(t: dict[str, Any], E: np.ndarray) -> np.ndarray:
    """1/n for each example (of :func:`chosen_pairs`) of an event with n chosen rounds: in the loss every event
    weighs 1, as in the evaluation (metrics per event) and in LightGBM (one query group per event)."""
    return (1.0 / t["C_chosen"].sum(1)[E]).astype(np.float32)


def ndcg_at_10(s: np.ndarray, chosen: np.ndarray, mask: np.ndarray) -> float:
    """Mean over the events of NDCG@10, as :func:`pipeline.evaluation.per_event`: ``s`` (events, K) the scores
    with all the event's chosen rounds among the candidates, ``chosen`` and ``mask`` (events, K) the chosen
    rounds and the candidates. A position is 1 + the candidates scoring higher, ties counting half."""
    s = np.where(mask, s, -np.inf)
    E, P = np.nonzero(chosen & mask)
    own = s[E, P][:, None]
    position = 1 + (s[E] > own).sum(1) + 0.5 * ((s[E] == own).sum(1) - 1)
    dcg = np.bincount(E, np.where(position <= 10, 1 / np.log2(1 + position), 0.0), minlength=len(s))
    n = (chosen & mask).sum(1).clip(max=10)
    idcg = np.cumsum([0.0, *(1 / np.log2(1 + i) for i in range(1, 11))])[n]
    return float(np.mean(dcg[n > 0] / idcg[n > 0]))


def alone(b: dict[str, torch.Tensor], pos: torch.Tensor) -> dict[str, torch.Tensor]:
    """The batch ``b`` (one row per example) where the chosen round at ``pos`` is the only positive: the event's
    other chosen rounds are not candidates (neither positives nor negatives)."""
    other = b["C_chosen"].clone()
    other[torch.arange(len(pos), device=pos.device), pos] = False
    return dict(b, C_mask=b["C_mask"] & ~other)


def eval_step(batch_size: int, n_candidates: int) -> int:
    """Events per forward pass when scoring: ``4 * batch_size`` with 512 candidates, fewer with more (all the
    candidates of a quarter: ~3,000)."""
    return max(1, 4 * batch_size * 512 // max(n_candidates, 1))


class RoundTokenizer:
    """Vocabularies and bin edges (:meth:`learn`, training only) and the arrays of a quarter (:meth:`encode`)."""

    def __init__(self, ple_bins: int = 8):
        self.ple_bins = ple_bins
        self.categorical, self.numeric = ROUND_CATEGORICAL, ROUND_NUMERIC

    # ------------------------------------------------------------------ vocabularies (training only)

    def learn(self, train: ChoiceData) -> None:
        """Vocabularies and PLE edges, from the rounds before the last training cut and the training events."""
        if not train.histories.max_len:
            raise ValueError("the histories need a max_len (features.history)")
        self.max_len = train.histories.max_len
        last_cut = train.events["cut"].max()
        self.market = attributes(train.pipeline)
        self.n_market = len(self.market)
        self.rounds = round_cells(train.tables, train.pipeline)
        seen = self.rounds.filter(pl.col("date") < last_cut)
        self.vocab = {c: self._codes_of(seen[c]) for c in ROUND_CATEGORICAL}
        ev = event_features(train)
        self.vocab.update({c: self._codes_of(ev[c]) for c in PERSON_CATEGORICAL})
        values = {c: seen[c] for c in self.numeric if c != "years_before"}
        values["years_before"] = (last_cut - seen["date"]).dt.total_days() / 365.25
        values |= {c: self._signed_log(ev[c]) for c in PERSON_NUMERIC}
        self.edges = {c: self._edges(v) for c, v in values.items()}

    def learn_candidate_edges(self, t: dict[str, Any]) -> None:
        """The edges of the candidate's market cells and access counts, from the encoded training arrays ``t``.
        Market: the quantiles of each share over the training candidates. Access: most candidates have none, so
        the bins are the quantiles of the others, 0 below them."""
        shares = t["C_mkt"][t["C_mask"]]
        for i, a in enumerate(self.market):
            self.edges[f"market_{a}"] = self._edges(pl.Series(shares[:, i]))
        for s in PRIORS:
            v = t[f"C_prior_{s}"][t["C_mask"]]
            v = v[v > 0]
            self.edges[f"prior_{s}"] = (
                np.unique(np.r_[0.0, self._edges(pl.Series(v))]) if len(v) else np.array([0.0, 1.0])
            )

    @property
    def cat_sizes(self) -> dict[str, int]:
        return {c: len(self.vocab[c]) + 3 for c in (*ROUND_CATEGORICAL, *PERSON_CATEGORICAL)}

    @staticmethod
    def _codes_of(values: pl.Series) -> dict[str, int]:
        """3.. for every value seen (:data:`PAD`, :data:`UNSEEN`, :data:`MISSING` before)."""
        return {v: i + 3 for i, v in enumerate(sorted(values.drop_nulls().cast(pl.String).unique().to_list()))}

    def _edges(self, values: pl.Series) -> np.ndarray:
        x = values.cast(pl.Float64).drop_nulls().drop_nans().to_numpy()
        e = np.unique(np.quantile(x, np.linspace(0, 1, self.ple_bins + 1))) if len(x) else np.array([0.0])
        return e if len(e) > 1 else np.array([e[0], e[0] + 1.0])

    @staticmethod
    def _signed_log(s: pl.Series) -> pl.Series:
        x = s.cast(pl.Float64)
        return x.sign() * x.abs().log1p()

    def _cat(self, df: pl.DataFrame, cols) -> np.ndarray:
        """The codes of ``cols``: a value seen in training, :data:`UNSEEN`, or :data:`MISSING` (null)."""
        codes = [
            pl.when(pl.col(c).is_null())
            .then(MISSING)
            .otherwise(pl.col(c).cast(pl.String).replace_strict(self.vocab[c], default=UNSEEN, return_dtype=pl.Int32))
            .alias(c)
            for c in cols
        ]
        return df.select(codes).to_numpy().astype(np.int32)

    # ------------------------------------------------------------------ inputs

    def encode(self, data: ChoiceData, active: tuple[str, ...], with_label: bool) -> dict[str, Any]:
        """The arrays of ``data`` (one quarter), one row per event; ``active``: the sources in use."""
        tables = data.tables
        ev = (
            data.events.select("event_id", "cut", "quarter")
            .unique("event_id", maintain_order=True)
            .with_columns(pl.int_range(pl.len(), dtype=pl.Int64).alias("e"))
        )
        n = ev.height
        nc, nn_ = len(self.categorical), len(self.numeric)
        sources = [s for s in TOKEN_SOURCES if s in active]
        L = sum(self.max_len[s] for s in sources)
        parts = [
            data.histories.frame(s, ev["event_id"]).with_columns(pl.lit(j, pl.Int64).alias("src"))
            for j, s in enumerate(TOKEN_SOURCES)
            if s in sources
        ]
        H = {
            "H_cat": np.zeros((n, L, nc), np.int32),
            "H_num": np.zeros((n, L, nn_), np.float32),
            "H_num_on": np.zeros((n, L, nn_), bool),
            "H_src": np.zeros((n, L), np.int64),
            "H_mask": np.zeros((n, L), bool),
        }
        if parts:
            h = (
                pl.concat(parts)
                .join(ev.select("event_id", "e", "cut"), on="event_id")
                .join(self.rounds.drop("date"), on="round_id", how="left")
                .with_columns(((pl.col("cut") - pl.col("date")).dt.total_days() / 365.25).alias("years_before"))
                .sort("e", "src", "date", descending=[False, False, True])
                .with_columns(pl.int_range(pl.len()).over("e").alias("pos"))
            )
            e, p = h["e"].to_numpy(), h["pos"].to_numpy()
            H["H_cat"][e, p] = self._cat(h, self.categorical)
            H["H_num"][e, p] = h.select(pl.col(self.numeric).cast(pl.Float32).fill_null(float("nan"))).to_numpy()
            H["H_num_on"][e, p] = True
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
                pl.lit(None, pl.Float64).alias("years_before"),
            )
        )
        if "market" in active:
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
            "C_mkt": np.zeros((n, Kc, self.n_market), np.float32),
            **{f"C_prior_{s}": np.zeros((n, Kc), np.float32) for s in PRIORS},
            "C_mask": np.zeros((n, Kc), bool),
        }
        C["C_cat"][e, p] = self._cat(c, self.categorical)
        C["C_num"][e, p] = c.select(pl.col(self.numeric).cast(pl.Float32).fill_null(float("nan"))).to_numpy()
        C["C_num_on"][e, p] = np.array([col != "years_before" for col in self.numeric])
        for s, count in PRIORS.items():
            if s in active:
                C[f"C_prior_{s}"][e, p] = np.log1p(count(c, tables, data.histories))
        C["C_mkt"][e, p] = market
        C["C_mask"][e, p] = True
        if with_label:
            C["C_chosen"] = np.zeros((n, Kc), bool)
            C["C_chosen"][e, p] = c["is_chosen"].to_numpy()

        f = ev.select("event_id").join(event_features(data), on="event_id", how="left", maintain_order="left")
        U = {
            # an angel has no org, hence no role: no cell (investor_type already says Angel), not a missing value
            "U_cat": np.where(
                np.isin(np.arange(len(PERSON_CATEGORICAL)), [PERSON_CATEGORICAL.index("role_group")])
                & f["role_group"].is_null().to_numpy()[:, None],
                PAD,
                self._cat(f, PERSON_CATEGORICAL),
            ),
            "U_num": np.stack(
                [
                    self._signed_log(f[col]).cast(pl.Float32).fill_null(float("nan")).to_numpy()
                    for col in PERSON_NUMERIC
                ],
                -1,
            ),
            # the cells of the inactive sources are off (not there), not 0 (an empty history)
            "U_num_on": np.tile([c not in inactive_cells(active) for c in PERSON_NUMERIC], (n, 1)),
        }
        out = {
            **H,
            **C,
            **U,
            "event_id": ev["event_id"],
            "quarter": ev["quarter"].to_numpy(),
            "rows": c.select("row", "e", "pos"),
        }
        return out

    @staticmethod
    def stack(parts: list[dict[str, Any]]) -> dict[str, Any]:
        """The arrays of several quarters, the candidates padded to the longest list."""
        Kc = max(p["C_mask"].shape[1] for p in parts)
        out = {}
        for k in parts[0]:
            if k in ("rows", "event_id"):
                continue
            arrays = []
            for p in parts:
                a = p[k]
                if k.startswith("C_") and a.shape[1] < Kc:
                    a = np.concatenate([a, np.zeros((a.shape[0], Kc - a.shape[1], *a.shape[2:]), a.dtype)], 1)
                arrays.append(a)
            out[k] = np.concatenate(arrays)
        out["event_id"] = pl.concat([p["event_id"] for p in parts])
        return out
