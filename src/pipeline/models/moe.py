"""MoE: a mixture of one expert per source with a learned gate (its gate weights are the answer to the research question).

For an event with features x and a candidate c:

    P(c) = sum_s w_s(x) * P_s(c),   P_s(c) = softmax over the event's candidates of sum_j theta_sj * f_sj(c)

- **Experts**: ``f_sj`` are the match columns of source s (step 6): for person, org and network
  the attributes of ``features.match.attributes`` at each of its decays (14 columns with seven
  attributes and decays 0 and 0.5); for the market one column per attribute. ``theta_sj >= 0``: an expert stays "choose what looks
  like this source's history" (a negative weight would let it reward what does *not* look
  like its source, and its gate weight would no longer read as "how much this source
  counts"). Every expert is normalised over the **same** candidates (the common sampler),
  so the mixture is a choice model on that set.
- **Gate**: ``w(x) = softmax(W x + b)`` over the active sources, the last one as reference
  (logit 0). A source whose history is empty is **masked** (weight 0): its expert gives every
  candidate the same score (the profile is the prior), so its weight would not be identified. An event with no
  active source left (an ablation without person and market) keeps them all. ``x``: log1p of
  the three history sizes, ``years_since_last``, log1p(``org_size``) and
  log1p(``org_median_round_amount``), each with a missing indicator (missing -> 0), one-hot ``investor_type`` and ``role_group`` (training categories; unseen
  -> all zero), or with ``encoding="frequency"`` each of the two as its share among the
  training events (unseen -> 0); numeric columns standardised on the training set.
- **Start**: each expert sums its source's match columns without decay, at a temperature ``beta_s``
  (the grid value of ``betas`` that best explains the training choices with expert s alone,
  on the events where s has a history: :func:`fit_betas`), so ``theta`` starts at ``beta_s``
  on the columns without decay and 0 elsewhere; the gate starts at its optimum for those
  experts.
- **Fit**: maximise ``sum_e log sum_s w_s(x_e) P_s(chosen_e) - l2 * ||W||^2 - l2_theta *
  ||theta - theta_start||^2`` jointly in ``theta`` (bounded at 0) and the gate, with L-BFGS-B
  and analytic gradients: for the gate logits ``w - r`` (``r`` the posterior
  responsibilities), for ``theta_s`` ``sum_e r_es (f_s(chosen_e) - E_{P_s}[f_s])``. The match
  columns of the training candidates are computed once and kept in float32 during the fit
  (the arithmetic is float64).

:meth:`source_weights` gives the prior weights ``w_s(x)``; :meth:`responsibilities` the
posterior ``r_es`` (uses the chosen round: for the analysis only, never in :meth:`score`);
:meth:`attribute_weights` the ``theta``.
"""

from __future__ import annotations

import numpy as np
import polars as pl
from scipy.optimize import minimize

from pipeline.config import apply_override
from pipeline.features.event import category_frequencies, event_features, frequency_encoded
from pipeline.features.match import attributes, column_name, match_features
from pipeline.histories import SOURCES
from pipeline.models.base import ChoiceData

CATEGORICAL = ["investor_type", "role_group"]


def one_positive_each(f: pl.DataFrame) -> pl.DataFrame:
    """The rows of ``f`` (``event_id``, ``round_id``, ``is_chosen``, ...) once per chosen round: that round and the
    event's negatives, the other chosen rounds left out (``_seg`` = event|round), sorted by ``_seg``."""
    pos = f.filter(pl.col("is_chosen")).with_columns(pl.format("{}|{}", "event_id", "round_id").alias("_seg"))
    neg = f.filter(~pl.col("is_chosen")).join(pos.select("event_id", "_seg"), on="event_id")
    return pl.concat([pos, neg.select(pos.columns)]).sort("_seg", "round_id")


def _segments(event_ids: pl.Series) -> np.ndarray:
    """Start index of each event's rows (rows sorted by event)."""
    return (
        np.flatnonzero(np.r_[True, (event_ids[1:] != event_ids[:-1]).to_numpy()])
        if len(event_ids)
        else np.array([], dtype=int)
    )


def _segment_logsumexp_1d(u: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """logsumexp of ``u`` (rows) within each segment."""
    m = np.maximum.reduceat(u, starts)
    return m + np.log(np.add.reduceat(np.exp(u - np.repeat(m, np.diff(np.r_[starts, len(u)]))), starts))


#: Rows per block when a float32 matrix meets float64 weights: the block is cast, never the whole matrix
#: (a 7-million-row cast would allocate ~1 GB at every step of the optimiser).
BLOCK = 1 << 18


def _matvec(F: np.ndarray, v: np.ndarray) -> np.ndarray:
    """``F @ v`` in float64 for a float32 ``F`` (rows x columns), a block of rows at a time."""
    out = np.empty(len(F))
    for i in range(0, len(F), BLOCK):
        out[i : i + BLOCK] = F[i : i + BLOCK].astype(np.float64) @ v
    return out


def _rmatvec(F: np.ndarray, w: np.ndarray) -> np.ndarray:
    """``F.T @ w`` in float64 for a float32 ``F``, a block of rows at a time (fixed blocks: the same sum in every run)."""
    out = np.zeros(F.shape[1])
    for i in range(0, len(F), BLOCK):
        out += F[i : i + BLOCK].astype(np.float64).T @ w[i : i + BLOCK]
    return out


def _segment_logsumexp(z: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """logsumexp of the rows of ``z`` (rows x k) within each segment: (segments x k)."""
    m = np.maximum.reduceat(z, starts, axis=0)
    counts = np.diff(np.r_[starts, len(z)])
    return m + np.log(np.add.reduceat(np.exp(z - np.repeat(m, counts, axis=0)), starts, axis=0))


def fit_betas(C: np.ndarray, L: np.ndarray, available: np.ndarray, betas: np.ndarray) -> list[int]:
    """For each source, the index of the grid value of ``betas`` that maximises the log-likelihood of the
    chosen rounds, ``beta * C - L``, over the events where the source is available.

    :param C: Score of the chosen round (events x sources).
    :param L: log of the normaliser of each event, source and beta (events x sources x betas).
    :param available: Where the source has a history (events x sources): elsewhere the expert's profile
        is the prior, which says nothing about the person, so those events do not set its temperature.
    """
    ll = ((betas[None, None, :] * C[:, :, None] - L) * available[:, :, None]).sum(0)  # sources x betas
    return [int(j) for j in ll.argmax(1)]


class GateInputs:
    """The inputs of a gate over the sources (the MoE's, shared by :mod:`.attention_moe`, which asks for its
    sources with a history only): ``x`` (see the module docstring) and which sources an event can weigh. Means,
    standard deviations and categories from the training events (``fit=True``)."""

    def __init__(self, encoding: str = "onehot"):
        if encoding not in ("onehot", "frequency"):
            raise ValueError(f"encoding must be onehot or frequency, got {encoding!r}")
        self.encoding = encoding
        self.categories: dict[str, list[str]] = {}
        self.frequencies: dict[str, dict[str, float]] = {}

    def __call__(
        self, data: ChoiceData, sources: tuple[str, ...], fit: bool = False
    ) -> tuple[pl.Series, np.ndarray, np.ndarray]:
        """``event_id``, design matrix X and availability mask (events x ``sources``), sorted by event."""
        f = event_features(data).sort("event_id")
        if fit and self.encoding == "frequency":
            self.frequencies = category_frequencies(f)
        num = (
            f.select(
                *[pl.col(f"n_{s}").fill_null(0).log1p().alias(f"n_{s}") for s in ("person", "org", "network")],
                pl.col("years_since_last").fill_null(0.0),
                pl.col("years_since_last").is_null().cast(pl.Float64).alias("years_missing"),
                pl.col("org_size").fill_null(0).log1p().alias("org_size"),
                pl.col("org_size").is_null().cast(pl.Float64).alias("org_size_missing"),
                pl.col("org_median_round_amount").fill_null(0).log1p().alias("org_median_round_amount"),
                pl.col("org_median_round_amount").is_null().cast(pl.Float64).alias("org_median_round_amount_missing"),
                # frequency encoding: each category as its training share, standardised with the numeric columns
                *(
                    [frequency_encoded(c, self.frequencies) for c in CATEGORICAL]
                    if self.encoding == "frequency"
                    else []
                ),
            )
            .to_numpy()
            .astype(float)
        )
        cats = {c: f[c].fill_null("null") for c in CATEGORICAL}
        if fit:
            self.mean, self.std = num.mean(0), num.std(0)
            self.std[self.std == 0] = 1.0
            self.categories = (
                {c: sorted(v.unique().to_list()) for c, v in cats.items()} if self.encoding == "onehot" else {}
            )
        onehot = [
            np.stack([(cats[c] == v).to_numpy() for v in vs], axis=1).astype(float) if vs else np.zeros((f.height, 0))
            for c, vs in self.categories.items()
        ]
        X = np.hstack([(num - self.mean) / self.std, *onehot])
        available = {
            "person": f["n_person"].fill_null(0) > 0,
            "org": f["n_org"].fill_null(0) > 0,
            "network": f["n_network"].fill_null(0) > 0,
            "market": pl.Series([True] * f.height),
        }
        mask = np.stack([available[s].to_numpy() for s in sources], axis=1)
        mask[~mask.any(1)] = True  # no active source has a history (an ablation): all unmasked, all are the market
        return f["event_id"], X, mask


class MoE:
    def __init__(
        self,
        l2: float = 1.0,
        l2_theta: float = 1.0,
        betas: np.ndarray | None = None,
        name: str = "MoE",
        keep_objective: bool = False,
        encoding: str = "onehot",
    ):
        self.gate_inputs = GateInputs(encoding)
        self.l2, self.l2_theta, self.name, self.keep_objective, self.encoding = (
            l2,
            l2_theta,
            name,
            keep_objective,
            encoding,
        )
        self.betas = np.geomspace(0.01, 10, 31) if betas is None else np.asarray(betas, dtype=float)
        self.sources: tuple[str, ...] = SOURCES
        self.beta: dict[str, float] = {}
        self.theta: dict[str, np.ndarray] = {}
        self.theta_start: dict[str, np.ndarray] = {}
        self.columns: dict[str, list[str]] = {}

    # ------------------------------------------------------------------ pieces

    def _set_columns(self, pipeline: dict) -> None:
        decays = [float(d) for d in pipeline["features"]["match"]["decays"]]
        names = attributes(pipeline)
        self.columns = {
            s: [column_name(s, a) for a in names]
            if s == "market"
            else [column_name(s, a, d) for d in decays for a in names]
            for s in self.sources
        }

    def _features(self, data: ChoiceData, with_label: bool) -> pl.DataFrame:
        """The experts' match columns for ``data.candidates`` (float32), sorted by event and round."""
        p = apply_override(
            data.pipeline, {"features": {"match": {"sources": [s for s in self.sources if s != "market"]}}}
        )
        f = match_features(data.candidates.select("event_id", "round_id"), data.events, data.tables, p, data.histories)
        f = f.select("event_id", "round_id", *[c for s in self.sources for c in self.columns[s]])
        if with_label:
            f = f.join(data.candidates.select("event_id", "round_id", "is_chosen"), on=["event_id", "round_id"])
        return f.sort("event_id", "round_id")

    def _gate_inputs(self, data: ChoiceData, fit: bool = False) -> tuple[pl.Series, np.ndarray, np.ndarray]:
        return self.gate_inputs(data, self.sources, fit)

    def _log_weights(self, X: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """log w (events x sources), -inf where masked."""
        if len(self.sources) == 1:
            return np.where(mask, 0.0, -np.inf)
        z = np.hstack([X @ self.W.T + self.b, np.zeros((len(X), 1))])
        z = np.where(mask, z, -np.inf)
        return z - np.logaddexp.reduce(z, axis=1, keepdims=True)

    def _log_experts(self, f: pl.DataFrame, key: str = "event_id") -> np.ndarray:
        """log P_s(c) for every row of ``f`` (rows x sources), sorted by ``key`` (one list per value), at the fitted
        ``theta``."""
        starts = _segments(f[key])
        counts = np.diff(np.r_[starts, f.height])
        out = []
        for s in self.sources:
            u = f.select(self.columns[s]).to_numpy().astype(np.float64) @ self.theta[s]
            out.append(u - np.repeat(_segment_logsumexp_1d(u, starts), counts))
        return np.stack(out, axis=1)

    def _row_log_weights(self, data: ChoiceData, event_ids: pl.Series) -> tuple[pl.Series, np.ndarray, np.ndarray]:
        """Gate inputs and log w aligned to ``event_ids`` (any order)."""
        ids, X, mask = self._gate_inputs(data)
        idx = (
            pl.DataFrame({"event_id": event_ids})
            .join(
                pl.DataFrame({"event_id": ids, "_g": np.arange(len(ids))}),
                on="event_id",
                how="left",
                maintain_order="left",
            )["_g"]
            .to_numpy()
        )
        return ids, self._log_weights(X, mask)[idx], mask[idx]

    # ------------------------------------------------------------------ fit

    def fit(self, train: ChoiceData, val: ChoiceData | None, active_sources: tuple[str, ...] = SOURCES) -> None:
        self.sources = tuple(s for s in SOURCES if s in active_sources)
        self._set_columns(train.pipeline)
        # one list per chosen round: that round against the negatives, the event's other chosen rounds left out
        parts = [one_positive_each(self._features(b, with_label=True)) for b in train.sampled_batches()]
        parts = [p for p in parts if p.height]
        if not parts:
            raise ValueError("MoE: no training events")
        ids = pl.concat([p.unique("_seg", maintain_order=True)["event_id"] for p in parts])
        chosen_mask = np.concatenate([p["is_chosen"].to_numpy() for p in parts])
        F = {
            s: np.vstack([p.select(self.columns[s]).to_numpy().astype(np.float32) for p in parts]) for s in self.sources
        }
        starts = np.r_[0, np.cumsum([p.height for p in parts])[:-1]]
        starts = np.concatenate([_segments(p["_seg"]) + o for p, o in zip(parts, starts, strict=True)])
        del parts
        counts = np.diff(np.r_[starts, len(chosen_mask)])
        chosen = np.flatnonzero(chosen_mask)  # one per list, in list order
        gate_ids, X, mask = self._gate_inputs(train, fit=True)
        g = (
            pl.DataFrame({"event_id": ids})
            .join(
                pl.DataFrame({"event_id": gate_ids, "_g": np.arange(len(gate_ids))}),
                on="event_id",
                how="left",
                maintain_order="left",
            )["_g"]
            .to_numpy()
        )
        X, mask = X[g], mask[g]
        k, dim = len(self.sources), X.shape[1]

        # start: each expert the sum of its columns without decay, at the best temperature
        base = {
            s: [c for c in self.columns[s] if c in [column_name(s, a) for a in attributes(train.pipeline)]]
            for s in self.sources
        }
        S = np.stack(
            [F[s][:, [self.columns[s].index(c) for c in base[s]]].sum(1, dtype=np.float64) for s in self.sources],
            axis=1,
        )
        C = S[chosen]
        L = np.stack([_segment_logsumexp(beta * S, starts) for beta in self.betas], axis=2)
        best = fit_betas(C, L, mask, self.betas)
        self.beta = {s: float(self.betas[j]) for s, j in zip(self.sources, best, strict=True)}
        self.theta_start = {
            s: np.array([self.beta[s] if c in base[s] else 0.0 for c in self.columns[s]]) for s in self.sources
        }
        sizes = [len(self.columns[s]) for s in self.sources]
        offsets = np.r_[0, np.cumsum(sizes)]
        n_theta, n_gate = offsets[-1], (k - 1) * (dim + 1)
        theta0 = np.concatenate([self.theta_start[s] for s in self.sources])

        def unpack(x: np.ndarray) -> None:
            self.theta = {s: x[offsets[i] : offsets[i + 1]] for i, s in enumerate(self.sources)}
            gate = x[n_theta:]
            self.W, self.b = gate[: (k - 1) * dim].reshape(k - 1, dim), gate[(k - 1) * dim :]

        F_chosen = {s: F[s][chosen].astype(np.float64) for s in self.sources}

        def experts(theta: dict[str, np.ndarray]) -> tuple[np.ndarray, list[np.ndarray]]:
            """log P_s(chosen) (events x sources) and P_s of every row, per source."""
            logP, Ps = np.empty((len(chosen), k)), []
            for i, s in enumerate(self.sources):
                u = _matvec(F[s], theta[s])  # float64: float32 noise would stall the line search
                lse = _segment_logsumexp_1d(u, starts)
                logP[:, i] = u[chosen] - lse
                Ps.append(np.exp(u - np.repeat(lse, counts)))
            return logP, Ps

        fixed_experts = None  # the experts at theta0, computed once for the gate-only phase

        def objective(x: np.ndarray, fixed_theta: bool = False) -> tuple[float, np.ndarray]:
            unpack(x)
            logP, Ps = fixed_experts if fixed_theta else experts(self.theta)
            logw = self._log_weights(X, mask)
            joint = np.where(mask, logw + logP, -np.inf)
            total = np.logaddexp.reduce(joint, axis=1)
            r, w = np.exp(joint - total[:, None]), np.exp(logw)
            gz = (w - r)[:, : k - 1]
            grad_gate = np.r_[(gz.T @ X + 2 * self.l2 * self.W).ravel(), gz.sum(0)] if k > 1 else np.zeros(0)
            if fixed_theta:
                grad_theta = np.zeros(n_theta)
            else:
                grad_theta = np.concatenate(
                    [
                        -(F_chosen[s].T @ r[:, i] - _rmatvec(F[s], np.repeat(r[:, i], counts) * Ps[i]))
                        + 2 * self.l2_theta * (self.theta[s] - self.theta_start[s])
                        for i, s in enumerate(self.sources)
                    ]
                )
            loss = -total.sum() + self.l2 * (self.W**2).sum() + self.l2_theta * ((x[:n_theta] - theta0) ** 2).sum()
            self._last_loglik = float(total.sum())
            return float(loss), np.r_[grad_theta, grad_gate]

        # the gate at its optimum for the starting experts (at their temperatures), then everything together
        x = np.r_[theta0, np.zeros(n_gate)]
        if n_gate:
            unpack(x)
            fixed_experts = experts(self.theta)
            res = minimize(
                lambda z: (lambda v, gr: (v, gr[n_theta:]))(*objective(np.r_[theta0, z], fixed_theta=True)),
                np.zeros(n_gate),
                jac=True,
                method="L-BFGS-B",
            )
            x = np.r_[theta0, res.x]
        objective(x)
        self.loglik_start = self._last_loglik
        bounds = [(0.0, None)] * n_theta + [(None, None)] * n_gate
        res = minimize(objective, x, jac=True, method="L-BFGS-B", bounds=bounds)
        objective(res.x)
        self.loglik = self._last_loglik
        if self.keep_objective:
            self._objective, self._x = objective, res.x

    # ------------------------------------------------------------------ use

    def score(self, data: ChoiceData) -> pl.DataFrame:
        f = self._features(data, with_label=False)
        logP = self._log_experts(f)
        _, logw, _ = self._row_log_weights(data, f["event_id"])
        return f.select("event_id", "round_id").with_columns(
            pl.Series("score", np.logaddexp.reduce(logw + logP, axis=1))
        )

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
        """``event_id``, ``person_id``, ``w_person``, ``w_org``, ``w_network``, ``w_market``: the prior
        weights of the gate (0 for masked and inactive sources)."""
        ids, X, mask = self._gate_inputs(data)
        return self._frame(data, np.exp(self._log_weights(X, mask)), ids, "w")

    def responsibilities(self, data: ChoiceData) -> pl.DataFrame:
        """``event_id``, ``person_id``, ``round_id``, ``r_<source>``: the posterior share of each source in
        explaining each chosen round (the event's other chosen rounds left out). Reads the answer: for the analysis
        only."""
        parts = []
        for b in data.batches():
            f = one_positive_each(self._features(b, with_label=True))
            logP = self._log_experts(f, "_seg")
            chosen = f["is_chosen"].to_numpy()
            picks = f.filter(pl.col("is_chosen")).select("event_id", "round_id")
            _, logw, mask = self._row_log_weights(b, picks["event_id"])
            joint = np.where(mask, logw + logP[chosen], -np.inf)
            r = np.exp(joint - np.logaddexp.reduce(joint, axis=1, keepdims=True))
            cols = {f"r_{s}": r[:, self.sources.index(s)] if s in self.sources else np.zeros(len(r)) for s in SOURCES}
            parts.append(
                picks.with_columns(**{k: pl.Series(v) for k, v in cols.items()})
                .join(b.events.select("event_id", "person_id"), on="event_id", how="left", maintain_order="left")
                .select("event_id", "person_id", "round_id", *cols)
            )
        return pl.concat(parts).sort("event_id", "round_id")

    def attribute_weights(self) -> pl.DataFrame:
        """``source``, ``column``, ``theta``: the weight of each match column in its expert."""
        return pl.DataFrame(
            [(s, c, float(t)) for s in self.sources for c, t in zip(self.columns[s], self.theta[s], strict=True)],
            schema=["source", "column", "theta"],
            orient="row",
        )
