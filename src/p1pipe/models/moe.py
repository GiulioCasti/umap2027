"""MoE v1: a mixture of fixed naive-Bayes experts with a learned gate (the model P1 reads).

For an event with features x and a candidate c:

    P(c) = sum_s w_s(x) * P_s(c),   P_s(c) = softmax over the event's candidates of beta_s * score_s(c)

- **Experts** (fixed): ``score_s`` is the naive-Bayes score of source s
  (:func:`p1pipe.models.baselines.source_scores`). Every expert is normalised over the
  **same** candidates (the common sampler), so the mixture is a choice model on that set.
- **Temperatures**: ``beta_s`` is the value of the grid ``betas`` that maximises the
  likelihood of the choices of the training set with expert s alone, on the events where s
  has a history (:func:`fit_betas`). Without it an expert
  with sharper profiles would look more certain and take weight for its scale alone.
- **Gate**: ``w(x) = softmax(W x + b)`` over the active sources, the last one as reference
  (logit 0). A source whose history is empty is **masked** (weight 0): its naive Bayes is
  the market, and two identical experts would have unidentified weights. An event with no
  active source left (an ablation without person and market) keeps them all. ``x``: log1p of the
  three history sizes, ``years_since_last``, log1p(``org_size``) with a missing indicator
  (missing -> 0), one-hot ``investor_type`` and ``role_group`` (training categories; unseen
  -> all zero); numeric columns standardised on the training set.
- **Fit**: maximise ``sum_e log sum_s w_s(x_e) P_s(chosen_e) - l2 * ||W||^2`` with L-BFGS
  (gradient with respect to the logits: ``r - w``, ``r`` the posterior responsibilities):
  the optimum of EM, without its iterations.

:meth:`source_weights` gives the prior weights ``w_s(x)``; :meth:`responsibilities` the
posterior ``r_es`` (uses the chosen round: for the analysis only, never in :meth:`score`).
"""

from __future__ import annotations

import numpy as np
import polars as pl
from scipy.optimize import minimize

from p1pipe.features.event import event_features
from p1pipe.histories import SOURCES
from p1pipe.models.base import ChoiceData
from p1pipe.models.baselines import source_scores

CATEGORICAL = ["investor_type", "role_group"]


def _segments(event_ids: pl.Series) -> np.ndarray:
    """Start index of each event's rows (rows sorted by event)."""
    return np.flatnonzero(np.r_[True, (event_ids[1:] != event_ids[:-1]).to_numpy()]) if len(event_ids) else np.array([], dtype=int)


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
    :param available: Where the source has a history (events x sources): a masked source's naive
        Bayes is the market's, and would pull its temperature towards the market's.
    """
    ll = ((betas[None, None, :] * C[:, :, None] - L) * available[:, :, None]).sum(0)   # sources x betas
    return [int(j) for j in ll.argmax(1)]


class MixtureV1:
    def __init__(self, l2: float = 1.0, betas: np.ndarray | None = None, name: str = "MoE v1"):
        self.l2, self.name = l2, name
        self.betas = np.geomspace(0.01, 10, 31) if betas is None else np.asarray(betas, dtype=float)
        self.sources: tuple[str, ...] = SOURCES
        self.beta: dict[str, float] = {}

    # ------------------------------------------------------------------ pieces

    def _scores(self, data: ChoiceData, with_label: bool) -> pl.DataFrame:
        """Expert scores of ``data.candidates``, sorted by event and round."""
        s = source_scores(data, self.sources)
        if with_label:
            s = s.join(data.candidates.select("event_id", "round_id", "is_chosen"), on=["event_id", "round_id"])
        return s.sort("event_id", "round_id")

    def _gate_inputs(self, data: ChoiceData, fit: bool = False) -> tuple[pl.Series, np.ndarray, np.ndarray]:
        """``event_id``, design matrix X and availability mask (events x sources), sorted by event."""
        f = event_features(data).sort("event_id")
        num = f.select(
            *[pl.col(f"n_{s}").fill_null(0).log1p().alias(f"n_{s}") for s in ("person", "org", "network")],
            pl.col("years_since_last").fill_null(0.0),
            pl.col("years_since_last").is_null().cast(pl.Float64).alias("years_missing"),
            pl.col("org_size").fill_null(0).log1p().alias("org_size"),
            pl.col("org_size").is_null().cast(pl.Float64).alias("org_size_missing"),
        ).to_numpy().astype(float)
        cats = {c: f[c].fill_null("null") for c in CATEGORICAL}
        if fit:
            self.mean, self.std = num.mean(0), num.std(0)
            self.std[self.std == 0] = 1.0
            self.categories = {c: sorted(v.unique().to_list()) for c, v in cats.items()}
        onehot = [np.stack([(cats[c] == v).to_numpy() for v in vs], axis=1).astype(float) if vs else np.zeros((f.height, 0))
                  for c, vs in self.categories.items()]
        X = np.hstack([(num - self.mean) / self.std, *onehot])
        available = {"person": f["n_person"].fill_null(0) > 0, "org": f["n_org"].fill_null(0) > 0,
                     "network": f["n_network"].fill_null(0) > 0, "market": pl.Series([True] * f.height)}
        mask = np.stack([available[s].to_numpy() for s in self.sources], axis=1)
        mask[~mask.any(1)] = True   # no active source has a history (an ablation): all unmasked, all are the market
        return f["event_id"], X, mask

    def _log_weights(self, X: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """log w (events x sources), -inf where masked."""
        if len(self.sources) == 1:
            return np.where(mask, 0.0, -np.inf)
        z = np.hstack([X @ self.W.T + self.b, np.zeros((len(X), 1))])
        z = np.where(mask, z, -np.inf)
        return z - np.logaddexp.reduce(z, axis=1, keepdims=True)

    def _log_experts(self, scores: pl.DataFrame) -> tuple[pl.Series, np.ndarray]:
        """log P_s(c) for every row of ``scores`` (rows x sources) at the fitted temperatures."""
        S = scores.select([f"score_{s}" for s in self.sources]).to_numpy() * np.array([self.beta[s] for s in self.sources])
        starts = _segments(scores["event_id"])
        lse = _segment_logsumexp(S, starts)
        return scores["event_id"], S - np.repeat(lse, np.diff(np.r_[starts, len(S)]), axis=0)

    # ------------------------------------------------------------------ interface

    def fit(self, train: ChoiceData, val: ChoiceData | None, active_sources: tuple[str, ...] = SOURCES) -> None:
        self.sources = tuple(s for s in SOURCES if s in active_sources)
        self.beta = {s: 1.0 for s in self.sources}
        chosen, lse, ids = [], [], []
        for b in train.sampled_batches():
            sc = self._scores(b, with_label=True)
            S = sc.select([f"score_{s}" for s in self.sources]).to_numpy()
            starts = _segments(sc["event_id"])
            chosen.append(sc.filter(pl.col("is_chosen")).select([f"score_{s}" for s in self.sources]).to_numpy())
            lse.append(np.stack([_segment_logsumexp(beta * S, starts) for beta in self.betas], axis=2))
            ids.append(sc["event_id"].unique(maintain_order=True))
        if not ids:
            raise ValueError("MixtureV1: no training events")
        C, L, ids = np.vstack(chosen), np.vstack(lse), pl.concat(ids)       # C: events x k; L: events x k x betas
        gate_ids, X, mask = self._gate_inputs(train, fit=True)
        order = pl.DataFrame({"event_id": ids, "_i": np.arange(len(ids))}).join(
            pl.DataFrame({"event_id": gate_ids, "_g": np.arange(len(gate_ids))}), on="event_id")
        C, L = C[order["_i"].to_numpy()], L[order["_i"].to_numpy()]
        X, mask = X[order["_g"].to_numpy()], mask[order["_g"].to_numpy()]
        best = fit_betas(C, L, mask, self.betas)
        self.beta = {s: float(self.betas[j]) for s, j in zip(self.sources, best)}
        logP = np.stack([self.betas[j] * C[:, i] - L[:, i, j] for i, j in enumerate(best)], axis=1)
        k, dim = len(self.sources), X.shape[1]
        self.W, self.b = np.zeros((k - 1, dim)), np.zeros(k - 1)
        if k == 1:
            return

        def objective(theta: np.ndarray) -> tuple[float, np.ndarray]:
            self.W, self.b = theta[: (k - 1) * dim].reshape(k - 1, dim), theta[(k - 1) * dim:]
            logw = self._log_weights(X, mask)
            joint = np.where(mask, logw + logP, -np.inf)
            total = np.logaddexp.reduce(joint, axis=1)
            r, w = np.exp(joint - total[:, None]), np.exp(logw)
            gz = (w - r)[:, : k - 1]                                       # d(-loglik)/d logits, reference dropped
            grad = np.r_[(gz.T @ X + 2 * self.l2 * self.W).ravel(), gz.sum(0)]
            return float(-total.sum() + self.l2 * (self.W ** 2).sum()), grad

        res = minimize(objective, np.zeros((k - 1) * (dim + 1)), jac=True, method="L-BFGS-B")
        objective(res.x)                                                   # leave W, b at the optimum

    def score(self, data: ChoiceData) -> pl.DataFrame:
        sc = self._scores(data, with_label=False)
        ids, logP = self._log_experts(sc)
        gate_ids, X, mask = self._gate_inputs(data)
        logw = pl.DataFrame(self._log_weights(X, mask), schema=list(self.sources)).with_columns(event_id=gate_ids)
        row_logw = sc.select("event_id").join(logw, on="event_id", how="left", maintain_order="left").select(self.sources).to_numpy()
        return sc.select("event_id", "round_id").with_columns(pl.Series("score", np.logaddexp.reduce(row_logw + logP, axis=1)))

    def _frame(self, data: ChoiceData, values: np.ndarray, ids: pl.Series, prefix: str) -> pl.DataFrame:
        cols = {f"{prefix}_{s}": values[:, self.sources.index(s)] if s in self.sources else np.zeros(len(ids)) for s in SOURCES}
        return data.events.select("event_id", "person_id").join(pl.DataFrame({"event_id": ids, **cols}), on="event_id").sort("event_id")

    def source_weights(self, data: ChoiceData) -> pl.DataFrame:
        """``event_id``, ``person_id``, ``w_person``, ``w_org``, ``w_network``, ``w_market``: the prior
        weights of the gate (0 for masked and inactive sources)."""
        ids, X, mask = self._gate_inputs(data)
        return self._frame(data, np.exp(self._log_weights(X, mask)), ids, "w")

    def responsibilities(self, data: ChoiceData) -> pl.DataFrame:
        """``event_id``, ``person_id``, ``r_<source>``: the posterior share of each source in explaining
        the chosen round. Reads the answer: for the analysis only."""
        parts = []
        for b in data.batches():
            sc = self._scores(b, with_label=True)
            _, logP = self._log_experts(sc)
            chosen = sc["is_chosen"].to_numpy()
            ids, X, mask = self._gate_inputs(b)
            lp = pl.DataFrame(logP[chosen], schema=list(self.sources)).with_columns(event_id=sc["event_id"].filter(sc["is_chosen"]))
            lp = pl.DataFrame({"event_id": ids}).join(lp, on="event_id", how="left", maintain_order="left").select(self.sources).to_numpy()
            joint = np.where(mask, self._log_weights(X, mask) + lp, -np.inf)
            parts.append(self._frame(b, np.exp(joint - np.logaddexp.reduce(joint, axis=1, keepdims=True)), ids, "r"))
        return pl.concat(parts).sort("event_id")
