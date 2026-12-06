"""Selector F and the signature variants (preregistration, sections 3.4, 3.5, 4.2, 4.3).

F receives the context of a query image and the signature d_j of an adapter and predicts the gain
q_j - q_0 (points of q). Decision: the adapter with the highest predicted gain if that gain exceeds
tau, otherwise the base. tau is fixed on V. The SAME model class and hyperparameters serve every
signature variant; only the signature changes.

Context of an image (label-free, from the base): the mean of its normalised dense CLIP features,
reduced with a PCA fitted on the training images of the fold, plus statistics of the base's scores
(share of pixels per predicted class, mean top score, mean entropy).

Signature encoder (fixed before data): for every channel (E at alpha = 1, E at alpha = 0.5, J, E on
the random partition) and every (pair, region) cell, the mean and the standard deviation over the
probes. The global variants first average the three regions weighted by their pixel counts (exactly
the readout on their union, because the regions are disjoint).

Signature variants:
  E_glob, EJ_glob, E_reg, EJ_reg           the four cells of the central experiment (section 4.2)
  E2a_reg       E(0.5) + E(1): same size as EJ_reg, two intensities instead of J
  EJ_swapJ_reg  every adapter gets the J of the adapter of another family (same seed)
  EJ_swapSig_reg  the whole E + J signature of the adapter of another family
  E_rand        E on random pixel groups of the same sizes as the regions
  Dnorm         norm and spectrum of D only (per-layer statistics of the correction)
"""
from __future__ import annotations

import warnings
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

MAIN_VARIANTS = ["E_glob", "EJ_glob", "E_reg", "EJ_reg"]
CONTROL_VARIANTS = ["E2a_reg", "EJ_swapJ_reg", "EJ_swapSig_reg", "E_rand", "Dnorm"]
ALL_VARIANTS = MAIN_VARIANTS + CONTROL_VARIANTS
J_VARIANTS = {"EJ_glob", "EJ_reg", "EJ_swapJ_reg", "EJ_swapSig_reg"}


def variants_for(j_available: bool) -> List[str]:
    return [v for v in ALL_VARIANTS if j_available or v not in J_VARIANTS]


def _reduce(X: np.ndarray) -> np.ndarray:
    """Mean and std over probes (axis 0) of every remaining cell; NaN when a cell is empty everywhere."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.concatenate([np.nanmean(X, 0).ravel(), np.nanstd(X, 0).ravel()])


class Signatures:
    """Readout signatures of the library (from signatures/readouts.npz) and the swap map."""

    def __init__(self, z: Dict[str, np.ndarray], candidates: Sequence[str], families: Dict[str, str],
                 seeds: Dict[str, int], swap_family: Dict[str, str], dstats: Dict[str, np.ndarray]):
        self.cands = list(candidates)
        self.ci = {c: i for i, c in enumerate(self.cands)}
        self.alphas = [float(a) for a in z["alphas"]]
        self.E = z["E"]                      # [n_cand, n_alpha, P, pairs, regions]
        self.Erand = z["E_rand"]             # [n_cand, P, pairs, regions] (alpha = 1)
        self.J = z["J_blocks"].sum(-1) if "J_blocks" in z and z["J_blocks"].size else None   # [n_cand, P, pairs, regions]
        if self.J is not None and np.isnan(self.J).all():
            self.J = None
        self.npx = z["n_px"].astype(np.float64)   # [P, pairs, regions]
        self.families, self.seeds, self.swap_family, self.dstats = families, seeds, swap_family, dstats

    @property
    def j_available(self) -> bool:
        return self.J is not None

    def _e(self, c: str, alpha: float) -> np.ndarray:
        return self.E[self.ci[c], self.alphas.index(float(alpha))]

    def _glob(self, X: np.ndarray) -> np.ndarray:
        w = np.where(np.isfinite(X) & (self.npx > 0), self.npx, 0.0)
        num = np.nansum(np.where(w > 0, X, 0.0) * w, -1)
        den = w.sum(-1)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)

    def swap(self, c: str) -> str:
        fam = self.swap_family[self.families[c]]
        for other in self.cands:
            if self.families[other] == fam and self.seeds[other] == self.seeds[c]:
                return other
        raise KeyError(f"no adapter of family {fam} with seed {self.seeds[c]} for the swap of {c}")

    def features(self, variant: str, c: str) -> np.ndarray:
        E1 = self._e(c, 1.0)
        if variant == "E_glob":
            return _reduce(self._glob(E1))
        if variant == "E_reg":
            return _reduce(E1)
        if variant == "E2a_reg":
            return np.concatenate([_reduce(self._e(c, 0.5)), _reduce(E1)])
        if variant == "E_rand":
            return _reduce(self.Erand[self.ci[c]])
        if variant == "Dnorm":
            return np.asarray(self.dstats[c], np.float64)
        if self.J is None:
            raise ValueError(f"variant {variant} needs J, which was not computed (pilot decision)")
        if variant == "EJ_glob":
            return np.concatenate([_reduce(self._glob(E1)), _reduce(self._glob(self.J[self.ci[c]]))])
        if variant == "EJ_reg":
            return np.concatenate([_reduce(E1), _reduce(self.J[self.ci[c]])])
        if variant == "EJ_swapJ_reg":
            return np.concatenate([_reduce(E1), _reduce(self.J[self.ci[self.swap(c)]])])
        if variant == "EJ_swapSig_reg":
            s = self.swap(c)
            return np.concatenate([_reduce(self._e(s, 1.0)), _reduce(self.J[self.ci[s]])])
        raise KeyError(variant)


# ------------------------------------------------------------------------------------------- context
class ContextEncoder:
    """Standardise + PCA of the pooled CLIP features (fitted on the fold's training images) + score statistics."""

    def __init__(self, n_components: int = 16):
        self.k = int(n_components)

    def fit(self, feats: np.ndarray):
        from sklearn.decomposition import PCA
        self.mu = feats.mean(0)
        self.sd = feats.std(0) + 1e-6
        k = max(1, min(self.k, feats.shape[0] - 1, feats.shape[1]))
        self.pca = PCA(n_components=k, svd_solver="full", random_state=0).fit((feats - self.mu) / self.sd)
        return self

    def transform(self, feats: np.ndarray, stats: np.ndarray) -> np.ndarray:
        return np.concatenate([self.pca.transform((feats - self.mu) / self.sd), stats], 1)


# ------------------------------------------------------------------------------------------- data views
class QueryView:
    """Utilities + context of one (split, variant) block: Q [n_img, n_cand] (q in [0,1]), families, groups."""

    def __init__(self, image_ids, groups, cands, Q, families, feats, stats, CM=None):
        self.ids, self.groups, self.cands = list(image_ids), list(groups), list(cands)
        self.Q, self.fam = np.asarray(Q, float), np.asarray(families)
        self.feats, self.stats, self.CM = np.asarray(feats, float), np.asarray(stats, float), CM
        self.col = {c: j for j, c in enumerate(self.cands)}
        assert self.cands[0] == "0"

    def subset(self, mask: np.ndarray) -> "QueryView":
        m = np.asarray(mask, bool)
        return QueryView([i for i, k in zip(self.ids, m) if k], [g for g, k in zip(self.groups, m) if k], self.cands,
                         self.Q[m], self.fam[m], self.feats[m], self.stats[m], None if self.CM is None else self.CM[m])

    @staticmethod
    def concat(views: Sequence["QueryView"]) -> "QueryView":
        v0 = views[0]
        assert all(v.cands == v0.cands for v in views)
        return QueryView(sum([v.ids for v in views], []), sum([v.groups for v in views], []), v0.cands,
                         np.concatenate([v.Q for v in views]), np.concatenate([v.fam for v in views]),
                         np.concatenate([v.feats for v in views]), np.concatenate([v.stats for v in views]),
                         None if any(v.CM is None for v in views) else np.concatenate([v.CM for v in views]))


def design(view: QueryView, ctx: ContextEncoder, sigs: Signatures, variant: str, adapters: Sequence[str]):
    """X [n_img * n_adapters, d] and y (gain in points) in image-major order."""
    C = ctx.transform(view.feats, view.stats)
    S = np.stack([sigs.features(variant, a) for a in adapters])
    n, m = len(view.ids), len(adapters)
    X = np.concatenate([np.repeat(C, m, 0), np.tile(S, (n, 1))], 1)
    y = np.stack([(view.Q[:, view.col[a]] - view.Q[:, 0]) * 100.0 for a in adapters], 1).ravel()
    return X, y


class Selector:
    """Gradient-boosted regression trees (sklearn HistGradientBoostingRegressor): handles the NaN of empty regions."""

    def __init__(self, params: Dict):
        from sklearn.ensemble import HistGradientBoostingRegressor
        self.params = dict(params)
        self.model = HistGradientBoostingRegressor(**self.params)

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def predict(self, X) -> np.ndarray:
        return self.model.predict(X)


def predicted_gains(sel: Selector, view: QueryView, ctx: ContextEncoder, sigs: Signatures, variant: str,
                    adapters: Sequence[str]) -> np.ndarray:
    X, _ = design(view, ctx, sigs, variant, adapters)
    return sel.predict(X).reshape(len(view.ids), len(adapters))


def policy(G: np.ndarray, tau: float) -> np.ndarray:
    """Chosen column among [base] + adapters: 0 = base; j + 1 = adapter j (highest predicted gain if > tau)."""
    best = G.argmax(1)
    return np.where(G[np.arange(len(G)), best] > tau, best + 1, 0)


def q_of_choice(view: QueryView, adapters: Sequence[str], choice: np.ndarray) -> np.ndarray:
    cols = np.array([0] + [view.col[a] for a in adapters])
    return view.Q[np.arange(len(choice)), cols[choice]]


def oracle_q(view: QueryView, adapters: Sequence[str]) -> np.ndarray:
    cols = [0] + [view.col[a] for a in adapters]
    return view.Q[:, cols].max(1)


def tune_tau(G: np.ndarray, view: QueryView, adapters: Sequence[str], grid: Sequence[float]) -> Tuple[float, Dict]:
    """tau on the grid with the lowest mean regret on `view` (ties -> the larger tau, the more prudent)."""
    orc = oracle_q(view, adapters)
    table = {}
    for t in grid:
        table[float(t)] = float(((orc - q_of_choice(view, adapters, policy(G, t))) * 100).mean())
    best = min(table.values())
    tau = max(t for t, r in table.items() if r <= best + 1e-12)
    return tau, table


# ------------------------------------------------------------------------------------------- CLIP centroid baseline
def centroid_policy(feats: np.ndarray, centroids: Dict[str, np.ndarray], adapters: Sequence[str], thr: float) -> np.ndarray:
    """SemLA-like: nearest adapter by cosine similarity to the mean CLIP feature of its training images;
    applied only if the similarity reaches thr (otherwise the base)."""
    f = feats / np.linalg.norm(feats, axis=1, keepdims=True).clip(1e-12)
    C = np.stack([centroids[a] / max(np.linalg.norm(centroids[a]), 1e-12) for a in adapters])
    sim = f @ C.T
    best = sim.argmax(1)
    return np.where(sim[np.arange(len(sim)), best] >= thr, best + 1, 0), sim


def tune_centroid(feats, centroids, view: QueryView, adapters, n_grid: int = 41) -> Tuple[float, Dict]:
    _, sim = centroid_policy(feats, centroids, adapters, 2.0)
    smax = sim.max(1)
    grid = sorted(set(np.quantile(smax, np.linspace(0, 1, n_grid)).tolist() + [float(smax.max()) + 1e-6]))
    orc = oracle_q(view, adapters)
    table = {}
    for t in grid:
        ch, _ = centroid_policy(feats, centroids, adapters, t)
        table[float(t)] = float(((orc - q_of_choice(view, adapters, ch)) * 100).mean())
    best = min(table.values())
    thr = max(t for t, r in table.items() if r <= best + 1e-12)
    return thr, table
