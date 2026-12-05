"""TCA + one-vs-rest SVM-AD, based on van de Sand et al. (2021).

The equations/steps were checked against the coauthor-uploaded preprint,
sections 2.3, 2.4 and 4.1. See README.md for dataset/protocol adaptations.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
from scipy.linalg import eigh
from sklearn.metrics import f1_score
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits


def configure(parser):
    parser.add_argument("--tca-source-cap", type=int, default=500)
    parser.add_argument("--tca-target-cap", type=int, default=1000)
    parser.add_argument("--tca-max-iterations", type=int, default=100)
    parser.add_argument("--tca-threshold", type=float, default=0.6)


def _write(path, content):
    Path(path).write_text(json.dumps(content, ensure_ascii=False, indent=2), encoding="utf-8")


def stratified_indices(y, cap, rng):
    """Proportional source sampling retaining every source class."""
    y = np.asarray(y)
    classes, counts = np.unique(y, return_counts=True)
    if cap < len(classes):
        raise ValueError("source cap must cover every source class")
    if len(y) <= cap:
        return np.arange(len(y))
    selected = [rng.choice(np.flatnonzero(y == c), 1)[0] for c in classes]
    remaining = np.setdiff1d(np.arange(len(y)), selected)
    selected.extend(rng.choice(remaining, cap - len(selected), replace=False).tolist())
    return np.sort(np.asarray(selected, dtype=np.int64))


class KernelTCA:
    """Exact RBF kernel TCA on the supplied fit subset; inductive transform.

    Eq. (5): minimize tr(W'W)+mu*tr(W'KLKW), W'KHKW=I.
    Solve Bv=lambda Av, A=I+mu KLK, B=KHK. Largest eigenvalues
    minimize the constrained objective. Columns are rescaled so W'BW=I.
    """

    def __init__(self, components=20, mu=1.0, gamma=None):
        self.components, self.mu, self.gamma = components, mu, gamma

    def fit(self, xs, xt):
        xs, xt = np.asarray(xs, dtype=np.float64), np.asarray(xt, dtype=np.float64)
        if xs.ndim != 2 or xt.ndim != 2 or xs.shape[1] != xt.shape[1]:
            raise ValueError("TCA expects two nonempty matrices with shared features")
        if min(len(xs), len(xt)) < 2 or not np.isfinite(xs).all() or not np.isfinite(xt).all():
            raise ValueError("TCA needs at least two finite samples per domain")
        self.reference_ = np.concatenate([xs, xt])
        # Kernel bandwidth was not specified in the available experiment text.
        # A deterministic median-distance heuristic is an explicit local choice.
        if self.gamma is None:
            probe = self.reference_[np.linspace(0, len(self.reference_) - 1,
                                               min(512, len(self.reference_)), dtype=int)]
            distances = np.maximum(((probe[:, None] - probe[None]) ** 2).sum(2), 0)
            positive = distances[distances > 1e-12]
            self.gamma_ = 1.0 / float(np.median(positive)) if len(positive) else 1.0
        else:
            self.gamma_ = float(self.gamma)
        kernel = rbf_kernel(self.reference_, gamma=self.gamma_)
        n = len(kernel)
        contrast = np.r_[np.full(len(xs), 1.0 / len(xs)), np.full(len(xt), -1.0 / len(xt))]
        km = kernel @ contrast
        a = np.eye(n) + self.mu * np.outer(km, km)
        # KH, without allocating the dense H centering matrix.
        kh = kernel - kernel.mean(axis=1, keepdims=True)
        b = kh @ kh.T
        dim = min(int(self.components), n - 1)
        if dim < 1:
            raise ValueError("TCA components must be positive")
        values, vectors = eigh(b, a, subset_by_index=[n - dim, n - 1], check_finite=False)
        order = np.argsort(values)[::-1]
        values, vectors = values[order], vectors[:, order]
        keep = values > max(values[0] * 1e-12, 1e-14)
        if not keep.any():
            raise ValueError("TCA covariance has no positive eigenvalues")
        self.eigenvalues_ = values[keep]
        self.projection_ = vectors[:, keep] / np.sqrt(self.eigenvalues_)[None, :]
        return self

    def transform(self, x):
        x = np.asarray(x, dtype=np.float64)
        return rbf_kernel(x, self.reference_, gamma=self.gamma_) @ self.projection_


class BinarySVMAD:
    """Paper's binary SVM-AD with source retention and persistent-label weights."""

    def __init__(self, c=1., gamma="scale", rho=2, kappa=5, c_ratio=0.1, max_iterations=100):
        if c <= 0 or rho < 1 or kappa < 2 or not 0 < c_ratio <= 1:
            raise ValueError("Invalid SVM-AD C/rho/kappa/C* settings")
        self.c, self.gamma = float(c), gamma
        self.rho, self.kappa = int(rho), int(kappa)
        self.c_ratio, self.max_iterations = float(c_ratio), int(max_iterations)

    def _fit(self, xs, ys, xt, pseudo, active, age):
        source_ids = np.flatnonzero(active)
        target_ids = np.flatnonzero(age > 0)
        x, y = xs[source_ids], ys[source_ids]
        weights = np.ones(len(source_ids))
        if len(target_ids):
            # C_T(m)/C_S, Eq. (9). Stable pseudo-labels gain weight quadratically.
            m = np.minimum(age[target_ids], self.kappa)
            target_weights = self.c_ratio + (1 - self.c_ratio) * ((m - 1) / (self.kappa - 1)) ** 2
            x = np.concatenate([x, xt[target_ids]])
            y = np.r_[y, pseudo[target_ids]]
            weights = np.r_[weights, target_weights]
        self.svm_ = SVC(C=self.c, kernel="rbf", gamma=self.gamma)
        self.svm_.fit(x, y, sample_weight=weights)

    def fit(self, xs, ys, xt):
        xs, xt = np.asarray(xs), np.asarray(xt)
        ys = np.asarray(ys, dtype=np.int64)
        self.history_ = []
        values = np.unique(ys)
        if len(values) == 1:
            # Reverse adaptation can have a missing pseudo class; do not invent it.
            self.constant_ = int(values[0])
            self.stop_reason_ = "single_class_reverse_pseudo_labels"
            return self
        active = np.ones(len(xs), dtype=bool)
        age = np.zeros(len(xt), dtype=np.int64)
        pseudo = np.zeros(len(xt), dtype=np.int64)
        self._fit(xs, ys, xt, pseudo, active, age)
        self.stop_reason_ = "iteration_cap"
        for iteration in range(self.max_iterations):
            margin = self.svm_.decision_function(xt)
            available = age == 0
            pos = np.flatnonzero(available & (margin >= 0) & (margin <= 1))
            neg = np.flatnonzero(available & (margin < 0) & (margin >= -1))
            # This stop criterion is a main distinction from ordinary DASVM.
            if min(len(pos), len(neg)) == 0:
                self.stop_reason_ = "one_margin_side_empty"
                break
            source_margin = self.svm_.decision_function(xs)
            src_pos = np.flatnonzero(active & (ys == 1))
            src_neg = np.flatnonzero(active & (ys == -1))
            count = min(self.rho, len(pos), len(neg), len(src_pos) - 1, len(src_neg) - 1)
            if count <= 0:
                self.stop_reason_ = "source_class_retention_guard"
                break
            # Nearest +/-1 bounds within the margin, not nearest to h(x)=0.
            chosen = np.r_[pos[np.argsort(-margin[pos])[:count]],
                           neg[np.argsort(margin[neg])[:count]]]
            dropped = np.r_[src_pos[np.argsort(-np.abs(source_margin[src_pos]))[:count]],
                            src_neg[np.argsort(-np.abs(source_margin[src_neg]))[:count]]]
            active[dropped] = False
            age[age > 0] += 1
            age[chosen] = 1
            pseudo[chosen] = np.where(margin[chosen] >= 0, 1, -1)
            self._fit(xs, ys, xt, pseudo, active, age)
            target_ids = np.flatnonzero(age > 0)
            changed = target_ids[self.svm_.predict(xt[target_ids]) != pseudo[target_ids]]
            age[changed] = 0
            pseudo[changed] = 0
            self.history_.append({"iteration": iteration + 1, "source_remaining": int(active.sum()),
                                  "target_stable": int((age > 0).sum()), "target_removed": len(changed)})
        self.source_remaining_, self.pseudo_age_ = active, age
        # Remove unstable pseudo observations from the final fit as well.
        self._fit(xs, ys, xt, pseudo, active, age)
        return self

    def decision_function(self, x):
        if hasattr(self, "constant_"):
            return np.full(len(x), float(self.constant_))
        return self.svm_.decision_function(x)


class OvrSVMAD:
    def __init__(self, classes, **kwargs):
        self.classes_ = np.asarray(classes, dtype=np.int64)
        self.kwargs = kwargs

    def fit(self, xs, ys, xt):
        self.models_ = [BinarySVMAD(**self.kwargs).fit(xs, np.where(ys == c, 1, -1), xt)
                        for c in self.classes_]
        return self

    def decision_function(self, x):
        return np.column_stack([model.decision_function(x) for model in self.models_])

    def predict(self, x):
        return self.classes_[self.decision_function(x).argmax(axis=1)]


def _source_search(x, y, seed, smoke):
    folds = min(3, int(np.unique(y, return_counts=True)[1].min()))
    if folds < 2:
        return 1.0, "scale", []
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    gamma_base = 1 / max(x.shape[1] * float(x.var()), 1e-12)
    records = []
    for c in ([1.0] if smoke else [0.1, 1.0, 10.0]):
        for factor in ([1.0] if smoke else [0.25, 1.0, 4.0]):
            gamma = gamma_base * factor
            score = cross_val_score(OneVsRestClassifier(SVC(C=c, gamma=gamma)),
                                    x, y, cv=splitter, scoring="f1_macro", n_jobs=1).mean()
            records.append({"C": c, "gamma": gamma, "source_cv_macro_f1": float(score)})
    best = max(records, key=lambda row: row["source_cv_macro_f1"])
    return best["C"], best["gamma"], records


def predict_saved(path, standardized_snapshots):
    """Predict from a saved model; input is source-scaler-transformed CORE18.

    Checkpoints use arrays and sklearn objects, so loading does not depend on
    the shared CLI's dynamically generated Python module name.
    """
    state = joblib.load(path)
    x = np.asarray(standardized_snapshots, dtype=np.float64)
    if x.ndim == 3:
        x = x[:, -1]
    z = rbf_kernel(x, state["reference"], gamma=state["kernel_gamma"]) @ state["projection"]
    scores = np.column_stack([np.full(len(z), entry["constant"]) if "constant" in entry else
                              entry["svm"].decision_function(z) for entry in state["binary_models"]])
    return state["classes"][scores.argmax(axis=1)]


def fit_predict(data: dict, cfg, outdir: Path):
    """Train with labeled source and UNLABELED target adaptation data only."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg.seed)
    smoke = bool(getattr(cfg, "smoke", False))
    source_cap = 60 if smoke else int(getattr(cfg, "tca_source_cap", 500))
    target_cap = 90 if smoke else int(getattr(cfg, "tca_target_cap", 1000))
    if target_cap < 2:
        raise ValueError("target cap must be at least two")
    source_ids = stratified_indices(data["y_source"], source_cap, rng)
    target_ids = np.sort(rng.choice(len(data["x_target"]), min(target_cap, len(data["x_target"])), replace=False))
    # Static diagnosis uses the current snapshot; no flattening of 30 time steps.
    xs = np.asarray(data["x_source"])[source_ids, -1].astype(np.float64)
    ys = np.asarray(data["y_source"])[source_ids]
    xt = np.asarray(data["x_target"])[target_ids, -1].astype(np.float64)
    test = np.asarray(data["x_test"])[:, -1].astype(np.float64)
    classes = np.unique(ys)
    dimensions = [10] if smoke else [10, 15, 20, 25, 30]
    adaptation = [(2, 5, 0.1)] if smoke else [(rho, kappa, ratio) for rho in [1, 5]
                                            for kappa in [3, 5] for ratio in [0.01, 0.1]]
    limit = min(2, int(getattr(cfg, "max_steps", 2) or 2)) if smoke else int(getattr(cfg, "tca_max_iterations", 100))
    threshold = float(getattr(cfg, "tca_threshold", 0.6))
    np.savez_compressed(outdir / "adaptation_indices.npz", source_indices=source_ids, target_indices=target_ids)
    candidates, best, best_score = [], None, -np.inf
    # Avoid BLAS oversubscription for the small dense eigenproblems.
    with threadpool_limits(limits=4):
        for dimension in dimensions:
            tca = KernelTCA(dimension).fit(xs, xt)
            zs, zt = tca.transform(xs), tca.transform(xt)
            c, gamma, source_search = _source_search(zs, ys, cfg.seed, smoke)
            for rho, kappa, ratio in adaptation:
                options = dict(c=c, gamma=gamma, rho=rho, kappa=kappa,
                               c_ratio=ratio, max_iterations=limit)
                forward = OvrSVMAD(classes, **options).fit(zs, ys, zt)
                pseudo = forward.predict(zt)
                reverse = OvrSVMAD(classes, **options).fit(zt, pseudo, zs)
                recovered = reverse.predict(zs)
                reverse_score = float(f1_score(ys, recovered, labels=classes, average="macro", zero_division=0))
                record = {"components": dimension, "effective_components": len(tca.eigenvalues_),
                          "kernel_gamma": tca.gamma_, **options, "circular_macro_f1": reverse_score,
                          "passes_threshold": reverse_score >= threshold,
                          "forward_iterations": [len(m.history_) for m in forward.models_],
                          "forward_stops": [m.stop_reason_ for m in forward.models_],
                          "source_grid": source_search}
                candidates.append(record)
                print(f"TCA-SVM-AD k={dimension}, rho={rho}, kappa={kappa}, "
                      f"C*/C={ratio}: circular F1={reverse_score:.4f}", flush=True)
                # Deployable selection uses source circular score, never target truth.
                if reverse_score > best_score:
                    best_score = reverse_score
                    best = (tca, forward, record)
                _write(outdir / "circular_validation.json", candidates)
    tca, model, selected = best
    scores = model.decision_function(tca.transform(test))
    predictions = classes[scores.argmax(axis=1)]
    binaries = [{"constant": m.constant_} if hasattr(m, "constant_") else {"svm": m.svm_}
                for m in model.models_]
    joblib.dump({"reference": tca.reference_, "projection": tca.projection_, "kernel_gamma": tca.gamma_,
                 "classes": model.classes_, "binary_models": binaries, "selected": selected,
                 "features": "CORE18 current snapshot; external source-only scaler in protocol.json"},
                outdir / "model.joblib")
    details = {"method": "TCA-SVM-AD", "source_samples": len(xs), "target_unlabeled_samples": len(xt),
               "target_labels_used": 0, "circular_threshold": threshold,
               "accepted_candidates": sum(row["passes_threshold"] for row in candidates),
               "selected": selected,
               "selection": "maximum source circular macro-F1; no target-oracle selection",
               "threshold_warning": None if best_score >= threshold else
                   "No candidate passed the paper's 0.6 threshold; returning the best circular candidate, not a validated reproduction result.",
               "fidelity": "author-preprint algorithm on GSHP data; see README for explicit adaptations"}
    _write(outdir / "method_details.json", details)
    return {"predictions": predictions, "scores": scores, "details": details}
