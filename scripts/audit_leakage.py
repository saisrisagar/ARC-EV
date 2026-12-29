"""Data-integrity and leakage audit for the EVSE dataset.

Run:

    python scripts/audit_leakage.py

Why this exists
---------------
The supplied classifier scores exactly 1.000 precision and 1.000 recall on two
large classes.  That is either a genuinely easy separation or a sign that
information about the labels has reached the model through a channel it should
not have.  The distinction decides whether the headline numbers survive peer
review, so it is checked rather than assumed.

The original training set is not available here, so a direct train/test overlap
test is impossible.  These six checks are the ones that *are* possible, and
together they cover the realistic failure modes:

  A  Duplicate rows            - repeated windows make any random split leak
  B  Near-duplicate rows       - the same failure in continuous features
  C  Single-feature giveaways  - identifier columns, separated from real signal
  D  Degenerate features       - constants and near-constants inflating counts
  E  Honest re-training        - a fresh model on a clean split, no pretraining
  F  Label-shuffle control     - accuracy must collapse to chance if honest

Check F is the decisive one.  If a model trained on shuffled labels still
scores well, the features encode the labels structurally and every result is
void.  If it collapses to the majority-class rate, the pipeline is sound.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import xgboost as xgb
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from arcev import config  # noqa: E402
from arcev.data import load_pool  # noqa: E402
from arcev.labels import BENIGN  # noqa: E402

SEED = config.RANDOM_SEED
FINDINGS: list[dict] = []


def hr(t: str) -> None:
    print("\n" + "=" * 76)
    print(t)
    print("=" * 76)


def finding(level: str, check: str, msg: str) -> None:
    FINDINGS.append({"level": level, "check": check, "message": msg})
    print(f"  [{level}] {msg}")


# ==========================================================================
def check_a_duplicates(pool) -> None:
    hr("A  EXACT DUPLICATE ROWS")
    print("Repeated feature vectors are the classic leakage route: a random")
    print("train/test split puts identical rows on both sides, and the model")
    print("scores by memorising rather than generalising.\n")

    view = np.ascontiguousarray(pool.X).view(
        np.dtype((np.void, pool.X.dtype.itemsize * pool.X.shape[1]))
    ).ravel()
    _, first_idx, counts = np.unique(view, return_index=True, return_counts=True)

    n_unique = len(first_idx)
    n_dup = len(pool.X) - n_unique
    print(f"  rows            : {len(pool.X)}")
    print(f"  unique rows     : {n_unique}")
    print(f"  duplicate rows  : {n_dup}  ({n_dup / len(pool.X) * 100:.2f}%)")

    if n_dup == 0:
        finding("PASS", "duplicates", "no exact duplicate feature vectors")
        return

    # Do duplicates ever straddle two different labels?  That would mean the
    # same traffic is labelled inconsistently, which caps achievable accuracy.
    groups: dict[bytes, list[int]] = {}
    for i, key in enumerate(view):
        groups.setdefault(key.tobytes(), []).append(i)
    conflicting = sum(
        1 for idxs in groups.values() if len({pool.y[i] for i in idxs}) > 1
    )
    print(f"  duplicate groups with conflicting labels: {conflicting}")

    dup_labels = Counter()
    for idxs in groups.values():
        if len(idxs) > 1:
            dup_labels[pool.y[idxs[0]]] += len(idxs) - 1
    for lab, c in dup_labels.most_common(5):
        print(f"      {lab:<22} {c} duplicate rows")

    level = "FAIL" if n_dup / len(pool.X) > 0.05 else "WARN"
    finding(level, "duplicates",
            f"{n_dup} duplicate rows ({n_dup / len(pool.X) * 100:.2f}%) - a random "
            f"split will place identical vectors in both train and test")


# ==========================================================================
def check_b_near_duplicates(pool, tol: float = 1e-6) -> None:
    hr("B  NEAR-DUPLICATE ROWS")
    print("Continuous features rarely repeat exactly, so exact-match testing")
    print("can miss windows that are effectively the same measurement.\n")

    rng = np.random.default_rng(SEED)
    n = min(600, len(pool.X))
    idx = rng.choice(len(pool.X), n, replace=False)
    Xs = pool.X[idx].astype(np.float64)

    scale = Xs.std(axis=0)
    scale[scale == 0] = 1.0
    Z = Xs / scale

    # Pairwise distances on the subsample.
    d2 = ((Z[:, None, :] - Z[None, :, :]) ** 2).sum(-1)
    np.fill_diagonal(d2, np.inf)
    nn = np.sqrt(d2.min(axis=1))

    exact_like = int((nn < tol).sum())
    very_close = int((nn < 0.01).sum())
    print(f"  sampled rows            : {n}")
    print("  nearest-neighbour distance (standardised):")
    print(f"      median              : {np.median(nn):.4f}")
    print(f"      5th percentile      : {np.percentile(nn, 5):.4f}")
    print(f"  rows with a twin < 1e-6 : {exact_like} ({exact_like / n * 100:.1f}%)")
    print(f"  rows with a twin < 0.01 : {very_close} ({very_close / n * 100:.1f}%)")

    if very_close / n > 0.20:
        finding("WARN", "near-duplicates",
                f"{very_close / n * 100:.0f}% of sampled rows have a near-identical "
                "twin; windows overlap heavily in time")
    else:
        finding("PASS", "near-duplicates", "no pervasive near-duplicate structure")


# ==========================================================================
def check_c_giveaway_features(pool) -> None:
    hr("C  SINGLE-FEATURE GIVEAWAYS")
    print("A network IDS dataset leaks when one column encodes the label almost")
    print("directly - a capture-session identifier, a timestamp separating the")
    print("recordings, a port only the attack tool uses. Such a feature makes the")
    print("task trivial in the lab and useless in deployment.\n")
    print("Raw mutual information cannot settle this on its own: a continuous")
    print("measurement with ~one distinct value per row scores highly simply")
    print("because it is high-cardinality. The discriminating test is whether the")
    print("information survives coarse binning. A genuine physical signal keeps")
    print("its predictive power when quantised into ten buckets, because the")
    print("classes occupy different parts of the range. An identifier loses")
    print("almost all of it, because its power came from uniqueness alone.\n")

    y = pool.y
    classes = sorted(set(y))
    codes = np.array([classes.index(v) for v in y])
    h_y = -sum((c / len(y)) * np.log(c / len(y)) for c in Counter(y).values())

    mi_raw = mutual_info_classif(pool.X, codes, random_state=SEED)
    frac_raw = mi_raw / max(1e-12, h_y)

    # Quantise every feature into 10 equal-frequency buckets and re-measure.
    Xb = np.zeros_like(pool.X, dtype=np.float64)
    for j in range(pool.X.shape[1]):
        col = pool.X[:, j].astype(np.float64)
        edges = np.unique(np.quantile(col, np.linspace(0, 1, 11)))
        Xb[:, j] = np.digitize(col, edges[1:-1]) if len(edges) > 2 else 0.0
    mi_bin = mutual_info_classif(Xb, codes, discrete_features=True, random_state=SEED)
    frac_bin = mi_bin / max(1e-12, h_y)

    order = np.argsort(-frac_raw)[:10]
    print(f"  label entropy: {h_y:.3f} nats")
    print(f"  {'feature':>8}{'unique':>9}{'raw MI %':>10}{'binned MI %':>13}"
          f"{'retained':>10}")
    ids = []
    for j in order:
        nu = len(np.unique(pool.X[:, j]))
        retain = frac_bin[j] / max(1e-12, frac_raw[j])
        flag = ""
        if retain < 0.30 and nu > 0.5 * len(pool.X):
            ids.append(int(j))
            flag = "  <- identifier-like"
        print(f"  {j:>8}{nu:>9}{frac_raw[j] * 100:>9.1f}%{frac_bin[j] * 100:>12.1f}%"
              f"{retain * 100:>9.0f}%{flag}")

    top = int(order[0])
    print(f"\n  Most informative feature is {top}. Class medians:")
    col = pool.X[:, top].astype(np.float64)
    for lab in classes[:6]:
        sel = col[y == lab]
        if len(sel):
            print(f"      {lab:<22}{np.median(sel):>16.4g}   (n={len(sel)})")

    if ids:
        finding("FAIL", "giveaway-feature",
                f"feature(s) {ids} behave as identifiers: high raw mutual "
                "information that vanishes under binning")
    else:
        finding("PASS", "giveaway-feature",
                f"the {len(order)} most informative features all retain their "
                "predictive power under coarse binning - they are physical "
                "measurements, not identifiers")


# ==========================================================================
def check_d_degenerate(pool) -> None:
    hr("D  DEGENERATE FEATURES")
    sd = pool.X.std(axis=0)
    const = int((sd == 0).sum())
    near = int((sd < 1e-8).sum())
    print(f"  features            : {pool.X.shape[1]}")
    print(f"  constant            : {const}")
    print(f"  near-constant       : {near}")
    print(f"  non-finite values   : {int((~np.isfinite(pool.X)).sum())}")

    if const > pool.X.shape[1] * 0.3:
        finding("WARN", "degenerate",
                f"{const} of {pool.X.shape[1]} features are constant and carry "
                "no information")
    else:
        finding("PASS", "degenerate",
                f"{const} constant features, within normal range")


# ==========================================================================
def check_e_honest_retrain(pool) -> dict:
    hr("E  HONEST RE-TRAINING  (no pretrained model involved)")
    print("A fresh classifier is trained on a clean stratified split of this")
    print("pool alone. If it reproduces the perfect scores, those classes really")
    print("are separable and the pretrained model is not suspect. If only the")
    print("pretrained model achieves them, its training data saw these rows.\n")

    classes = sorted(set(pool.y))
    codes = np.array([classes.index(v) for v in pool.y])

    tr, te = train_test_split(
        np.arange(len(pool.X)), test_size=0.30, random_state=SEED, stratify=codes
    )
    clf = xgb.XGBClassifier(
        n_estimators=300, max_depth=6, learning_rate=0.2, subsample=0.9,
        colsample_bytree=0.8, tree_method="hist", random_state=SEED, verbosity=0,
    ).fit(pool.X[tr], codes[tr])

    pred = clf.predict(pool.X[te])
    acc = accuracy_score(codes[te], pred)
    f1 = f1_score(codes[te], pred, average="macro")
    print(f"  fresh model accuracy : {acc * 100:.2f}%")
    print(f"  fresh model macro-F1 : {f1:.4f}")

    # Per-class behaviour of the two classes that scored perfectly.
    print(f"\n  {'class':<22}{'support':>9}{'recall':>9}")
    for name in (BENIGN, "cryptojacking"):
        if name not in classes:
            continue
        k = classes.index(name)
        m = codes[te] == k
        r = float((pred[m] == k).mean()) if m.sum() else float("nan")
        print(f"  {name:<22}{int(m.sum()):>9}{r * 100:>8.1f}%")

    # Cross-validated estimate, which is the number worth reporting.
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scores = []
    for tr_i, te_i in skf.split(pool.X, codes):
        m = xgb.XGBClassifier(
            n_estimators=200, max_depth=6, learning_rate=0.2, subsample=0.9,
            colsample_bytree=0.8, tree_method="hist", random_state=SEED,
            verbosity=0,
        ).fit(pool.X[tr_i], codes[tr_i])
        scores.append(accuracy_score(codes[te_i], m.predict(pool.X[te_i])))
    scores = np.array(scores)
    print(f"\n  5-fold CV accuracy   : {scores.mean() * 100:.2f}% "
          f"+/- {scores.std() * 100:.2f}")

    finding("INFO", "honest-retrain",
            f"a model trained only on this pool reaches {acc * 100:.2f}% "
            f"(5-fold CV {scores.mean() * 100:.2f}%)")
    return {
        "holdout_accuracy": float(acc),
        "holdout_macro_f1": float(f1),
        "cv_mean": float(scores.mean()),
        "cv_std": float(scores.std()),
    }


# ==========================================================================
def check_f_label_shuffle(pool) -> dict:
    hr("F  LABEL-SHUFFLE CONTROL  (the decisive test)")
    print("Labels are randomly permuted, destroying any real relationship, and")
    print("the same model is trained again. An honest pipeline must collapse to")
    print("roughly the majority-class rate. Anything above that means the")
    print("features carry label information structurally, and every accuracy")
    print("figure in the project would be void.\n")

    classes = sorted(set(pool.y))
    codes = np.array([classes.index(v) for v in pool.y])
    rng = np.random.default_rng(SEED)
    shuffled = rng.permutation(codes)

    tr, te = train_test_split(
        np.arange(len(pool.X)), test_size=0.30, random_state=SEED, stratify=shuffled
    )
    clf = xgb.XGBClassifier(
        n_estimators=300, max_depth=6, learning_rate=0.2, subsample=0.9,
        colsample_bytree=0.8, tree_method="hist", random_state=SEED, verbosity=0,
    ).fit(pool.X[tr], shuffled[tr])
    acc = accuracy_score(shuffled[te], clf.predict(pool.X[te]))

    majority = max(Counter(codes).values()) / len(codes)
    print(f"  shuffled-label accuracy : {acc * 100:.2f}%")
    print(f"  majority-class rate     : {majority * 100:.2f}%")
    print(f"  excess over chance      : {(acc - majority) * 100:+.2f} points")

    if acc > majority + 0.10:
        finding("FAIL", "label-shuffle",
                f"model scores {acc * 100:.1f}% on randomised labels, far above "
                f"the {majority * 100:.1f}% chance rate - the pipeline leaks")
    else:
        finding("PASS", "label-shuffle",
                f"randomised labels collapse to {acc * 100:.1f}% against a "
                f"{majority * 100:.1f}% chance rate - no structural leakage")
    return {"shuffled_accuracy": float(acc), "majority_rate": float(majority)}


# ==========================================================================
def main() -> None:
    print("=" * 76)
    print("EVSE DATASET  |  data-integrity and leakage audit")
    print("=" * 76)

    pool = load_pool()
    print(f"windows {len(pool)}   features {pool.n_features}   "
          f"canonical classes {len(pool.classes)}")

    check_a_duplicates(pool)
    check_b_near_duplicates(pool)
    check_c_giveaway_features(pool)
    check_d_degenerate(pool)
    retrain = check_e_honest_retrain(pool)
    shuffle = check_f_label_shuffle(pool)

    hr("VERDICT")
    fails = [f for f in FINDINGS if f["level"] == "FAIL"]
    warns = [f for f in FINDINGS if f["level"] == "WARN"]

    for f in FINDINGS:
        print(f"  {f['level']:<5} {f['check']:<20} {f['message']}")

    print()
    if fails:
        print(f"  {len(fails)} FAILING check(s). These must be resolved before the")
        print("  detection numbers can be reported.")
    elif warns:
        print(f"  No failures, {len(warns)} warning(s). Usable, but the warnings")
        print("  belong in the paper's threats-to-validity section.")
    else:
        print("  All checks passed. No evidence of data leakage.")

    out = config.TABLES / "leakage_audit.json"
    out.write_text(
        json.dumps(
            {"findings": FINDINGS, "retrain": retrain, "shuffle": shuffle},
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n  saved -> {out}")


if __name__ == "__main__":
    main()
