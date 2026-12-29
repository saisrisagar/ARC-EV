"""Wave 1 - build and validate the ARC-EV detection core.

Run:

    python scripts/prepare_artifacts.py

What it does
------------
1. Loads the EVSE pool and canonicalises the duplicated labels.
2. Splits it into a conformal calibration half and an untouched evaluation half.
3. Calibrates the split-conformal layer on top of the pretrained classifier.
4. Fits the benign-only novelty ensemble.
5. Saves the fused detector to artifacts/arc_detector.joblib.
6. Prints and stores the detection, calibration and latency results that
   become Tables 1-3 of the paper.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import xgboost as xgb
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from arcev import config, plots  # noqa: E402
from arcev.data import load_pool, split_pool  # noqa: E402
from arcev.detect import ARCDetector, NoveltyDetector, SplitConformal  # noqa: E402
from arcev.labels import BENIGN, family  # noqa: E402

CFG = config.DEFAULT


def hr(title: str) -> None:
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def main() -> None:
    rng_seed = CFG.seed
    np.random.seed(rng_seed)

    # ------------------------------------------------------------------
    hr("1. DATA")
    pool = load_pool()
    print(f"windows          : {len(pool)}")
    print(f"features         : {pool.n_features}")
    print(f"raw labels       : {len(set(pool.y_raw))}")
    print(f"canonical classes: {len(pool.classes)}")
    counts = {c: int((pool.y == c).sum()) for c in pool.classes}
    for c, n in sorted(counts.items(), key=lambda kv: -kv[1]):
        print(f"    {c:<24} {n:>5}")

    cal, ev = split_pool(pool, CFG.detect.calib_fraction, rng_seed)
    print(f"\ncalibration split: {len(cal)}   evaluation split: {len(ev)}")

    # ------------------------------------------------------------------
    hr("2. CLASSIFIER")
    booster = xgb.XGBClassifier()
    booster.load_model(str(config.XGB_MODEL))
    n_raw = int(booster.n_classes_)
    print(f"loaded {config.XGB_MODEL.name}  ({n_raw} raw classes)")

    # The raw class order of the booster is the label-encoder order, which is
    # the sorted order of the original label strings.
    raw_classes = sorted({str(v) for v in pool.y_raw})
    if len(raw_classes) != n_raw:
        raise SystemExit(
            f"class-count mismatch: booster has {n_raw}, data has {len(raw_classes)}"
        )
    print(f"raw class order  : {raw_classes}")

    # ------------------------------------------------------------------
    hr("3. CONFORMAL CALIBRATION  (N1)")
    proj = ARCDetector._projection_matrix(raw_classes, pool.classes)
    p_cal = booster.predict_proba(cal.X) @ proj
    p_cal /= np.clip(p_cal.sum(axis=1, keepdims=True), 1e-12, None)

    conformal = SplitConformal(
        classes=pool.classes,
        alpha=CFG.detect.alpha,
        mode=CFG.detect.conformal_mode,
        groups={c: family(c) for c in pool.classes},
    ).fit(p_cal, cal.y)
    print(f"alpha            : {conformal.alpha}  (target coverage "
          f"{1 - conformal.alpha:.0%})")
    print(f"conditioning     : {conformal.mode}")
    print(f"calibration size : {conformal.n_calib}")
    print(f"marginal q_hat   : {conformal.q_hat:.6f}")
    print(f"min points per key for a feasible conditional quantile: "
          f"{conformal.min_calib_per_key}")
    for key in sorted(conformal.calib_scores_per_key):
        n = len(conformal.calib_scores_per_key[key])
        q = conformal.q_hat_per_key[key]
        flag = "  <- falls back to marginal" if not np.isfinite(q) else ""
        print(f"    {key:<18} n={n:<5} q_hat={q:.6f}{flag}")

    # ------------------------------------------------------------------
    hr("4. NOVELTY DETECTOR  (benign-only)")
    X_benign_cal = cal.rows_of(BENIGN)
    print(f"benign calibration windows: {len(X_benign_cal)}")
    novelty = NoveltyDetector(
        mode=CFG.detect.novelty_mode,
        fusion=CFG.detect.novelty_fusion,
        contamination=CFG.detect.novelty_contamination,
        lof_neighbors=CFG.detect.lof_neighbors,
        knn_neighbors=CFG.detect.knn_neighbors,
        iforest_estimators=CFG.detect.iforest_estimators,
        pca_components=CFG.detect.pca_components,
        random_state=rng_seed,
    ).fit(X_benign_cal, target_fpr=CFG.detect.novelty_target_fpr)
    print(f"PCA subspace     : {novelty.pca.n_components_} dims "
          f"(retains {novelty.explained_variance:.1%} of benign variance)")
    print(f"mode             : {novelty.mode}  scorers={novelty.active_scorers}  "
          f"fusion={novelty.fusion}")
    print(f"calibrated tau   : {novelty.threshold:.4f}  "
          f"(target benign false-novelty rate {CFG.detect.novelty_target_fpr:.1%})")

    # ------------------------------------------------------------------
    detector = ARCDetector(
        booster=booster,
        raw_classes=raw_classes,
        conformal=conformal,
        novelty=novelty,
        attack_prob_threshold=CFG.detect.attack_prob_threshold,
    )
    out_path = config.ARTIFACTS / "arc_detector.joblib"
    detector.save(out_path)
    print(f"\nsaved detector -> {out_path}")

    # ==================================================================
    #  EVALUATION on the untouched half
    # ==================================================================
    hr("5. DETECTION PERFORMANCE  (evaluation split, never seen in calibration)")
    p_ev = detector.canonical_proba(ev.X)
    y_hat = np.array([pool.classes[i] for i in p_ev.argmax(axis=1)], dtype=object)

    acc = accuracy_score(ev.y, y_hat)
    bacc = balanced_accuracy_score(ev.y, y_hat)
    f1m = f1_score(ev.y, y_hat, average="macro", zero_division=0)
    f1w = f1_score(ev.y, y_hat, average="weighted", zero_division=0)

    print(f"accuracy          : {acc * 100:.2f} %")
    print(f"balanced accuracy : {bacc * 100:.2f} %")
    print(f"macro F1          : {f1m:.4f}")
    print(f"weighted F1       : {f1w:.4f}")
    print("\n" + classification_report(ev.y, y_hat, zero_division=0, digits=3))

    # Confusion matrix over the canonical classes.
    cm = confusion_matrix(ev.y, y_hat, labels=pool.classes)
    cm_path = plots.fig_confusion(
        cm, pool.classes, acc, config.FIGURES / "fig0_confusion_matrix.png"
    )
    print(f"confusion matrix  -> {cm_path}")

    print("\nmost frequent confusions (off-diagonal):")
    pairs = [
        (int(cm[i, j]), pool.classes[i], pool.classes[j])
        for i in range(len(pool.classes))
        for j in range(len(pool.classes))
        if i != j and cm[i, j] > 0
    ]
    for c, a, b in sorted(pairs, reverse=True)[:6]:
        print(f"    {a:<22} mistaken for {b:<22} {c:>4} times")

    # Binary attack / benign view - what the response loop actually acts on.
    y_bin = (ev.y != BENIGN).astype(int)
    yhat_bin = (y_hat != BENIGN).astype(int)
    tp = int(((y_bin == 1) & (yhat_bin == 1)).sum())
    fn = int(((y_bin == 1) & (yhat_bin == 0)).sum())
    fp = int(((y_bin == 0) & (yhat_bin == 1)).sum())
    tn = int(((y_bin == 0) & (yhat_bin == 0)).sum())
    print("binary attack detection")
    print(f"    TP {tp}   FN {fn}   FP {fp}   TN {tn}")
    print(f"    recall (attack) : {tp / max(1, tp + fn) * 100:.2f} %")
    print(f"    FPR             : {fp / max(1, fp + tn) * 100:.2f} %")

    # ------------------------------------------------------------------
    hr("6. CONFORMAL CALIBRATION QUALITY  (the N1 guarantee, empirically)")
    diag = conformal.evaluate(p_ev, ev.y)
    print(f"target coverage   : {diag['target_coverage']:.3f}")
    print(f"empirical coverage: {diag['coverage']:.3f}")
    print(f"mean set size     : {diag['mean_set_size']:.3f}")
    print(f"empty-set rate    : {diag['empty_rate']:.4f}")
    print("\nper-class coverage")
    print(f"    {'class':<24}{'n':>5}{'cov':>8}{'size':>8}{'empty':>8}")
    for c, s in sorted(diag["per_class"].items(), key=lambda kv: -kv[1]["n"]):
        print(f"    {c:<24}{s['n']:>5}{s['coverage']:>8.3f}"
              f"{s['mean_set_size']:>8.2f}{s['empty_rate']:>8.3f}")

    # ------------------------------------------------------------------
    hr("6b. NOVELTY CHANNEL  (does the benign-only view separate attacks?)")
    nu = novelty.score(ev.X)
    comp = novelty.components(ev.X)
    is_atk = (ev.y != BENIGN).astype(int)
    nov_auc = roc_auc_score(is_atk, nu)
    print(f"novelty AUC (attack vs benign, fused) : {nov_auc:.4f}")
    for name, s in comp.items():
        print(f"    {name:<10} AUC {roc_auc_score(is_atk, s):.4f}")
    print(f"benign  novelty  mean {nu[is_atk == 0].mean():.3f}  "
          f"p95 {np.percentile(nu[is_atk == 0], 95):.3f}")
    print(f"attack  novelty  mean {nu[is_atk == 1].mean():.3f}  "
          f"p05 {np.percentile(nu[is_atk == 1], 5):.3f}")
    print(f"\nflag rate at tau={detector.novelty_threshold}: "
          f"benign {(nu[is_atk == 0] >= detector.novelty_threshold).mean():.3f}   "
          f"attack {(nu[is_atk == 1] >= detector.novelty_threshold).mean():.3f}")

    # ------------------------------------------------------------------
    hr("7. FUSED DECISION BREAKDOWN")
    decisions = detector.decide_batch(ev.X)
    kinds = np.array([d.kind for d in decisions], dtype=object)
    is_attack_true = ev.y != BENIGN

    for k in ("benign", "known-attack", "unknown-attack"):
        m = kinds == k
        if m.sum() == 0:
            print(f"{k:<16} 0")
            continue
        print(f"{k:<16} {int(m.sum()):>5}   "
              f"(true attacks among them: {int(is_attack_true[m].sum())})")

    named_ok = np.array(
        [d.label == t for d, t in zip(decisions, ev.y)]
    )
    print(f"\nfused end-to-end naming accuracy: {named_ok.mean() * 100:.2f} %")

    # ------------------------------------------------------------------
    hr("8. INFERENCE LATENCY  (single-window online path)")
    sample_idx = np.random.default_rng(rng_seed).choice(len(ev), 200, replace=False)
    lat = []
    for i in sample_idx:
        t0 = time.perf_counter()
        detector.decide(ev.X[i])
        lat.append((time.perf_counter() - t0) * 1000.0)
    lat = np.array(lat)
    print(f"mean   : {lat.mean():.2f} ms")
    print(f"median : {np.median(lat):.2f} ms")
    print(f"p95    : {np.percentile(lat, 95):.2f} ms")
    print(f"p99    : {np.percentile(lat, 99):.2f} ms")
    print(f"max    : {lat.max():.2f} ms")
    print(f"\ndetection budget per tick ({CFG.sim.dt * 1000:.0f} ms): "
          f"{'OK' if np.percentile(lat, 99) < CFG.sim.dt * 1000 else 'TOO SLOW'}")

    # ------------------------------------------------------------------
    report = {
        "n_windows": len(pool),
        "n_features": int(pool.n_features),
        "n_raw_classes": len(raw_classes),
        "n_canonical_classes": len(pool.classes),
        "class_counts": counts,
        "calib_size": len(cal),
        "eval_size": len(ev),
        "accuracy": float(acc),
        "balanced_accuracy": float(bacc),
        "macro_f1": float(f1m),
        "weighted_f1": float(f1w),
        "binary": {"tp": tp, "fn": fn, "fp": fp, "tn": tn},
        "conformal": diag,
        "latency_ms": {
            "mean": float(lat.mean()),
            "median": float(np.median(lat)),
            "p95": float(np.percentile(lat, 95)),
            "p99": float(np.percentile(lat, 99)),
        },
        "fused_naming_accuracy": float(named_ok.mean()),
    }
    rp = config.TABLES / "wave1_detection.json"
    rp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nsaved report -> {rp}")


if __name__ == "__main__":
    main()
