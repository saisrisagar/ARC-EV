"""ARC-EV: run every experiment and produce every result table and figure.

Run:

    python scripts/run_experiments.py

Experiments
-----------
E1  Timing        MTTD / MTTR / containment for every attack class
E2  Comparison    ARC-EV vs base paper vs static rule vs no defence
E3  Cascade       the base paper's EC-2, with and without anticipation
E4  Zero-day      attack classes removed from training entirely
E5  Ablations     contribution of each of N2, N3, N4
E6  Scalability   3 to 20 stations
E7  Adaptive      an attacker that retreats when mitigation bites
E8  Safety        the cost-policy sweep that exercises the safety layer
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from arcev import attacks as scen  # noqa: E402
from arcev import config, plots  # noqa: E402
from arcev.data import load_pool  # noqa: E402
from arcev.detect import ARCDetector, NoveltyDetector, SplitConformal  # noqa: E402
from arcev.engine import MODES, Simulation  # noqa: E402
from arcev.labels import BENIGN, family  # noqa: E402
from arcev.metrics import aggregate, by_attack_type, episode_metrics  # noqa: E402

CFG = config.DEFAULT
DEADLINE = CFG.sim.containment_deadline_s

ATTACKS = [
    "syn-flood", "tcp-flood", "udp-flood", "icmp-flood", "push-ack-flood",
    "synonymous-ip-flood", "icmp-fragmentation", "port-scan", "os-scan",
    "vuln-scan", "aggressive-scan", "service-detection", "os-fingerprinting",
    "syn-stealth", "cryptojacking",
]

RESULTS: dict = {}


def hr(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def load_detector():
    booster = xgb.XGBClassifier()
    booster.load_model(str(config.XGB_MODEL))
    return ARCDetector.load(config.ARTIFACTS / "arc_detector.joblib", booster), booster


# ==========================================================================
def e1_timing(pool, det, repeats: int = 3) -> dict:
    hr("E1  TIMING: how fast does ARC-EV detect and contain each attack?")
    records = []
    for atk in ATTACKS:
        for seed in range(repeats):
            sim = Simulation(pool, det, mode="arcev", n_stations=3, seed=seed)
            res = sim.run(scen.single(atk, duration_s=12.0))
            records += episode_metrics(res, DEADLINE)

    agg = aggregate(records)
    per = by_attack_type(records)

    print("Attacks are segmented by whether they can actually overload the")
    print("station.  A scan that never approaches capacity has no service damage")
    print("to contain, and blocking it would cost the customer for nothing.\n")

    print(f"{'attack':<22}{'n':>4}{'harm':>6}{'det%':>7}{'name%':>7}{'cont%':>7}"
          f"{'MTTD ms':>9}{'MTTR ms':>9}{'total ms':>10}{'SLA%':>7}")
    for atk, a in per.items():
        harm = "yes" if a["n_damaging"] > 0 else "no"
        print(f"{atk:<22}{a['n_attacks']:>4}{harm:>6}"
              f"{a['detection_rate'] * 100:>7.1f}"
              f"{a['naming_accuracy'] * 100:>7.1f}"
              f"{a['containment_rate'] * 100:>7.1f}"
              f"{(a['mttd_s']['mean'] or 0) * 1000:>9.0f}"
              f"{(a['mttr_s']['mean'] or 0) * 1000:>9.0f}"
              f"{(a['total_s']['mean'] or 0) * 1000:>10.0f}"
              f"{a['sla_compliance'] * 100:>7.1f}")

    print("\n" + "-" * 78)
    print(f"OVERALL   attacks={agg['n_attacks']}   "
          f"detection={agg['detection_rate'] * 100:.2f}%")
    print()
    print(f"  SERVICE-AFFECTING ATTACKS  (n={agg['n_damaging']})")
    print(f"     contained           : {agg['containment_rate_damaging'] * 100:.2f}%")
    print(f"     within {DEADLINE:.0f} s deadline : {agg['sla_damaging'] * 100:.2f}%")
    print(f"     MTTD                : {agg['mttd_s']['mean'] * 1000:.0f} ms mean")
    print(f"     time to containment : "
          f"mean {agg['total_s_damaging']['mean'] * 1000:.0f} ms   "
          f"p95 {agg['total_s_damaging']['p95'] * 1000:.0f} ms")
    print(f"     collateral          : "
          f"{agg['collateral_damaging']['mean']:.1f} legit requests dropped")
    if agg["prevented_rate"] > 0:
        print(f"     neutralised before detection : "
              f"{agg['prevented_rate'] * 100:.1f}% "
              f"(absorbed by pre-emptive hardening)")
    print()
    print(f"  NON-DAMAGING ATTACKS  (n={agg['n_harmless']}, mostly reconnaissance)")
    print(f"     detected            : {agg['detection_rate'] * 100:.2f}%")
    print(f"     collateral          : "
          f"{agg['collateral_harmless']['mean']:.1f} legit requests dropped")
    print("     The planner declines to disrupt service for these: they cause no")
    print("     congestion, so any countermeasure is pure loss to the customer.")

    plots.fig_timing(per, config.FIGURES / "fig3_timing_by_attack.png")
    return {"overall": agg, "per_attack": per}


# ==========================================================================
def e2_comparison(pool, det, repeats: int = 3) -> dict:
    hr("E2  COMPARISON: ARC-EV against the base paper and a static rule")
    modes = ["none", "paper", "static", "arcev"]
    summary, keep = {}, {}

    for mode in modes:
        recs, expo, energy, unsafe, offline = [], 0.0, 0.0, 0, 0
        for atk in ["syn-flood", "tcp-flood", "udp-flood", "cryptojacking",
                    "port-scan", "vuln-scan"]:
            for seed in range(repeats):
                sim = Simulation(pool, det, mode=mode, n_stations=3, seed=seed)
                res = sim.run(scen.single(atk, duration_s=12.0))
                ms = episode_metrics(res, DEADLINE)
                recs += ms
                expo += sum(m.attack_exposure_s for m in ms)
                energy += sum(m.energy_lost_kwh for m in ms)
                unsafe += sum(m.unsafe_interruptions for m in ms)
                offline += sum(m.went_offline for m in ms)
                if atk == "syn-flood" and seed == 0:
                    keep[mode] = res

        a = aggregate(recs)
        n = max(1, a["n_attacks"])
        summary[mode] = {
            **a,
            "exposure": expo / n,
            "energy_lost": energy / n,
            "unsafe": unsafe,
            "offline": offline,
        }

    hdr = (f"{'defence':<26}{'det%':>6}{'name%':>7}{'cont%':>7}{'MTTD':>7}"
           f"{'total':>7}{'expo':>7}{'kWh':>7}{'dead':>6}{'waste':>8}")
    print(hdr)
    print("-" * len(hdr))
    for m in modes:
        s = summary[m]
        cd = s.get("containment_rate_damaging")
        print(f"{MODES[m].label[:25]:<26}"
              f"{s['detection_rate'] * 100:>6.1f}"
              f"{s['naming_accuracy'] * 100:>7.1f}"
              f"{(cd * 100 if cd is not None else 0.0):>7.1f}"
              f"{(s['mttd_s']['mean'] or 0) * 1000:>7.0f}"
              f"{(s['total_s_damaging']['mean'] or 0) * 1000:>7.0f}"
              f"{s['exposure']:>7.2f}{s['energy_lost']:>7.3f}{s['offline']:>6}"
              f"{(s['collateral_harmless']['mean'] or 0):>8.1f}")
    print("\ncont% = containment of service-affecting attacks;  dead = stations lost;")
    print("waste = legitimate requests sacrificed defending against harmless scans.")

    base, arc, st = summary["paper"], summary["arcev"], summary["static"]
    print(f"\nARC-EV vs base paper : attack exposure {base['exposure']:.2f} s -> "
          f"{arc['exposure']:.2f} s "
          f"({base['exposure'] / max(1e-9, arc['exposure']):.1f}x lower), "
          f"stations lost {base['offline']} -> {arc['offline']}")
    print(f"ARC-EV vs static rule: comparable containment of real threats, but "
          f"{(st['collateral_harmless']['mean'] or 0):.0f} vs "
          f"{(arc['collateral_harmless']['mean'] or 0):.0f} legitimate requests "
          f"sacrificed on harmless scans")

    plots.fig_containment(keep, "CS-1", config.FIGURES / "fig1_containment.png")
    plots.fig_mode_comparison(summary, config.FIGURES / "fig4_mode_comparison.png")
    return summary


# ==========================================================================
def e3_cascade(pool, det) -> dict:
    hr("E3  CASCADE: the base paper's EC-2, and whether anticipation breaks it")
    out, keep = {}, {}

    for trigger in ("offline", "timed"):
        print(f"\n--- cascade trigger = {trigger} ---")
        print(f"{'defence':<34}{'attacked':>9}{'lost':>6}{'cont%':>7}"
              f"{'expo s':>8}{'kWh':>8}{'antic':>7}")
        for mode in ["none", "paper", "static", "no-anticipate", "arcev"]:
            sim = Simulation(pool, det, mode=mode, n_stations=3, seed=1)
            res = sim.run(scen.cascade(duration_s=25.0, trigger=trigger))
            ms = episode_metrics(res, DEADLINE)
            a = aggregate(ms)
            row = {
                "attacked": len(ms),
                "lost": sum(m.went_offline for m in ms),
                "containment_rate": a["containment_rate"],
                "exposure": sum(m.attack_exposure_s for m in ms),
                "energy_lost": sum(m.energy_lost_kwh for m in ms),
                "anticipatory": res.anticipatory_actions,
            }
            out[f"{trigger}/{mode}"] = row
            print(f"{MODES[mode].label:<34}{row['attacked']:>9}{row['lost']:>6}"
                  f"{row['containment_rate'] * 100:>7.1f}{row['exposure']:>8.2f}"
                  f"{row['energy_lost']:>8.3f}{row['anticipatory']:>7}")
            if trigger == "offline" and mode in ("paper", "arcev"):
                keep[mode] = res

    o = out["offline/paper"], out["offline/arcev"]
    print(f"\nUnder the paper's own EC-2 conditions: base paper loses "
          f"{o[0]['lost']} of 3 stations, ARC-EV loses {o[1]['lost']}.")
    t = out["timed/no-anticipate"], out["timed/arcev"]
    print(f"With a campaign that spreads regardless, anticipation cuts exposure "
          f"{t[0]['exposure']:.2f} s -> {t[1]['exposure']:.2f} s "
          f"({(1 - t[1]['exposure'] / max(1e-9, t[0]['exposure'])) * 100:.0f}% lower).")

    if keep:
        plots.fig_opinions(keep, config.FIGURES / "fig2_cascade_opinions.png")
    return out


# ==========================================================================
def e4_zero_day(pool, booster) -> list[dict]:
    hr("E4  ZERO-DAY: can ARC-EV flag attacks removed from training entirely?")
    print("For each attack class we retrain the classifier without it, then ask")
    print("whether its traffic is still recognised as hostile.\n")

    rng = np.random.default_rng(CFG.seed)
    held_out_classes = [
        "syn-flood", "udp-flood", "cryptojacking", "port-scan",
        "synonymous-ip-flood", "vuln-scan",
    ]
    rows = []

    print(f"  {'held-out class':<22}{'n':>5}{'supervised only':>17}{'ARC-EV':>9}"
          f"{'unknown-set':>12}")
    for held in held_out_classes:
        mask = pool.y == held
        keep_idx = np.where(~mask)[0]
        test_idx = np.where(mask)[0]

        # Train / calibrate split over everything except the held-out class.
        rng.shuffle(keep_idx)
        cut = int(0.65 * len(keep_idx))
        tr, cal = keep_idx[:cut], keep_idx[cut:]

        classes = sorted(set(pool.y[tr]))
        cmap = {c: i for i, c in enumerate(classes)}
        y_tr = np.array([cmap[c] for c in pool.y[tr]])

        clf = xgb.XGBClassifier(
            n_estimators=150, max_depth=6, learning_rate=0.2,
            subsample=0.9, colsample_bytree=0.8, tree_method="hist",
            random_state=CFG.seed, verbosity=0,
        ).fit(pool.X[tr], y_tr)

        p_cal = clf.predict_proba(pool.X[cal])
        conf = SplitConformal(
            classes=classes, alpha=CFG.detect.alpha, mode="group",
            groups={c: family(c) for c in classes},
        ).fit(p_cal, pool.y[cal])

        benign_cal = pool.X[cal][pool.y[cal] == BENIGN]
        nov = NoveltyDetector(
            mode=CFG.detect.novelty_mode, pca_components=CFG.detect.pca_components,
            random_state=CFG.seed,
        ).fit(benign_cal, target_fpr=CFG.detect.novelty_target_fpr)

        det = ARCDetector(
            booster=clf, raw_classes=classes, conformal=conf, novelty=nov,
            attack_prob_threshold=CFG.detect.attack_prob_threshold,
        )

        # How the two systems react to an attack neither has ever seen.
        X_new = pool.X[test_idx]
        decisions = det.decide_batch(X_new)
        arc_flag = np.mean([d.is_attack for d in decisions])
        unknown = np.mean([d.is_unknown for d in decisions])

        # Supervised baseline: whatever the retrained classifier's argmax says.
        p = clf.predict_proba(X_new)
        pred = [classes[i] for i in p.argmax(axis=1)]
        soft_flag = float(np.mean([c != BENIGN for c in pred]))

        rows.append({
            "held_out": held,
            "n": int(len(test_idx)),
            "softmax_flag_rate": soft_flag,
            "arcev_flag_rate": float(arc_flag),
            "unknown_rate": float(unknown),
        })
        print(f"  {held:<22}{len(test_idx):>5}{soft_flag * 100:>16.1f}%"
              f"{arc_flag * 100:>8.1f}%{unknown * 100:>12.1f}%")

    m_soft = np.mean([r["softmax_flag_rate"] for r in rows]) * 100
    m_arc = np.mean([r["arcev_flag_rate"] for r in rows]) * 100
    print(f"\nmean: supervised classifier alone {m_soft:.1f}%, "
          f"ARC-EV {m_arc:.1f}%  (+{m_arc - m_soft:.1f} points)")

    plots.fig_zero_day(rows, config.FIGURES / "fig5_zero_day.png")
    return rows


# ==========================================================================
def e5_ablations(pool, det, repeats: int = 3) -> dict:
    hr("E5  ABLATIONS: what does each contribution actually buy?")
    out = {}
    print(f"{'configuration':<44}{'cont%':>7}{'expo s':>8}{'waste':>8}{'unsafe':>8}")

    for mode in ["arcev", "no-risk", "no-safety", "no-anticipate", "static"]:
        recs, expo, energy, unsafe = [], 0.0, 0.0, 0
        for atk in ["syn-flood", "udp-flood", "cryptojacking", "port-scan"]:
            for seed in range(repeats):
                sim = Simulation(pool, det, mode=mode, n_stations=3, seed=seed)
                res = sim.run(scen.single(atk, duration_s=12.0))
                ms = episode_metrics(res, DEADLINE)
                recs += ms
                expo += sum(m.attack_exposure_s for m in ms)
                energy += sum(m.energy_lost_kwh for m in ms)
                unsafe += sum(m.unsafe_interruptions for m in ms)
        a = aggregate(recs)
        n = max(1, a["n_attacks"])
        cd = a.get("containment_rate_damaging")
        waste = a["collateral_harmless"]["mean"] or 0.0
        out[mode] = {
            "containment_rate_damaging": cd,
            "exposure": expo / n,
            "energy_lost": energy / n,
            "wasted_requests": waste,
            "unsafe": unsafe,
        }
        print(f"{MODES[mode].label:<44}"
              f"{(cd * 100 if cd is not None else 0.0):>7.1f}"
              f"{expo / n:>8.2f}{waste:>8.1f}{unsafe:>8}")

    print("\ncont%  = containment of service-affecting attacks only")
    print("waste  = legitimate requests dropped defending harmless scans")
    print("unsafe = charging sessions cut while the vehicle drew significant power")
    return out


# ==========================================================================
def e6_scalability(pool, det) -> list[dict]:
    hr("E6  SCALABILITY: does the closed loop hold as the network grows?")
    rows = []
    print(f"{'stations':>9}{'attacked':>10}{'cont%':>8}{'MTTD ms':>10}"
          f"{'total ms':>10}{'prevent%':>10}{'wall s':>9}")

    for n in (3, 6, 10, 20):
        t0 = time.perf_counter()
        targets = [f"CS-{i}" for i in range(1, min(n, 4) + 1)]
        types = ["syn-flood", "udp-flood", "port-scan", "cryptojacking"][: len(targets)]
        sim = Simulation(pool, det, mode="arcev", n_stations=n,
                         stations_per_zone=5, seed=3)
        res = sim.run(scen.multi(types, targets, duration_s=15.0))
        ms = episode_metrics(res, DEADLINE)
        a = aggregate(ms)
        wall = time.perf_counter() - t0
        row = {
            "n_stations": n,
            "attacked": len(ms),
            "containment_rate": a["containment_rate"],
            "mttd_ms": (a["mttd_s"]["mean"] or 0) * 1000,
            "total_ms": (a["total_s"]["mean"] or 0) * 1000,
            "prevented": a["prevented_rate"],
            "wall_s": wall,
        }
        rows.append(row)
        print(f"{n:>9}{len(ms):>10}{a['containment_rate'] * 100:>8.1f}"
              f"{row['mttd_ms']:>10.0f}{row['total_ms']:>10.0f}"
              f"{a['prevented_rate'] * 100:>10.1f}{wall:>9.1f}")

    print("\nprevent% = attacks absorbed by pre-emptive hardening before they")
    print("were ever detected; these are excluded from the MTTD column.")
    plots.fig_scalability(rows, config.FIGURES / "fig6_scalability.png")
    return rows


# ==========================================================================
def e7_adaptive(pool, det, repeats: int = 3) -> dict:
    hr("E7  ADAPTIVE ATTACKER: one that retreats when mitigation takes effect")
    out = {}
    print(f"{'defence':<34}{'cont%':>7}{'expo s':>9}{'re-detections':>15}")

    for mode in ["static", "arcev"]:
        recs, expo, actions = [], 0.0, 0
        for seed in range(repeats):
            sim = Simulation(pool, det, mode=mode, n_stations=3, seed=seed)
            res = sim.run(scen.adaptive(duration_s=25.0))
            ms = episode_metrics(res, DEADLINE)
            recs += ms
            expo += sum(m.attack_exposure_s for m in ms)
            actions += sum(len(m.actions) for m in ms)
        a = aggregate(recs)
        out[mode] = {
            "containment_rate": a["containment_rate"],
            "exposure": expo / max(1, len(recs)),
            "actions": actions,
        }
        print(f"{MODES[mode].label:<34}{a['containment_rate'] * 100:>7.1f}"
              f"{out[mode]['exposure']:>9.2f}{actions:>15}")
    return out


# ==========================================================================
def e8_safety(pool, det, repeats: int = 3) -> dict:
    """Sweep the operator's damage-to-service cost ratio (N2) and show what
    the safety layer (N3) does once that ratio makes isolation attractive.

    Under the default cost policy the planner never selects isolation -- the
    collateral of disconnecting a paying customer outweighs the residual
    damage a strong filter leaves behind -- so the safety constraints are
    never exercised and the N3 ablation shows nothing.  That is the correct
    behaviour, but it leaves the safeguard untested.

    A real operator may weight attack damage far above service continuity
    (a utility protecting grid stability, say).  Sweeping `damage_scale`
    reproduces that policy space, and it is in the aggressive region that the
    safety layer earns its place: the planner starts choosing isolation, and
    without N3 those isolations cut vehicles that are actively drawing power.
    """
    hr("E8  SAFETY LAYER: what happens when the cost policy favours isolation?")
    print("damage_scale is the operator's weighting of attack damage against")
    print("loss of charging service.  Higher means more willing to disrupt.\n")

    out = {}
    print(f"{'damage_scale':>13}{'safety':>9}{'isolations':>12}"
          f"{'unsafe cuts':>13}{'downgrades':>12}{'kWh lost':>10}")
    for scale in (1.0, 3.0, 6.0, 12.0):
        cfg = config.Config(
            response=config.ResponseConfig(damage_scale=scale),
        )
        for safety_on in (True, False):
            mode = "arcev" if safety_on else "no-safety"
            iso = unsafe = down = 0
            energy = 0.0
            for atk in ["syn-flood", "tcp-flood", "synonymous-ip-flood"]:
                for seed in range(repeats):
                    sim = Simulation(pool, det, mode=mode, n_stations=3,
                                     cfg=cfg, seed=seed)
                    res = sim.run(scen.single(atk, duration_s=12.0))
                    ms = episode_metrics(res, DEADLINE)
                    iso += sum(a.count("isolate") for m in ms for a in [m.actions])
                    unsafe += sum(m.unsafe_interruptions for m in ms)
                    energy += sum(m.energy_lost_kwh for m in ms)
                    down += res.safety_downgrades
            out[f"{scale}/{mode}"] = {
                "isolations": iso, "unsafe": unsafe,
                "downgrades": down, "energy_lost": energy,
            }
            print(f"{scale:>13.1f}{('on' if safety_on else 'OFF'):>9}"
                  f"{iso:>12}{unsafe:>13}{down:>12}{energy:>10.3f}")

    worst = max((v["unsafe"] for k, v in out.items() if "no-safety" in k),
                default=0)
    best = max((v["unsafe"] for k, v in out.items() if "/arcev" in k), default=0)
    print("\nAcross the whole policy sweep the safety layer held unsafe session")
    print(f"cuts to {best}, against {worst} without it.")
    return out


# ==========================================================================
def main() -> None:
    t_start = time.perf_counter()
    print("=" * 78)
    print("ARC-EV  |  full experimental evaluation")
    print("=" * 78)

    pool = load_pool()
    det, booster = load_detector()
    print(f"pool: {len(pool)} windows, {pool.n_features} features, "
          f"{len(pool.classes)} canonical classes")
    print(f"tick: {CFG.sim.dt * 1000:.0f} ms   containment deadline: {DEADLINE:.0f} s")

    RESULTS["e1_timing"] = e1_timing(pool, det)
    RESULTS["e2_comparison"] = e2_comparison(pool, det)
    RESULTS["e3_cascade"] = e3_cascade(pool, det)
    RESULTS["e4_zero_day"] = e4_zero_day(pool, booster)
    RESULTS["e5_ablations"] = e5_ablations(pool, det)
    RESULTS["e6_scalability"] = e6_scalability(pool, det)
    RESULTS["e7_adaptive"] = e7_adaptive(pool, det)
    RESULTS["e8_safety"] = e8_safety(pool, det)

    out = config.TABLES / "experiments.json"
    out.write_text(json.dumps(RESULTS, indent=2, default=str), encoding="utf-8")

    hr("DONE")
    print(f"tables  -> {out}")
    for f in sorted(config.FIGURES.glob("*.png")):
        print(f"figure  -> {f}")
    print(f"\ntotal runtime: {time.perf_counter() - t_start:.1f} s")


if __name__ == "__main__":
    main()
