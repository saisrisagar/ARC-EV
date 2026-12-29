"""ARC-EV live demonstration: one attack, narrated end to end.

Run:

    python scripts/demo.py                 # SYN flood on a 3-station network
    python scripts/demo.py udp-flood       # any attack class
    python scripts/demo.py syn-flood 5     # ... on a 5-station network

Prints, tick by tick, what the charging network experienced and what each of
the six agents did about it: the traffic that arrived, the calibrated
detection, the expected-cost table the planner minimised, the safety
constraint that fired, and the moment containment was verified.
"""

from __future__ import annotations

import sys
from pathlib import Path

import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from arcev import attacks as scen  # noqa: E402
from arcev import config  # noqa: E402
from arcev.agents import PlanningAgent  # noqa: E402
from arcev.data import load_pool  # noqa: E402
from arcev.detect import ARCDetector  # noqa: E402
from arcev.engine import Simulation  # noqa: E402
from arcev.labels import severity  # noqa: E402
from arcev.metrics import episode_metrics  # noqa: E402
from arcev.response import CATALOGUE  # noqa: E402

CFG = config.DEFAULT


def rule(char: str = "=", n: int = 76) -> None:
    print(char * n)


def banner(title: str) -> None:
    print()
    rule()
    print(f"  {title}")
    rule()


def main() -> None:
    attack = sys.argv[1] if len(sys.argv) > 1 else "syn-flood"
    n_stations = int(sys.argv[2]) if len(sys.argv) > 2 else 3

    banner("ARC-EV  |  live attack demonstration")
    print(f"  attack             : {attack}")
    print(f"  charging network   : {n_stations} stations")
    print(f"  simulation tick    : {CFG.sim.dt * 1000:.0f} ms")
    print(f"  containment deadline: {CFG.sim.containment_deadline_s:.0f} s")

    pool = load_pool()
    booster = xgb.XGBClassifier()
    booster.load_model(str(config.XGB_MODEL))
    det = ARCDetector.load(config.ARTIFACTS / "arc_detector.joblib", booster)

    # ------------------------------------------------------------------
    banner("THE RESPONSE CATALOGUE  (what the planner may choose from)")
    print(f"  {'action':<20}{'efficacy':>10}{'install':>10}{'collateral':>12}")
    for name, s in CATALOGUE.items():
        print(f"  {name:<20}{s.efficacy * 100:>9.0f}%"
              f"{s.install_ticks * CFG.sim.dt * 1000:>9.0f}ms"
              f"{s.service_cost * 100:>11.0f}%")
    print("\n  No action is instantaneous, free, or perfectly effective.")
    print("  That is why containment has to be earned rather than declared.")

    # ------------------------------------------------------------------
    banner("THE RISK CALCULATION  (agent 4: expected-cost minimisation)")
    planner = PlanningAgent(CFG.response, CFG.sim)
    sev = severity(attack)
    print(f"  severity of {attack}: {sev:.2f}\n")
    print(f"  {'p(attack)':>10} | " + "".join(f"{n:>14}" for n in CATALOGUE
                                              if n in ("monitor", "rate-limit",
                                                       "filter", "block-source",
                                                       "isolate")))
    for p in (0.05, 0.30, 0.60, 0.90, 0.99):
        plan = planner.plan(p, sev)
        cells = "".join(
            f"{plan.breakdown[n][2]:>14.3f}"
            for n in ("monitor", "rate-limit", "filter", "block-source", "isolate")
        )
        print(f"  {p:>10.2f} | {cells}   -> {plan.action}")
    print("\n  As confidence rises the optimal action escalates on its own.")
    print("  Nothing here is a hand-written threshold.")

    # ------------------------------------------------------------------
    banner("RUNNING THE ATTACK")
    sim = Simulation(pool, det, mode="arcev", n_stations=n_stations, seed=0)
    res = sim.run(scen.single(attack, duration_s=14.0))

    target = "CS-1"
    o = res.outcomes[target]
    rows = [r for r in res.timeline if r["station"] == target]
    dt = res.dt

    marks = {
        o.attack_start_tick: "<-- ATTACK LAUNCHED",
        o.detected_tick: "<-- DETECTED",
        o.responded_tick: "<-- RESPONSE APPLIED",
        o.contained_tick: "<-- CONTAINMENT VERIFIED",
    }

    print(f"  {'time':>7}{'attack pps':>12}{'served':>9}{'kW':>7}  "
          f"{'state':<9}{'countermeasure':<26}")
    rule("-")
    for r in rows:
        interesting = (
            r["tick"] in marks
            or r["tick"] % 10 == 0
            and r["eff_attack_pps"] > 0
        )
        if not interesting:
            continue
        mark = marks.get(r["tick"], "")
        print(f"  {r['t']:>6.2f}s{r['eff_attack_pps']:>12.0f}"
              f"{r['legit_pps']:>9.0f}{r['power_kw']:>7.1f}  "
              f"{r['state']:<9}{r['mitigation'] or '-':<26}{mark}")

    # ------------------------------------------------------------------
    banner("WHAT THE AGENTS DECIDED")
    for tick, action in o.actions:
        print(f"  t={tick * dt:5.2f}s   applied: {action}")
    for rec in sim.csms.audit.records:
        if rec.event == "response" and rec.detail.get("downgraded"):
            print(f"  t={rec.tick * dt:5.2f}s   SAFETY OVERRIDE: "
                  f"{rec.detail['original']} -> {rec.detail['action']}")
            print(f"              reason: {rec.detail['reason']}")

    # ------------------------------------------------------------------
    banner("RESULT")
    ms = [m for m in episode_metrics(res, CFG.sim.containment_deadline_s)
          if m.station == target]
    if not ms:
        print("  station was not attacked in this run")
        return
    m = ms[0]

    print(f"  attack                    : {m.attack_type}")
    print(f"  detected                  : {'yes' if m.detected else 'no'}"
          f"   (named correctly: {'yes' if m.correct_label else 'no'})")
    print(f"  contained                 : {'yes' if m.contained else 'no'}")
    print()
    print(f"  time to detect   (MTTD)   : "
          f"{m.mttd_s * 1000:.0f} ms" if m.mttd_s is not None else "  not detected")
    print(f"  time to contain  (MTTR)   : "
          f"{m.mttr_s * 1000:.0f} ms" if m.mttr_s is not None else "  not contained")
    print(f"  total launch -> contained : "
          f"{m.total_s * 1000:.0f} ms" if m.total_s is not None else "")
    print(f"  deadline ({CFG.sim.containment_deadline_s:.0f} s) met       : "
          f"{'YES' if m.met_deadline else 'NO'}")
    print()
    print(f"  station survived          : {'no' if m.went_offline else 'yes'}")
    print(f"  unsafe session cuts       : {m.unsafe_interruptions}")
    print(f"  energy delivered          : {m.energy_delivered_kwh:.3f} kWh")
    print(f"  energy lost               : {m.energy_lost_kwh:.3f} kWh")
    print(f"  attack exposure           : {m.attack_exposure_s:.2f} attack-seconds")
    print()
    print(f"  audit log tamper-evident  : {'verified' if res.audit_ok else 'FAILED'}"
          f"  ({len(sim.csms.audit.records)} records)")

    lat = res.detection_latencies_ms
    if lat:
        print(f"  detector latency          : {sum(lat) / len(lat):.2f} ms mean "
              f"({len(lat)} inferences)")
    rule()


if __name__ == "__main__":
    main()
