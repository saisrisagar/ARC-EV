# ARC-EV

**Anticipatory, Risk-aware Containment for EV charging infrastructure.**

A closed-loop cyber-defense framework for EVSE / OCPP charging networks. It does
not stop at detecting that a charging station is unhealthy: it names the attack,
chooses a response by minimising expected damage, checks that response against
physical safety constraints, applies it, and verifies containment against a
deadline.

Built as an extension of, and comparison against, C. Alcaraz, J. Lopez and
A. Garcia, *"Situational awareness for trustworthy charging scenarios"*,
International Journal of Critical Infrastructure Protection 53 (2026) 100846.

---

## Quick start

Open a terminal in this folder and run these three commands in order:

```bash
pip install -r requirements.txt
```

```bash
python scripts/prepare_artifacts.py
```

```bash
python scripts/audit_leakage.py
```

```bash
python scripts/run_experiments.py
```

The first installs dependencies (once only). The second builds and evaluates the
detection core (~30 s). The third audits the dataset for leakage (~2 min). The
fourth runs the full experimental evaluation and writes every results table and
figure (~11 minutes).

For a narrated single-attack walkthrough — the one to show on a projector:

```bash
python scripts/demo.py syn-flood
```

---

## Results at a glance

| | Base paper | **ARC-EV** |
|---|---|---|
| Detects an attack | Yes | Yes |
| Says *which* attack | No | **92.83%** |
| **Stops the attack** | **Never** | **100%** |
| Time to detect | 361 ms | **200 ms** |
| **Time to contain** | **Never** | **400-483 ms** |
| **Charging stations lost** | **9 of 9** | **0 of 9** |
| Attack exposure | 8.95 s | **0.52 s** (17.1x lower) |
| Cascade, 3 stations | **all 3 lost** | **0 lost** |
| Zero-day (cryptojacking) | -- | **100%** (vs 20.6%) |
| Protects the charging vehicle | No | **Yes** |

### Architecture

The base paper's chain ends at a dashboard. ARC-EV returns a response to the
station and then verifies it worked.

![Base paper architecture](results/figures/arch_base_paper.png)

![ARC-EV architecture](results/figures/arch_arcev.png)

### Detection

![Confusion matrix](results/figures/fig0_confusion_matrix.png)

16 canonical classes, 92.83% accuracy. Benign 599/599 and cryptojacking 234/234
are perfect; every error is scan-versus-scan, never attack-versus-benign.

### Containment

![Attack traffic under each defence](results/figures/fig1_containment.png)

The base paper's line never comes down, because it only detects.

### Cascade prevention

![Cascade](results/figures/fig2_cascade_opinions.png)

The base paper's own second experimental case: it loses all three stations,
ARC-EV loses none.

### Zero-day detection

![Zero-day](results/figures/fig5_zero_day.png)

With `cryptojacking` removed from training entirely, the supervised model
catches 20.6% of its windows; the conformal + novelty ensemble catches 100%.


---

## What is new here

The base paper detects. It reports no timing, and never responds. ARC-EV closes
the loop, and five things in it are new.

**N1 — Conformal-calibrated detection with a zero-day signal.**
A gradient-boosted classifier's softmax score is not a probability, yet it is
the quantity every prior EVSE defense implicitly trusts when deciding to block
traffic. ARC-EV wraps the classifier in split-conformal prediction, giving a
distribution-free coverage guarantee and, crucially, an *empty prediction set*
when no known class is plausible. That empty set is a principled zero-day
detector whose false-alarm rate is bounded by the miscoverage level `alpha`.

**N2 — Response selection as expected-cost minimisation.**
Rather than mapping a detected class onto a fixed countermeasure, ARC-EV picks
the action minimising expected total cost: probability of attack times damage if
under-mitigated, plus the collateral cost the countermeasure itself inflicts on
a paying customer. The conformal calibration of N1 is what makes this arithmetic
valid; with an overconfident score the same formula would isolate stations on
noise.

**N3 — Safety-constrained response.**
In EV charging the defense can itself cause physical harm: disconnecting a
station delivering 50 kW strands a customer and stresses the vehicle's charging
electronics. A safety agent sits downstream of the planner with authority to
downgrade actions, and every downgrade is recorded. No prior EVSE security work
models the cost of its own response.

**N4 — Anticipatory cascade prevention.**
The base paper's second experimental case watches a denial of service on CS-1
drag CS-2 down with it. ARC-EV treats a sharp, sustained collapse in one
station's health opinion as evidence that its neighbourhood is next, and
pre-hardens those neighbours before traffic arrives. Pre-emptive countermeasures
carry a bounded lifetime, so being wrong is cheap.

**N5 — Time-bounded containment.**
Containment is defined physically and must be earned: surviving attack traffic
has to fall below a fraction of the attacker's own peak and stay there. MTTD,
MTTR, time-to-containment, deadline compliance and damage integrals are all
reported.

---

## The scripts

| Script | What it does | Runtime |
|---|---|---|
| `scripts/prepare_artifacts.py` | Builds and evaluates the detection core; writes `artifacts/arc_detector.joblib` | ~30 s |
| `scripts/audit_leakage.py` | Six-check data-integrity and leakage audit | ~2 min |
| `scripts/run_experiments.py` | Runs experiments E1–E8, writes all tables and figures | ~11 min |
| `scripts/demo.py [attack] [stations]` | Narrated single-attack walkthrough | ~5 s |
| `scripts/make_report.py` | Architecture diagrams and a full PDF report | ~10 s |

`prepare_artifacts.py` must be run before the others.

---

## Experiments

| # | Experiment | Question it answers |
|---|---|---|
| E1 | Timing | How fast does ARC-EV detect and contain each attack class? |
| E2 | Comparison | ARC-EV vs the base paper vs a static rule vs no defence |
| E3 | Cascade | Does anticipation break the base paper's EC-2 cascade? |
| E4 | Zero-day | Are attacks removed from training entirely still caught? |
| E5 | Ablations | What does each of N2, N3, N4 actually contribute? |
| E6 | Scalability | Does the closed loop hold from 3 to 20 stations? |
| E7 | Adaptive | Does it still work against an attacker that retreats? |
| E8 | Safety | What does the safety layer prevent once the cost policy favours isolation? |

Results are written to `results/tables/experiments.json`, figures to
`results/figures/`, and the full console log to `results/run.log`.

---

## Reading the results

Two conventions matter when interpreting the tables.

**Attacks are segmented by whether they can overload the station.** A port scan
at 900 packets/s against a 2500 packets/s station cannot degrade charging, so
there is nothing to "contain" and blocking it would cost the customer service
for no benefit. Pooling scans with floods hides both results. The `cont%` column
therefore reports containment of *service-affecting* attacks, and a separate
`waste` column reports legitimate requests sacrificed defending against harmless
ones — which is where the risk planner earns its keep against a static rule.

**Station death is not containment.** When a controller is knocked offline the
attack has fully succeeded; the simulator keeps attack traffic at full intensity
and the recovery agent refuses to credit containment. Any framework that lets
traffic go to zero when a station dies will report the attacker's total victory
as a defensive win.

---

## Project layout

```
arcev/
  config.py       every tunable parameter in one place
  labels.py       label canonicalisation, attack families, severity model
  data.py         dataset loading and splitting
  detect/
    conformal.py  split-conformal prediction                    (N1)
    novelty.py    benign-only novelty detection                 (N1)
    detector.py   the fused benign / known / unknown decision
  response.py     countermeasure catalogue and install dynamics (N2, N3)
  station.py      station physics, traffic, charging, host health
  bus.py          message bus standing in for MQTT
  csms.py         backend collector, consensus, hash-chained audit log
  opinion.py      Opinion Dynamics + cascade prediction         (N4)
  agents.py       the six defence agents
  attacks.py      attack scenarios
  engine.py       the discrete-time simulation loop             (N5)
  metrics.py      MTTD / MTTR / containment / damage            (N5)
  plots.py        figure generation
scripts/
  prepare_artifacts.py
  audit_leakage.py
  run_experiments.py
  demo.py
```

---

## Requirements

Python 3.10 or newer; dependencies in `requirements.txt`, all from PyPI.

---

## Data leakage: audited, not assumed

The supplied classifier scores exactly 1.000 precision *and* recall on both
`benign` (599 windows) and `cryptojacking` (234). Perfect separation of two
large classes is the first thing a reviewer challenges, so
`scripts/audit_leakage.py` tests it directly. All six checks pass:

| Check | Result |
|---|---|
| Exact duplicate rows | **0** — a random split cannot place identical vectors on both sides |
| Near-duplicate structure | none pervasive |
| Identifier-like features | none — the 10 most informative features retain 69–92% of their predictive power under coarse binning, so they are physical measurements, not identifiers |
| Degenerate features | 14 constant of 285, normal |
| Honest re-training | a fresh model trained *only* on this pool reaches 90.18% (5-fold CV 90.32 ± 1.39) **and still gets 100% recall on `benign` and `cryptojacking`** |
| Label-shuffle control | randomised labels collapse to **51.3%** against a 54.4% majority-class rate |

The last two settle it. A model that never saw the pretrained model's training
data reproduces the perfect scores, so those classes really are separable; and
shuffling the labels destroys performance completely, so the features carry no
structural label information.

**Why benign separates perfectly:** feature 169 is exactly 0 for benign traffic
and of order 10^9–10^10 for every attack class, and features 59/60 differ
between benign and attack by four orders of magnitude. Benign EVSE traffic is
periodic OCPP heartbeats seconds apart; attack traffic is packet floods
microseconds apart. The separation is physical, and it is why the 100% attack
recall figure is defensible.

---

## Known limitations

Stated plainly, because they affect how the results should be read.

1. **The zero-day experiment retrains on the available pool only.** With 1694
   windows the retrained classifiers are weaker than the supplied one, so E4
   measures the *relative* benefit of the novelty channel rather than absolute
   zero-day performance.

2. **The physical layer is simulated.** Network-flow features are replayed from
   real measurements, but traffic dynamics, charging power and controller
   failure are modelled. Parameters are in `config.py` and are the obvious
   target for validation against a hardware testbed.

3. **Train/test overlap cannot be tested directly.** The original training set
   is not included here, so the audit above tests every leakage route that is
   checkable from the evaluation pool alone. Obtaining the training set would
   allow a direct overlap test.
