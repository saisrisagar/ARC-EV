"""Figure generation for the ARC-EV paper."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from . import config  # noqa: E402

PALETTE = {
    "none": "#9aa0a6",
    "paper": "#e8710a",
    "static": "#1a73e8",
    "arcev": "#137333",
    "no-anticipate": "#a142f4",
    "no-safety": "#c5221f",
}
LABELS = {
    "none": "No defence",
    "paper": "Base paper (LOF + OD, detect only)",
    "static": "Static rule",
    "arcev": "ARC-EV",
    "no-anticipate": "ARC-EV w/o anticipation",
    "no-safety": "ARC-EV w/o safety",
}


def _series(result, station: str, key: str):
    rows = [r for r in result.timeline if r["station"] == station]
    return np.array([r["t"] for r in rows]), np.array(
        [r[key] if r[key] is not None else np.nan for r in rows], dtype=float
    )


# --------------------------------------------------------------------------
def fig_containment(results: dict, station: str, out: Path) -> Path:
    """Attack traffic over time under each defence -- the headline figure."""
    fig, ax = plt.subplots(figsize=(10, 5.2))

    for mode, res in results.items():
        t, y = _series(res, station, "eff_attack_pps")
        ax.plot(t, y, label=LABELS.get(mode, mode),
                color=PALETTE.get(mode, "#555"), lw=2.0)

    ref = results.get("arcev") or next(iter(results.values()))
    o = ref.outcomes[station]
    dt = ref.dt
    for tick, name, colour, style in [
        (o.attack_start_tick, "attack launched", "#5f6368", ":"),
        (o.detected_tick, "ARC-EV detects", "#137333", "--"),
        (o.contained_tick, "ARC-EV contains", "#137333", "-."),
    ]:
        if tick is None:
            continue
        ax.axvline(tick * dt, color=colour, ls=style, lw=1.4, alpha=0.9)
        ax.annotate(
            name, xy=(tick * dt, ax.get_ylim()[1]), xytext=(4, -12),
            textcoords="offset points", fontsize=8, color=colour, rotation=90,
            va="top",
        )

    ax.set_xlabel("time (s)")
    ax.set_ylabel("attack traffic reaching the station (packets/s)")
    ax.set_title(f"Attack traffic at {station} under each defence")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def fig_opinions(results: dict, out: Path) -> Path:
    """Per-station health opinions -- the analogue of the base paper's Fig. 4."""
    modes = [m for m in ("paper", "arcev") if m in results]
    fig, axes = plt.subplots(1, len(modes), figsize=(11, 4.2), sharey=True)
    if len(modes) == 1:
        axes = [axes]

    for ax, mode in zip(axes, modes):
        res = results[mode]
        stations = sorted({r["station"] for r in res.timeline})
        for sid in stations:
            t, y = _series(res, sid, "opinion")
            ax.plot(t, y, lw=1.8, label=sid)
        gt = [row["tick"] * res.dt for row in res.csms_timeline]
        gg = [row["global"] for row in res.csms_timeline]
        ax.plot(gt, gg, lw=2.4, color="k", ls="--", label="global")
        ax.set_title(LABELS.get(mode, mode), fontsize=10)
        ax.set_xlabel("time (s)")
        ax.grid(alpha=0.25)
        ax.set_ylim(-0.05, 1.08)

    axes[0].set_ylabel("health opinion")
    axes[-1].legend(frameon=False, fontsize=8, loc="lower left")
    fig.suptitle("Station health opinions during a cascading denial of service")
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def fig_timing(by_type: dict, out: Path) -> Path:
    """Mean detection and containment latency per attack class."""
    types = [k for k, v in by_type.items() if v["mttd_s"]["n"] > 0]
    types.sort(key=lambda k: by_type[k]["total_s"]["mean"] or 0)

    mttd = [(by_type[k]["mttd_s"]["mean"] or 0) * 1000 for k in types]
    tot = [(by_type[k]["total_s"]["mean"] or 0) * 1000 for k in types]
    mttr = [max(0.0, a - b) for a, b in zip(tot, mttd)]

    y = np.arange(len(types))
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(types) + 2.0))
    ax.barh(y, mttd, color="#1a73e8", label="detection (MTTD)")
    ax.barh(y, mttr, left=mttd, color="#137333", label="response + containment")
    ax.axvline(
        config.DEFAULT.sim.containment_deadline_s * 1000,
        color="#c5221f", ls="--", lw=1.6,
        label=f"deadline ({config.DEFAULT.sim.containment_deadline_s:.0f} s)",
    )
    ax.set_yticks(y, types, fontsize=9)
    ax.set_xlabel("time from attack launch (ms)")
    ax.set_title("ARC-EV time to detect and contain, by attack class")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def fig_mode_comparison(summary: dict, out: Path) -> Path:
    """Containment, exposure, energy loss and safety across defences."""
    modes = list(summary)
    metrics = [
        ("containment_rate", "attacks contained (%)", 100.0),
        ("exposure", "attack exposure (s)", 1.0),
        ("energy_lost", "energy not delivered (kWh)", 1.0),
        ("unsafe", "unsafe session interruptions", 1.0),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(15, 4.0))
    for ax, (key, title, scale) in zip(axes, metrics):
        vals = [summary[m].get(key, 0) * scale for m in modes]
        ax.bar(
            range(len(modes)), vals,
            color=[PALETTE.get(m, "#555") for m in modes],
        )
        ax.set_xticks(range(len(modes)),
                      [LABELS.get(m, m).replace(" ", "\n") for m in modes],
                      fontsize=7.5)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", alpha=0.25)
        for i, v in enumerate(vals):
            ax.text(i, v, f"{v:.2f}" if v < 100 else f"{v:.0f}",
                    ha="center", va="bottom", fontsize=8)

    fig.suptitle("Defence comparison on identical attack scenarios")
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def fig_zero_day(rows: list[dict], out: Path) -> Path:
    """Detection of attack classes the classifier was never trained on."""
    names = [r["held_out"] for r in rows]
    arc = [r["arcev_flag_rate"] * 100 for r in rows]
    base = [r["softmax_flag_rate"] * 100 for r in rows]

    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(max(8, 0.7 * len(names)), 4.6))
    ax.bar(x - 0.2, base, 0.4, label="supervised classifier alone", color="#9aa0a6")
    ax.bar(x + 0.2, arc, 0.4, label="ARC-EV (conformal + novelty)", color="#137333")
    ax.set_xticks(x, names, rotation=40, ha="right", fontsize=8)
    ax.set_ylabel("held-out attack windows flagged as attack (%)")
    ax.set_title("Zero-day detection: attack classes removed from training")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def fig_scalability(rows: list[dict], out: Path) -> Path:
    """Latency and containment as the charging network grows."""
    n = [r["n_stations"] for r in rows]
    fig, ax1 = plt.subplots(figsize=(8, 4.4))
    ax1.plot(n, [r["mttd_ms"] for r in rows], "o-", color="#1a73e8", label="MTTD")
    ax1.plot(n, [r["total_ms"] for r in rows], "s-", color="#137333",
             label="time to containment")
    ax1.set_xlabel("stations in the charging network")
    ax1.set_ylabel("time (ms)")
    ax1.grid(alpha=0.25)

    ax2 = ax1.twinx()
    ax2.plot(n, [r["containment_rate"] * 100 for r in rows], "^--",
             color="#e8710a", label="containment rate")
    ax2.set_ylabel("containment rate (%)")
    ax2.set_ylim(0, 105)

    lines = ax1.get_lines() + ax2.get_lines()
    ax1.legend(lines, [l.get_label() for l in lines], frameon=False, fontsize=9)
    ax1.set_title("ARC-EV scalability")
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out

def fig_confusion(cm, classes, accuracy: float, out: Path) -> Path:
    """Confusion matrix over the canonical classes.

    Row-normalised, because the class counts differ by two orders of
    magnitude (921 benign against 12 os-scan).  A raw-count matrix would be
    a single bright benign cell and fifteen invisible ones; normalising by
    row makes per-class recall readable, which is the quantity that actually
    matters operationally.  Raw counts are printed inside each cell.
    """
    cm = np.asarray(cm, dtype=float)
    row = cm.sum(axis=1, keepdims=True)
    norm = np.divide(cm, np.clip(row, 1, None))

    n = len(classes)
    fig, ax = plt.subplots(figsize=(max(8.0, 0.62 * n), max(6.6, 0.55 * n)))
    im = ax.imshow(norm, cmap="Greens", vmin=0, vmax=1)

    ax.set_xticks(np.arange(n), classes, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(np.arange(n), classes, fontsize=8)
    ax.set_xlabel("Predicted class", fontsize=10.5)
    ax.set_ylabel("Actual class", fontsize=10.5)
    ax.set_title(
        f"ARC-EV attack classification - confusion matrix\n"
        f"{n} canonical classes, accuracy {accuracy * 100:.2f}%",
        fontsize=12, pad=14,
    )

    for i in range(n):
        for j in range(n):
            c = int(cm[i, j])
            if c == 0:
                continue
            ax.text(j, i, str(c), ha="center", va="center", fontsize=7.5,
                    color="white" if norm[i, j] > 0.55 else "#1a1a1a",
                    weight="bold" if i == j else "normal")

    ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.1)
    ax.tick_params(which="minor", length=0)

    cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
    cb.set_label("fraction of that class (row-normalised)", fontsize=9)

    fig.tight_layout()
    fig.savefig(out, dpi=170)
    plt.close(fig)
    return out
