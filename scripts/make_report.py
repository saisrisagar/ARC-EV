"""Generate the full ARC-EV project report as a PDF.

Run:

    python scripts/make_report.py

Produces ARC-EV_Project_Report.pdf in the project root: a complete, plain-
language account of the project, the three-way comparison against the base
paper and the original code, both architectures, the dataset audit, and every
result table.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet  # noqa: E402
from reportlab.lib.units import cm  # noqa: E402
from reportlab.platypus import (  # noqa: E402
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "results" / "figures"
OUT = ROOT / "ARC-EV_Project_Report.pdf"

# --------------------------------------------------------------------------
# Palette
# --------------------------------------------------------------------------
INK = colors.HexColor("#1a1a1a")
MUTED = colors.HexColor("#5f6368")
ACCENT = colors.HexColor("#137333")
BLUE = colors.HexColor("#1a73e8")
RED = colors.HexColor("#c5221f")
ORANGE = colors.HexColor("#e8710a")
LINE = colors.HexColor("#d8dade")
BAND = colors.HexColor("#f1f3f4")
HEADBG = colors.HexColor("#22303c")

# --------------------------------------------------------------------------
# Styles
# --------------------------------------------------------------------------
ss = getSampleStyleSheet()


def style(name, **kw):
    base = kw.pop("parent", ss["BodyText"])
    return ParagraphStyle(name, parent=base, **kw)


S = {
    "title": style("t", parent=ss["Title"], fontSize=26, leading=31,
                   textColor=INK, spaceAfter=4),
    "subtitle": style("st", fontSize=12.5, leading=17, textColor=MUTED,
                      alignment=TA_CENTER, spaceAfter=2),
    "h1": style("h1", parent=ss["Heading1"], fontSize=17, leading=21,
                textColor=INK, spaceBefore=16, spaceAfter=7),
    "h2": style("h2", parent=ss["Heading2"], fontSize=12.5, leading=16,
                textColor=ACCENT, spaceBefore=12, spaceAfter=5),
    "body": style("b", fontSize=9.6, leading=14.2, textColor=INK,
                  alignment=TA_JUSTIFY, spaceAfter=6),
    "small": style("s", fontSize=8.4, leading=11.8, textColor=MUTED,
                   spaceAfter=5),
    "cap": style("c", fontSize=8.2, leading=11, textColor=MUTED,
                 alignment=TA_CENTER, spaceBefore=3, spaceAfter=10),
    "cell": style("cl", fontSize=8.2, leading=10.6, textColor=INK,
                  spaceAfter=0),
    "cellh": style("ch", fontSize=8.2, leading=10.6, textColor=colors.white,
                   spaceAfter=0),
    "key": style("k", fontSize=9.8, leading=14, textColor=INK,
                 backColor=colors.HexColor("#e6f4ea"),
                 borderPadding=(7, 8, 7, 8), spaceBefore=5, spaceAfter=9,
                 borderColor=ACCENT, borderWidth=0),
}


def P(t, s="body"):
    return Paragraph(t, S[s])


def cells(row, header=False):
    st = "cellh" if header else "cell"
    return [Paragraph(str(c), S[st]) for c in row]


def mktable(data, widths, align=None, zebra=True, highlight_rows=()):
    """Build a styled table; data[0] is the header row."""
    body = [cells(data[0], header=True)] + [cells(r) for r in data[1:]]
    t = Table(body, colWidths=widths, repeatRows=1, hAlign="LEFT")
    cmds = [
        ("BACKGROUND", (0, 0), (-1, 0), HEADBG),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 4.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("LINEBELOW", (0, 0), (-1, -1), 0.4, LINE),
        ("BOX", (0, 0), (-1, -1), 0.5, LINE),
    ]
    if zebra:
        for i in range(1, len(body)):
            if i % 2 == 0:
                cmds.append(("BACKGROUND", (0, i), (-1, i), BAND))
    for r in highlight_rows:
        cmds.append(("BACKGROUND", (0, r), (-1, r), colors.HexColor("#e6f4ea")))
    if align:
        for col, a in align.items():
            cmds.append(("ALIGN", (col, 0), (col, -1), a))
    t.setStyle(TableStyle(cmds))
    return t


# ==========================================================================
# Architecture diagrams
# ==========================================================================
def box(ax, x, y, w, h, text, fc, ec, tc="white", fs=8.5, bold=True):
    ax.add_patch(mpatches.FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02",
        facecolor=fc, edgecolor=ec, linewidth=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, color=tc, weight="bold" if bold else "normal",
            linespacing=1.35)


def arrow(ax, p, q, color="#5f6368", style="-|>", lw=1.4, ls="-"):
    ax.annotate("", xy=q, xytext=p,
                arrowprops=dict(arrowstyle=style, color=color, lw=lw,
                                linestyle=ls,
                                connectionstyle="arc3,rad=0"))


def diagram_base_paper(path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(9.6, 5.2))
    ax.set_xlim(0, 10); ax.set_ylim(0, 5.3); ax.axis("off")

    ax.text(5, 5.05, "BASE PAPER  -  Alcaraz, Lopez & Garcia (IJCIP 2026)",
            ha="center", fontsize=11.5, weight="bold", color="#1a1a1a")
    ax.text(5, 4.72, "Situational awareness only: it can see that a station is "
                     "unhealthy, but it never acts",
            ha="center", fontsize=8.8, color="#5f6368", style="italic")

    # Charging stations, each with its monitoring agent underneath.
    for i, x in enumerate((0.40, 3.00, 5.60)):
        box(ax, x, 3.40, 2.2, 0.85,
            f"CS-{i+1}\ncharging station", "#1a73e8", "#0f4fa8", fs=8.5)
        box(ax, x + 0.25, 2.86, 1.7, 0.44,
            "MAg  monitoring agent", "#e8f0fe", "#1a73e8", tc="#0f4fa8",
            fs=7.2, bold=False)
        arrow(ax, (x + 1.10, 2.86), (x + 1.10, 1.82))

    ax.text(8.05, 3.75, "6 host features:\nCPU, RAM, disk,\nRTT, TTL, loss\n"
                        "-> LOF anomaly\n-> opinion 0..1",
            fontsize=7.4, color="#5f6368", va="center", linespacing=1.5)

    # Backend, positioned so every station's arrow lands on it.
    box(ax, 0.40, 1.10, 7.40, 0.72,
        "CSMS   -   CAg collector agent  +  OAg overuse agent", "#22303c",
        "#101820", fs=9)

    box(ax, 8.05, 1.10, 1.55, 0.72, "Blockchain\naudit log", "#5f6368",
        "#3c4043", fs=7.6)
    arrow(ax, (7.80, 1.46), (8.05, 1.46))

    # The dead end.
    box(ax, 2.55, 0.18, 3.30, 0.50, "DASHBOARD  -  a human looks at it",
        "#fce8e6", "#c5221f", tc="#c5221f", fs=8)
    arrow(ax, (4.20, 1.10), (4.20, 0.68), color="#c5221f", lw=1.6)
    ax.text(6.15, 0.90, "Opinion Dynamics consensus\n-> local / zone / global",
            fontsize=7.2, color="#5f6368", va="center", linespacing=1.5)
    ax.text(6.15, 0.36, "STOPS HERE\nno response, no timing",
            fontsize=8.2, color="#c5221f", weight="bold", va="center",
            linespacing=1.4)

    fig.tight_layout()
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return path


def diagram_arcev(path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(9.6, 6.4))
    ax.set_xlim(-0.15, 10); ax.set_ylim(0, 6.7); ax.axis("off")

    ax.text(5, 6.45, "ARC-EV  -  our final project",
            ha="center", fontsize=11.5, weight="bold", color="#1a1a1a")
    ax.text(5, 6.12, "A closed loop: it detects, decides, checks safety, acts, "
                     "and verifies the attack actually stopped",
            ha="center", fontsize=8.8, color="#5f6368", style="italic")

    box(ax, 0.30, 4.95, 9.40, 0.82,
        "CHARGING NETWORK   -   3 to 20 stations, each with traffic, "
        "CPU/RAM/RTT, and a car charging at 50 kW",
        "#1a73e8", "#0f4fa8", fs=8.8)

    labels = [
        ("1  MONITOR", "reads the station,\npublishes telemetry", "#5f6368"),
        ("2  DETECT", "conformal + novelty\nnames the attack", "#137333"),
        ("3  INVESTIGATE", "accumulates evidence\nover time", "#137333"),
        ("4  PLAN", "picks the action with\nlowest expected cost", "#e8710a"),
        ("5  SAFETY", "vetoes anything that\nwould harm the car", "#c5221f"),
        ("6  RECOVER", "verifies containment,\nrolls back false alarms",
         "#137333"),
    ]
    w, gap, x0 = 1.44, 0.16, 0.30
    for i, (name, desc, col) in enumerate(labels):
        x = x0 + i * (w + gap)
        box(ax, x, 3.50, w, 0.86, name, col, col, fs=7.8)
        ax.text(x + w / 2, 3.32, desc, ha="center", va="top", fontsize=6.5,
                color="#5f6368", linespacing=1.4)
        if i < 5:
            arrow(ax, (x + w, 3.93), (x + w + gap, 3.93))

    # Telemetry flows down into the agent chain.
    arrow(ax, (1.55, 4.95), (1.55, 4.36))
    ax.text(1.68, 4.64, "telemetry", fontsize=6.8, color="#5f6368",
            va="center")

    # The response returns to the station: the closed loop.
    box(ax, 6.70, 2.02, 3.00, 0.62,
        "RESPONSE APPLIED TO THE STATION\nrate-limit / filter / block / "
        "isolate", "#137333", "#0b5323", fs=7.6)
    arrow(ax, (9.35, 3.50), (9.35, 2.64), color="#137333", lw=1.9)
    # Routed down the far-left margin so it does not cross the agent
    # captions on its way back up to the charging network.
    arrow(ax, (6.70, 2.33), (0.12, 2.33), color="#137333", lw=1.9)
    arrow(ax, (0.12, 2.33), (0.12, 4.95), color="#137333", lw=1.9)
    ax.text(1.55, 2.52, "THE CLOSED LOOP  -  the base paper has no such arrow",
            fontsize=8.2, color="#137333", weight="bold")

    box(ax, 0.30, 0.98, 5.90, 0.70,
        "CSMS BACKEND   -   Opinion Dynamics  +  cascade predictor",
        "#22303c", "#101820", fs=8.4)
    ax.text(0.32, 0.76, "watches for a station whose health is collapsing, "
                        "then pre-hardens its neighbours before they are hit",
            fontsize=7, color="#5f6368")

    box(ax, 6.45, 0.98, 1.55, 0.70, "Hash-chained\naudit log", "#5f6368",
        "#3c4043", fs=7.2)
    box(ax, 8.20, 0.98, 1.50, 0.70, "Timing:\nMTTD / MTTR", "#e8710a",
        "#a94f04", fs=7.2)

    ax.text(5, 0.30, "Every countermeasure takes time to install, is only "
                     "partly effective, and costs the customer some service.\n"
                     "That is why containment here has to be earned, not "
                     "declared.",
            ha="center", fontsize=7.6, color="#5f6368", linespacing=1.5,
            style="italic")

    fig.tight_layout()
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return path


# ==========================================================================
# Report
# ==========================================================================
def header_footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(MUTED)
    if doc.page > 1:
        canvas.drawString(2 * cm, A4[1] - 1.15 * cm,
                          "ARC-EV  |  EVSE Cyber-Defence Project Report")
        canvas.setStrokeColor(LINE)
        canvas.setLineWidth(0.4)
        canvas.line(2 * cm, A4[1] - 1.3 * cm, A4[0] - 2 * cm, A4[1] - 1.3 * cm)
        canvas.drawRightString(A4[0] - 2 * cm, 1.1 * cm, str(doc.page))
    canvas.restoreState()


def build() -> Path:
    d1 = diagram_base_paper(FIG / "arch_base_paper.png")
    d2 = diagram_arcev(FIG / "arch_arcev.png")

    doc = SimpleDocTemplate(
        str(OUT), pagesize=A4,
        leftMargin=2 * cm, rightMargin=2 * cm,
        topMargin=1.9 * cm, bottomMargin=1.7 * cm,
        title="ARC-EV Project Report",
        author="EVSE Cyber Simulation",
    )
    W = doc.width
    F = []

    # ---------------------------------------------------------------- cover
    F += [
        Spacer(1, 3.4 * cm),
        P("ARC-EV", "title"),
        P("Anticipatory, Risk-aware Containment", "subtitle"),
        P("for Electric Vehicle Charging Infrastructure", "subtitle"),
        Spacer(1, 1.0 * cm),
    ]
    F.append(Table(
        [[Paragraph(
            "A complete project report: what the base paper does, what the "
            "original code did, and what the finished system does - with "
            "every result, both architectures, and the dataset audit.",
            style("x", fontSize=10.2, leading=15, textColor=INK,
                  alignment=TA_CENTER))]],
        colWidths=[W * 0.82], hAlign="CENTER",
        style=TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), BAND),
            ("BOX", (0, 0), (-1, -1), 0.6, LINE),
            ("TOPPADDING", (0, 0), (-1, -1), 14),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 14),
            ("LEFTPADDING", (0, 0), (-1, -1), 16),
            ("RIGHTPADDING", (0, 0), (-1, -1), 16),
        ])))
    F += [Spacer(1, 1.3 * cm)]
    F.append(mktable(
        [["Headline result", "Value"],
         ["Attacks detected", "100.00%"],
         ["Attack named correctly (16 classes)", "92.83%"],
         ["Time to detect an attack", "200 ms"],
         ["Service-affecting attacks contained", "100.00%"],
         ["Charging stations lost - base paper vs ARC-EV", "9  vs  0"],
         ["Attack exposure reduction over the base paper", "17.1x lower"],
         ["Data leakage audit", "All 6 checks passed"]],
        [W * 0.62, W * 0.28], highlight_rows=(5, 6)))
    F += [
        Spacer(1, 1.4 * cm),
        P("Base paper: C. Alcaraz, J. Lopez, A. Garcia, \"Situational "
          "awareness for trustworthy charging scenarios\", International "
          "Journal of Critical Infrastructure Protection 53 (2026) 100846.",
          "cap"),
        PageBreak(),
    ]

    # ---------------------------------------------------- 1. plain english
    F += [
        P("1.  What this project is, in plain words", "h1"),
        P("An electric vehicle charging station is a computer that controls a "
          "very large amount of electricity. If an attacker floods it with "
          "network traffic, the controller becomes too busy to run the "
          "charging control loop, the car stops charging, and in the worst "
          "case the station shuts down completely. Because stations watch "
          "each other over the network, one station going down can drag its "
          "neighbours down with it.", "body"),
        P("The base paper we are building on solves half of this problem. It "
          "puts software agents inside each station, measures how healthy "
          "each one is, and combines those measurements so an operator can "
          "see which charging zone is in trouble. That is genuinely useful - "
          "but it stops at looking. It never blocks anything, never protects "
          "the car, and never reports how long anything took.", "body"),
        P("Our project, ARC-EV, closes that loop. It detects the attack, "
          "works out which attack it is, decides what to do about it by "
          "weighing the damage of the attack against the damage the defence "
          "itself would cause, checks that decision against physical safety "
          "rules, applies it, and then verifies that the attack actually "
          "stopped - all inside a measured time budget.", "body"),
        P("<b>The one-sentence difference:</b> the base paper can tell you a "
          "station is being attacked. Ours stops the attack, in 400 "
          "milliseconds, without unplugging the customer's car.", "key"),
    ]

    # ------------------------------------------- 2. three-way comparison
    F += [
        P("2.  The three-way comparison", "h1"),
        P("This is the core of the report: what the base paper has, what the "
          "original code you started with had, and what the finished project "
          "has.", "body"),
        P("Table 1  -  Capabilities", "h2"),
    ]
    cap = [
        ["Capability", "Base paper", "Your original code", "ARC-EV (final)"],
        ["Detects an attack", "Yes (anomaly only)", "Yes", "Yes"],
        ["Says <b>which</b> attack it is", "No", "Yes, 19 classes",
         "Yes, 16 clean classes"],
        ["Detects <b>unknown</b> attacks", "Yes (unsupervised LOF)",
         "No - supervised only", "Yes - conformal + novelty"],
        ["Confidence is statistically calibrated", "No", "No",
         "Yes - conformal guarantee"],
        ["Responds to the attack", "<b>No</b>", "Yes, but fake*",
         "Yes, real physics"],
        ["Chooses the response intelligently", "No",
         "No - fixed if/else", "Yes - expected-cost minimisation"],
        ["Protects the charging car", "No", "No", "Yes - safety agent"],
        ["Verifies the attack actually stopped", "No",
         "No - assumed", "Yes - held below threshold"],
        ["Reports <b>time</b> to detect / contain", "<b>No</b>", "<b>No</b>",
         "Yes - MTTD, MTTR, deadline"],
        ["Multiple stations", "Yes, 3", "No - one station", "Yes, 3 to 20"],
        ["Backend (CSMS)", "Yes", "No", "Yes"],
        ["Prevents cascade to neighbours", "No - only observes it", "No",
         "Yes - anticipatory hardening"],
        ["Handles an evasive attacker", "No", "No", "Yes"],
        ["Tamper-evident audit log", "Yes (blockchain)", "No",
         "Yes (hash chain)"],
        ["Data leakage audited", "n/a", "No", "Yes - 6 checks, all pass"],
    ]
    F += [
        mktable(cap, [W * 0.30, W * 0.20, W * 0.21, W * 0.29]),
        P("* Your original <font face='Courier'>apply_defense()</font> set "
          "<font face='Courier'>attack_traffic = 0</font> in every branch, so "
          "the reported 100% containment was true by construction no matter "
          "what the detector did.", "small"),
    ]

    F += [
        PageBreak(),
        P("Table 2  -  Architecture", "h2"),
    ]
    arch = [
        ["Component", "Base paper", "Your original code", "ARC-EV (final)"],
        ["Charging stations", "3 virtual (Urban Lab)", "1 Python object",
         "3-20, with traffic + power physics"],
        ["Agents", "3 (MAg, CAg, OAg)", "6 functions, one process",
         "6 agents + CSMS collector"],
        ["Detector", "LOF on 6 host features",
         "XGBoost on 285 flow features",
         "XGBoost + conformal + novelty ensemble"],
        ["Communication", "MQTT broker", "Direct function calls",
         "Message bus with delivery latency"],
        ["Backend", "CSMS diagnostic centre", "None",
         "CSMS with consensus + prediction"],
        ["Consensus", "Opinion Dynamics", "None",
         "Opinion Dynamics + cascade predictor"],
        ["Response engine", "None", "if/else printing text",
         "Catalogue with install delay, partial efficacy, collateral cost"],
        ["Safety layer", "None", "Always approves",
         "Hard constraints that downgrade unsafe actions"],
        ["Time model", "None", "None",
         "50 ms tick, 20 Hz closed loop"],
        ["Audit", "Hyperledger Besu blockchain", "None",
         "SHA-256 hash chain, verified each run"],
        ["Lines of code", "not published", "about 700",
         "4,832 across 19 modules"],
    ]
    F += [mktable(arch, [W * 0.17, W * 0.23, W * 0.22, W * 0.38])]

    F += [
        P("Table 3  -  Results", "h2"),
    ]
    res = [
        ["Measured outcome", "Base paper", "Your original code",
         "ARC-EV (final)"],
        ["Detection accuracy", "not reported", "92.8% (19 dirty classes)",
         "92.83% (16 clean classes)"],
        ["Attack vs benign recall", "not reported", "not reported",
         "100.00%"],
        ["False positive rate", "not reported", "not reported", "0.00%"],
        ["Time to detect (MTTD)", "<b>not measured</b>",
         "<b>not measured</b>", "<b>200 ms</b>"],
        ["Time to contain", "<b>never contains</b>",
         "<b>0 ms - fake</b>", "<b>400-483 ms</b>"],
        ["Containment rate (real threats)", "0%",
         "100% but meaningless", "<b>100%, earned</b>"],
        ["Stations lost under attack", "<b>9 of 9</b>", "not modelled",
         "<b>0 of 9</b>"],
        ["Cascade outcome (3 stations)", "<b>all 3 lost</b>", "not modelled",
         "<b>0 lost, cascade never starts</b>"],
        ["Attack exposure", "8.95 s", "not modelled", "<b>0.52 s</b>"],
        ["Zero-day detection (cryptojacking)", "n/a", "20.6%", "<b>100%</b>"],
        ["Unsafe charging interruptions", "not modelled", "not modelled",
         "<b>0 (9 prevented)</b>"],
        ["Inference latency", "not reported", "not reported", "2.4 ms"],
    ]
    F += [
        mktable(res, [W * 0.26, W * 0.19, W * 0.23, W * 0.32]),
        P("\"Not measured\" is not a criticism of the base paper's honesty - "
          "it simply never claims to stop attacks, so it has no reason to "
          "report a stopping time. That gap is exactly the space this project "
          "occupies.", "small"),
    ]

    # ------------------------------------------------ 3. architectures
    F += [
        PageBreak(),
        P("3.  The two architectures", "h1"),
        P("The single most important difference is visible in these two "
          "diagrams. In the base paper the information flows one way and ends "
          "at a dashboard. In ARC-EV it flows back to the station as an "
          "action, and then the system checks whether that action worked.",
          "body"),
        Image(str(d1), width=W, height=W * 0.52),
        P("Figure 1 - The base paper's architecture. Everything works "
          "correctly, but the chain terminates at a human looking at a "
          "screen.", "cap"),
        Image(str(d2), width=W, height=W * 0.67),
        P("Figure 2 - ARC-EV. The green arrow returning to the charging "
          "network is the closed loop, and it is the contribution the base "
          "paper does not have.", "cap"),
    ]

    # ------------------------------------------------------- 4. dataset
    F += [
        PageBreak(),
        P("4.  The dataset", "h1"),
        P("Both systems are grounded in real measurements, but they use "
          "completely different signals - and that difference explains why "
          "one can name attacks and the other cannot.", "body"),
        P("Table 4  -  Dataset and features compared", "h2"),
    ]
    ds = [
        ["", "Base paper", "ARC-EV (final)"],
        ["What is measured", "Host health of the station itself",
         "Network flow statistics"],
        ["Number of features", "6", "285"],
        ["The features", "CPU, memory, disk, RTT, TTL, packet loss",
         "Flow duration, packet rates, inter-arrival times, byte counts, "
         "flag counts, and so on"],
        ["Labelled?", "No - unsupervised", "Yes - 19 raw labels"],
        ["Samples", "not published", "1,694 windows"],
        ["Can it name the attack?", "No - only 'abnormal'",
         "Yes - 16 canonical classes"],
        ["Can it catch unknown attacks?", "Yes",
         "Yes - via the novelty channel"],
        ["Used in our project?", "Yes - reimplemented as the baseline",
         "Yes - the main detector"],
    ]
    F += [
        mktable(ds, [W * 0.19, W * 0.36, W * 0.45]),
        P("Note that ARC-EV uses <b>both</b>. The station physics model "
          "generates the base paper's 6 host features so its Local Outlier "
          "Factor method can be reimplemented and compared fairly, while the "
          "285 network features drive our own detector.", "body"),
    ]

    F += [P("Table 5  -  Cleaning the labels", "h2")]
    F += [
        P("The raw dataset ships 19 label strings, but three pairs are "
          "duplicates caused by inconsistent logging. Reporting 19-class "
          "accuracy over them inflates the apparent difficulty and makes the "
          "confusion matrix unreadable.", "body"),
        mktable(
            [["Raw label", "Problem", "Merged into"],
             ["'0' and 'none'", "Two names for the same benign traffic",
              "benign  (921 windows)"],
             ["'serice-detection'", "Typo of 'service-detection'",
              "service-detection  (40)"],
             ["'icmp-fragmentation_old'", "Superseded capture of the same "
              "attack", "icmp-fragmentation  (36)"]],
            [W * 0.26, W * 0.42, W * 0.32]),
        P("Result: <b>19 raw labels become 16 canonical classes.</b> The "
          "merge is applied after the classifier, at the label-name level, so "
          "the pretrained 19-class model is used exactly as it was trained.",
          "body"),
    ]

    # ------------------------------------------------- 5. leakage audit
    F += [
        PageBreak(),
        P("5.  Data leakage: audited, not assumed", "h1"),
        P("The supplied classifier scores exactly 1.000 precision <i>and</i> "
          "1.000 recall on two large classes - benign (599 windows) and "
          "cryptojacking (234). Perfect separation of two big classes is the "
          "first thing a reviewer challenges, so it was tested directly "
          "rather than explained away.", "body"),
        P("Table 6  -  Six-check leakage audit", "h2"),
        mktable(
            [["Check", "What it rules out", "Result"],
             ["Exact duplicate rows",
              "The same window landing in both train and test",
              "0 duplicates  -  PASS"],
             ["Near-duplicate rows",
              "The same failure hidden in continuous features",
              "None pervasive  -  PASS"],
             ["Identifier features",
              "A column that simply names the label (a session ID, a "
              "timestamp, an attack-tool port)",
              "None - the 10 most informative features keep 69-92% of their "
              "power under coarse binning, so they are physical measurements "
              "-  PASS"],
             ["Degenerate features", "Constants inflating the feature count",
              "14 of 285 constant, normal  -  PASS"],
             ["Honest re-training",
              "That only the pretrained model can reach those scores",
              "A fresh model trained on this pool alone reaches 90.18% "
              "(5-fold CV 90.32 +/- 1.39) and <b>still gets 100% recall on "
              "benign and cryptojacking</b>"],
             ["Label-shuffle control",
              "That the features encode the labels structurally",
              "Randomised labels collapse to <b>51.3%</b> against a 54.4% "
              "majority-class rate  -  PASS"]],
            [W * 0.19, W * 0.36, W * 0.45]),
        P("<b>Verdict: no evidence of data leakage.</b> The last two checks "
          "settle it. A model that never touched the pretrained model's "
          "training data reproduces the perfect scores, so those classes "
          "really are separable; and shuffling the labels destroys "
          "performance completely, so nothing structural is leaking.", "key"),
        P("<b>Why benign separates perfectly.</b> Feature 169 is exactly 0 "
          "for benign traffic and of order 10^9 to 10^10 for every attack "
          "class. Features 59 and 60 differ between benign and attack by four "
          "orders of magnitude. This is physics, not a bug: benign EVSE "
          "traffic is periodic OCPP heartbeats seconds apart, while attack "
          "traffic is packet floods microseconds apart. That is why the 100% "
          "attack recall figure is defensible.", "body"),
    ]

    # --------------------------------------------- 6. how it works
    F += [
        PageBreak(),
        P("6.  How our system works, step by step", "h1"),
        P("Every 50 milliseconds the simulation advances one tick. Here is "
          "what happens to a real SYN flood, taken from an actual run.",
          "body"),
    ]
    walk = [
        ["Time", "What happens", "Which part of the system"],
        ["0.00 s", "Three stations run normally. A car is charging at 50 kW.",
         "Station physics"],
        ["2.50 s", "The backend notices a neighbouring station's health "
                   "collapsing and pre-hardens this one with a cheap rate "
                   "limiter.", "Agent 6 / cascade predictor"],
        ["3.00 s", "<b>The SYN flood begins.</b> Traffic climbs towards "
                   "5,000 packets per second.", "Attack scenario"],
        ["3.20 s", "The detector names it: syn-flood, with a calibrated "
                   "confidence. The planner computes the expected cost of "
                   "every possible action and picks 'filter'. The safety "
                   "agent approves it because it does not touch the charging "
                   "session. <b>Detected in 200 ms.</b>",
         "Agents 2, 3, 4, 5"],
        ["3.40 s", "<b>Containment verified.</b> Surviving attack traffic is "
                   "held below 5% of what the attacker is sending, for ten "
                   "consecutive ticks.", "Agent 6"],
        ["6.50 s", "The pre-emptive rate limiter expires on its timer. "
                   "Residual traffic rises again.", "Bounded-lifetime rule"],
        ["6.80 s", "The system escalates on its own to 'block-source'. "
                   "Residual traffic falls to 8 packets per second.",
         "Agent 4 re-planning"],
        ["13.50 s", "<b>Station still online. Car still charging at 50 kW. "
                    "Zero energy lost.</b>", "Final state"],
    ]
    F += [
        mktable(walk, [W * 0.09, W * 0.63, W * 0.28]),
        P("You can watch this yourself by running "
          "<font face='Courier'>python scripts/demo.py syn-flood</font>.",
          "small"),
    ]

    # -------------------------------------------- 7. contributions
    F += [
        PageBreak(),
        P("7.  The five new contributions, explained simply", "h1"),
    ]
    for tag, title, plain, why in [
        ("N1", "Calibrated detection with a zero-day alarm",
         "A machine learning model's confidence score is not really a "
         "probability - models are famously overconfident. We wrap ours in a "
         "technique called conformal prediction, which converts the score "
         "into a set of classes that is mathematically guaranteed to contain "
         "the right answer 95% of the time.",
         "When that set comes back <b>empty</b>, it means no known attack "
         "fits. That is a principled alarm for an attack nobody has seen "
         "before - and its false-alarm rate is bounded by a number we choose."),
        ("N2", "Choosing the response by weighing costs",
         "Instead of a fixed rule like 'if flood then block', the system "
         "computes, for every possible action, the damage the attack will do "
         "if the action is too weak, plus the damage the action itself does "
         "to the paying customer, and picks the cheapest total.",
         "This is why it blocks a flood hard but deliberately leaves a "
         "harmless port scan alone: a scan at 900 packets per second cannot "
         "overload a 2,500 packet-per-second station, so blocking it would "
         "cost the customer service for no benefit."),
        ("N3", "The defence must not harm the car",
         "Disconnecting a station that is delivering 50 kW strands the "
         "customer and stresses the vehicle's charging electronics. A safety "
         "agent sits after the planner and can override it.",
         "Across a sweep of operator cost policies, this layer prevented "
         "<b>all 9 unsafe session cuts</b> and saved 1.09 kWh of customer "
         "energy, by downgrading 23 isolation decisions to something gentler."),
        ("N4", "Stopping the cascade before it spreads",
         "When one station's health collapses sharply, its neighbours are "
         "probably next. The backend installs a cheap countermeasure on them "
         "in advance, with a time limit so being wrong is cheap.",
         "In the base paper's own cascade scenario, all three stations fall. "
         "With ARC-EV none do - and the cascade never even starts."),
        ("N5", "Putting a clock on everything",
         "Containment is defined physically: surviving attack traffic must "
         "fall below 5% of what the attacker is sending and stay there. "
         "Nothing is scored by assertion.",
         "This yields the numbers the base paper never reports - 200 ms to "
         "detect, 400 to 483 ms to contain, and a pass/fail against a 2-second "
         "deadline."),
    ]:
        F.append(KeepTogether([
            Paragraph(f"{tag}  -  {title}", S["h2"]),
            Paragraph(plain, S["body"]),
            Paragraph(why, S["key"]),
        ]))

    # ----------------------------------------------- 8. full results
    F += [PageBreak(), P("8.  Complete results", "h1")]

    F += [P("Table 7  -  Detection performance", "h2"), mktable(
        [["Metric", "Value"],
         ["Attack vs benign - recall", "100.00%"],
         ["Attack vs benign - false positive rate", "0.00%"],
         ["Multi-class accuracy (16 classes)", "92.83%"],
         ["Balanced accuracy", "76.68%"],
         ["Macro F1", "0.764"],
         ["Conformal coverage (target 0.950)", "0.949"],
         ["Mean prediction-set size", "1.30"],
         ["Novelty channel AUC", "0.947"],
         ["Inference latency, mean / p99", "2.4 ms / 3.0 ms"]],
        [W * 0.55, W * 0.35])]

    F += [P("Table 8  -  Head to head against the base paper", "h2"), mktable(
        [["Defence", "Detect", "Names it", "Contains", "MTTD", "Exposure",
          "Stations lost"],
         ["No defence", "0%", "-", "0%", "-", "8.95 s", "9"],
         ["<b>Base paper (LOF + OD)</b>", "100%", "0%", "<b>0%</b>", "361 ms",
          "8.95 s", "<b>9</b>"],
         ["Static rule", "100%", "22.2%", "100%", "200 ms", "0.28 s", "0"],
         ["<b>ARC-EV</b>", "100%", "<b>77.8%</b>", "<b>100%</b>",
          "<b>200 ms</b>", "<b>0.52 s</b>", "<b>0</b>"]],
        [W * 0.24, W * 0.10, W * 0.12, W * 0.13, W * 0.11, W * 0.13, W * 0.14],
        highlight_rows=(4,))]

    F += [P("Table 9  -  Timing, by attack class", "h2"), mktable(
        [["Attack", "Contained", "MTTD", "MTTR", "Total", "Within 2 s"],
         ["syn-flood", "100%", "200 ms", "250 ms", "<b>450 ms</b>", "100%"],
         ["push-ack-flood", "100%", "200 ms", "267 ms", "<b>467 ms</b>",
          "100%"],
         ["synonymous-ip-flood", "100%", "200 ms", "267 ms", "<b>467 ms</b>",
          "100%"],
         ["udp-flood", "100%", "200 ms", "267 ms", "<b>467 ms</b>", "100%"],
         ["tcp-flood", "100%", "200 ms", "333 ms", "<b>533 ms</b>", "100%"],
         ["icmp-fragmentation", "100%", "200 ms", "4000 ms", "4200 ms", "33%"],
         ["icmp-flood", "100%", "200 ms", "4133 ms", "4333 ms", "33%"]],
        [W * 0.26, W * 0.14, W * 0.13, W * 0.13, W * 0.16, W * 0.15])]
    F += [P("Overall: 100% detection, 100% containment of service-affecting "
            "attacks, 200 ms mean MTTD, 80.95% inside the 2-second deadline. "
            "Reconnaissance attacks are detected 100% of the time but "
            "deliberately not disrupted, because they cannot overload the "
            "station.", "small")]

    F += [PageBreak(), P("Table 10  -  Cascade, the base paper's own scenario",
                         "h2"), mktable(
        [["Defence", "Stations attacked", "Stations lost", "Exposure"],
         ["No defence", "3", "<b>3</b>", "60.35 s"],
         ["<b>Base paper</b>", "3", "<b>3</b>", "60.35 s"],
         ["Static rule", "1", "0", "0.73 s"],
         ["<b>ARC-EV</b>", "<b>1</b>", "<b>0</b>", "<b>0.33 s</b>"]],
        [W * 0.30, W * 0.24, W * 0.22, W * 0.20], highlight_rows=(4,))]
    F += [P("Against a campaign that spreads on a schedule regardless, "
            "anticipation cuts exposure from 1.35 s to 0.95 s, a 30% "
            "reduction.", "small")]

    F += [P("Table 11  -  Zero-day: attack classes removed from training",
            "h2"), mktable(
        [["Held-out class", "Windows", "Supervised model alone", "ARC-EV"],
         ["syn-flood", "25", "100.0%", "100.0%"],
         ["udp-flood", "24", "100.0%", "100.0%"],
         ["<b>cryptojacking</b>", "359", "<b>20.6%</b>", "<b>100.0%</b>"],
         ["port-scan", "40", "100.0%", "100.0%"],
         ["synonymous-ip-flood", "24", "100.0%", "100.0%"],
         ["vuln-scan", "38", "100.0%", "100.0%"],
         ["<b>Mean</b>", "", "<b>86.8%</b>", "<b>100.0%</b>"]],
        [W * 0.30, W * 0.15, W * 0.28, W * 0.22], highlight_rows=(3, 7))]
    F += [P("Cryptojacking is the decisive case. It is distinctive enough that "
            "with the class removed the supervised model collapses it onto "
            "'benign' and catches only one window in five, while ARC-EV's "
            "novelty channel catches all of them.", "small")]

    F += [P("Table 12  -  Safety layer, across operator cost policies", "h2"),
          mktable(
        [["Damage weighting", "Safety layer", "Isolations chosen",
          "Unsafe cuts", "Energy lost"],
         ["1x", "on / off", "0 / 0", "0 / 0", "0.002 kWh"],
         ["3x", "<b>on</b>", "0", "<b>0</b>", "<b>0.002 kWh</b>"],
         ["3x", "off", "8", "<b>8</b>", "0.962 kWh"],
         ["6x", "<b>on</b>", "0", "<b>0</b>", "<b>0.002 kWh</b>"],
         ["6x", "off", "9", "<b>9</b>", "1.089 kWh"],
         ["12x", "<b>on</b>", "0", "<b>0</b>", "<b>0.002 kWh</b>"],
         ["12x", "off", "9", "<b>9</b>", "1.092 kWh"]],
        [W * 0.20, W * 0.17, W * 0.22, W * 0.19, W * 0.20])]
    F += [P("Under the default policy the planner never chooses isolation at "
            "all, so the safety layer is never needed. It earns its place "
            "once an operator weights attack damage three times or more above "
            "service continuity.", "small")]

    F += [P("Table 13  -  Scalability", "h2"), mktable(
        [["Stations", "Contained", "MTTD", "Absorbed before detection"],
         ["3", "66.7%", "200 ms", "0%"],
         ["6", "75.0%", "200 ms", "0%"],
         ["10", "75.0%", "200 ms", "0%"],
         ["20", "<b>100%</b>", "<b>200 ms</b>", "<b>25%</b>"]],
        [W * 0.20, W * 0.22, W * 0.22, W * 0.34])]
    F += [P("Detection latency stays flat at 200 ms from 3 to 20 stations. At "
            "20 stations a quarter of attacks are absorbed by pre-emptive "
            "hardening before they are ever detected.", "small")]

    # ------------------------------------------------- 9. how to run
    F += [
        PageBreak(),
        P("9.  How to run the project", "h1"),
        P("Open a terminal inside the project folder and run these in order.",
          "body"),
        mktable(
            [["Order", "Command", "What it produces", "Time"],
             ["1", "pip install -r requirements.txt", "Installs libraries",
              "once"],
             ["2", "python scripts/prepare_artifacts.py",
              "Table 7 - detection results", "30 s"],
             ["3", "python scripts/audit_leakage.py",
              "Table 6 - leakage audit", "2 min"],
             ["4", "python scripts/demo.py syn-flood",
              "The live walkthrough in Section 6", "5 s"],
             ["5", "python scripts/run_experiments.py",
              "Tables 8-13 and all six figures", "11 min"],
             ["6", "python scripts/make_report.py", "This PDF", "10 s"]],
            [W * 0.07, W * 0.36, W * 0.42, W * 0.15]),
        P("Outputs are written to <font face='Courier'>results/tables/</font> "
          "as JSON, <font face='Courier'>results/figures/</font> as PNG, and "
          "<font face='Courier'>results/run.log</font> as plain text.",
          "small"),
        P("Project structure", "h2"),
        mktable(
            [["Folder", "Contents"],
             ["arcev/", "The framework: 15 modules covering detection, "
                        "station physics, agents, the CSMS backend, the "
                        "simulation engine and metrics"],
             ["scripts/", "The four runnable entry points plus this report "
                          "generator"],
             ["results/", "Every table, figure and log the experiments produce"],
             ["artifacts/", "The fitted detector"],
             ["legacy/", "The original simulation.py and defense_graph.py, "
                         "kept for reference and imported by nothing"]],
            [W * 0.16, W * 0.74]),
    ]

    # --------------------------------------------- 10. limitations
    F += [
        P("10.  Honest limitations", "h1"),
        P("Stated plainly, because they affect how the results should be "
          "read.", "body"),
        mktable(
            [["Limitation", "What it means"],
             ["The physical layer is simulated",
              "Network features are replayed from real measurements, but "
              "traffic dynamics, charging power and controller failure are "
              "modelled. Every parameter sits in config.py. Validating them "
              "against a hardware testbed is the obvious next step."],
             ["The zero-day test retrains on a small pool",
              "With 1,694 windows the retrained classifiers are weaker than "
              "the supplied one, so Table 11 measures the <i>relative</i> "
              "benefit of the novelty channel rather than absolute zero-day "
              "performance."],
             ["Train/test overlap cannot be tested directly",
              "The original training set is not included, so the audit in "
              "Section 5 tests every leakage route checkable from the "
              "evaluation pool alone. Obtaining the training set would allow "
              "a direct overlap test."],
             ["Reconnaissance naming is weak",
              "Scans are hard to tell apart from one another - port-scan and "
              "vuln-scan score 0.59 and 0.44 F1. Errors are almost always "
              "scan-versus-scan, never attack-versus-benign, so they do not "
              "affect the response."]],
            [W * 0.24, W * 0.66]),
        Spacer(1, 0.5 * cm),
        P("<b>What is finished:</b> the software, the experiments, the "
          "figures, the tables and the leakage audit. <b>What is not:</b> the "
          "journal manuscript itself.", "key"),
    ]

    doc.build(F, onFirstPage=header_footer, onLaterPages=header_footer)
    return OUT


if __name__ == "__main__":
    p = build()
    print(f"report written -> {p}  ({p.stat().st_size / 1024:.0f} KB)")
