"""Label canonicalisation and attack taxonomy.

The raw EVSE dataset ships 19 label strings, but three pairs are duplicates
introduced by logging inconsistencies:

    '0'                       and 'none'                 -> both benign
    'serice-detection'        (typo)                     -> 'service-detection'
    'icmp-fragmentation_old'  (superseded capture)       -> 'icmp-fragmentation'

Reporting 19-class accuracy over those duplicates inflates the apparent
difficulty and makes the confusion matrix unreadable, so every metric in
ARC-EV is computed over the 16 canonical classes.  Crucially, the merge is
applied *after* the classifier, at the label-name level, so the pretrained
19-class model is used exactly as trained.
"""

from __future__ import annotations

import numpy as np

# --------------------------------------------------------------------------
# Raw -> canonical mapping
# --------------------------------------------------------------------------
BENIGN = "benign"

CANON_MAP: dict[str, str] = {
    "0": BENIGN,
    "none": BENIGN,
    "serice-detection": "service-detection",
    "icmp-fragmentation_old": "icmp-fragmentation",
}

UNKNOWN = "unknown-attack"


def canon(label: str) -> str:
    """Map one raw dataset label onto its canonical name."""
    s = str(label)
    return CANON_MAP.get(s, s)


def canon_array(labels) -> np.ndarray:
    return np.array([canon(v) for v in labels], dtype=object)


# --------------------------------------------------------------------------
# Attack families (used for response planning and for grouped reporting)
# --------------------------------------------------------------------------
FAMILY: dict[str, str] = {
    BENIGN: "benign",
    "syn-flood": "volumetric-dos",
    "tcp-flood": "volumetric-dos",
    "udp-flood": "volumetric-dos",
    "icmp-flood": "volumetric-dos",
    "push-ack-flood": "volumetric-dos",
    "synonymous-ip-flood": "volumetric-dos",
    "icmp-fragmentation": "volumetric-dos",
    "port-scan": "reconnaissance",
    "os-scan": "reconnaissance",
    "vuln-scan": "reconnaissance",
    "aggressive-scan": "reconnaissance",
    "service-detection": "reconnaissance",
    "os-fingerprinting": "reconnaissance",
    "syn-stealth": "reconnaissance",
    "cryptojacking": "host-compromise",
    UNKNOWN: "unknown",
}

# --------------------------------------------------------------------------
# Severity in [0, 1]: how much physical / service damage the attack does per
# second if left unmitigated.  Drives the expected-cost model (N2).
# --------------------------------------------------------------------------
SEVERITY: dict[str, float] = {
    BENIGN: 0.00,
    # Volumetric DoS starves the controller and can drop an active session.
    "syn-flood": 0.95,
    "tcp-flood": 0.90,
    "udp-flood": 0.85,
    "icmp-flood": 0.70,
    "push-ack-flood": 0.80,
    "synonymous-ip-flood": 0.88,
    "icmp-fragmentation": 0.65,
    # Reconnaissance does no immediate damage but precedes exploitation.
    "port-scan": 0.20,
    "os-scan": 0.18,
    "vuln-scan": 0.30,
    "aggressive-scan": 0.35,
    "service-detection": 0.18,
    "os-fingerprinting": 0.15,
    "syn-stealth": 0.22,
    # Cryptojacking degrades the controller persistently and steals energy.
    "cryptojacking": 0.60,
    # An unrecognised attack is treated as high-severity by default: the
    # system must not under-react to what it cannot name.
    UNKNOWN: 0.75,
}

# Traffic amplitude (packets/s above baseline) each attack produces in the
# physical simulation.  Grounded in the volumetric character of each family.
ATTACK_PPS: dict[str, float] = {
    "syn-flood": 5000.0,
    "tcp-flood": 4500.0,
    "udp-flood": 4000.0,
    "icmp-flood": 3500.0,
    "push-ack-flood": 3800.0,
    "synonymous-ip-flood": 4200.0,
    "icmp-fragmentation": 2600.0,
    "port-scan": 900.0,
    "os-scan": 700.0,
    "vuln-scan": 1100.0,
    "aggressive-scan": 1600.0,
    "service-detection": 650.0,
    "os-fingerprinting": 500.0,
    "syn-stealth": 800.0,
    "cryptojacking": 400.0,
    UNKNOWN: 3000.0,
}

# Rise time (seconds) from attack launch to full amplitude.  Stealthy recon
# ramps slowly; floods hit almost instantly.
ATTACK_RISE_S: dict[str, float] = {
    "syn-flood": 0.30,
    "tcp-flood": 0.35,
    "udp-flood": 0.35,
    "icmp-flood": 0.40,
    "push-ack-flood": 0.35,
    "synonymous-ip-flood": 0.30,
    "icmp-fragmentation": 0.50,
    "port-scan": 1.50,
    "os-scan": 1.80,
    "vuln-scan": 1.60,
    "aggressive-scan": 0.90,
    "service-detection": 1.80,
    "os-fingerprinting": 2.00,
    "syn-stealth": 2.20,
    "cryptojacking": 3.00,
    UNKNOWN: 0.60,
}


def severity(label: str) -> float:
    return SEVERITY.get(label, SEVERITY[UNKNOWN])


def family(label: str) -> str:
    return FAMILY.get(label, "unknown")


def attack_pps(label: str) -> float:
    return ATTACK_PPS.get(label, ATTACK_PPS[UNKNOWN])


def attack_rise_s(label: str) -> float:
    return ATTACK_RISE_S.get(label, ATTACK_RISE_S[UNKNOWN])


def is_attack(label: str) -> bool:
    return canon(label) != BENIGN
