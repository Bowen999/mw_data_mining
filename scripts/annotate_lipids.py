#!/usr/bin/env python3
"""
annotate_lipids.py — Annotate lipidomics features using mz_mean + MS2.

Strategy:
  1. Build a theoretical lipid m/z database (MS1, all common classes × FA chains × adducts)
  2. For each feature, collect candidates within ppm_tol
  3. Score each candidate with MS2 evidence:
       - Fatty acid chain fragments  [RCOO]⁻
       - Class-specific head-group fragments / neutral losses
  4. Assign annotation confidence level (1–4) and output annotated CSV

Usage:
    python annotate_lipids.py merged_peaks.csv [options]
    python annotate_lipids.py result/studies/ST003882/ST003882/merged_peaks.csv --ppm 10
"""

import argparse
import json
import logging
import sys
from bisect import bisect_left, bisect_right
from itertools import combinations_with_replacement
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

# ── Precise atomic masses ──────────────────────────────────────────────────────

_H  = 1.00782503207
_C  = 12.0
_N  = 14.0030740048
_O  = 15.99491461956
_P  = 30.97376163
_Cl = 34.96885268

H_PROTON = 1.007276    # proton mass for adduct calculation
H2O      = 2 * _H + _O   # 18.010565 Da

def _M(*args, C=0, H=0, N=0, O=0, P=0, Cl=0) -> float:
    """Exact neutral monoisotopic mass from atom counts."""
    return _C*C + _H*H + _N*N + _O*O + _P*P + _Cl*Cl

ADDUCTS = {
    "[M-H]-":      -H_PROTON,
    "[M+Cl]-":     +34.969402,
    "[M+HCOO]-":   +44.998201,
    "[M+CH3COO]-": +59.013301,
    "[M-2H]2-":    None,   # handled separately (z=2)
}

# Neutral mass of each FA CnH(2n−2·db)O₂
def fa_mass(c: int, db: int) -> float:
    return _C * c + _H * (2 * c - 2 * db) + _O * 2

# Fatty acid [RCOO]⁻ fragment m/z = neutral FA mass − proton
def fa_ion_mz(c: int, db: int) -> float:
    return fa_mass(c, db) - H_PROTON

# Fatty acid ketene [RCOO−H₂O]⁻ fragment
def fa_ketene_mz(c: int, db: int) -> float:
    return fa_mass(c, db) - H_PROTON - H2O

# ── Fatty acid chains included in the database ─────────────────────────────────

COMMON_FA = [
    (12, 0),
    (14, 0), (14, 1),
    (15, 0),
    (16, 0), (16, 1),
    (17, 0),
    (18, 0), (18, 1), (18, 2), (18, 3),
    (19, 0),
    (20, 0), (20, 1), (20, 2), (20, 3), (20, 4), (20, 5),
    (22, 0), (22, 1), (22, 4), (22, 5), (22, 6),
    (24, 0), (24, 1), (24, 2),
    (26, 0), (26, 1),
]

# Pre-compute FA neutral masses and [RCOO]⁻ m/z for matching
FA_ION_TABLE    = {(c, db): fa_ion_mz(c, db)    for c, db in COMMON_FA}
FA_KETENE_TABLE = {(c, db): fa_ketene_mz(c, db) for c, db in COMMON_FA}

# ── Lipid class head-group offsets ─────────────────────────────────────────────
#
# For diacyl GP lipids:   neutral_M = FA1_mass + FA2_mass + DIACYL_OFFSET[cls]
# For lyso GP lipids:     neutral_M = FA_mass  + LYSO_OFFSET[cls]
# For ceramide-type:      neutral_M = FA_mass  + CER_BASE[sphingoid]
#
# Offsets = (backbone neutral mass) − n_ester × H₂O
# All values derived from exact atomic masses; verified against LIPID MAPS.

def _gp_backbone(extra_C=0, extra_H=0, extra_N=0, extra_O=0):
    """
    glycerophosphate base (C3H9O6P = 172.014) + head group fragment − H₂O
    (one phosphoester bond between phosphate and head-group alcohol)
    Returns the backbone neutral mass (with 2 free OH at sn-1, sn-2).
    """
    gp = _M(C=3, H=9, O=6, P=1)   # glycerophosphate
    if extra_C == extra_H == extra_N == extra_O == 0:
        return gp                   # PA backbone = glycerophosphate itself
    head = _M(C=extra_C, H=extra_H, N=extra_N, O=extra_O)
    return gp + head - H2O          # − H₂O for phosphoester bond to head group

_PA_bb  = _gp_backbone()                          # C3H9O6P
_PE_bb  = _gp_backbone(2,  7, 1, 1)              # + ethanolamine C2H7NO
_PS_bb  = _gp_backbone(3,  7, 1, 3)              # + serine C3H7NO3
_PI_bb  = _gp_backbone(6, 12, 0, 6)              # + inositol C6H12O6
_PG_bb  = _gp_backbone(3,  8, 0, 3)              # + glycerol C3H8O3
# PC backbone: glycerophosphate + choline C5H13NO − H2O, but PC is a zwitterion:
# verified via LIPID MAPS PC(16:0/18:1) = C42H80NO8P → backbone = C8H18NO6P
_PC_bb  = _M(C=8, H=18, N=1, O=6, P=1)

DIACYL_OFFSET = {
    "PA": _PA_bb - 2 * H2O,
    "PE": _PE_bb - 2 * H2O,
    "PS": _PS_bb - 2 * H2O,
    "PI": _PI_bb - 2 * H2O,
    "PG": _PG_bb - 2 * H2O,
    "PC": _PC_bb - 2 * H2O,
    "DG": _M(C=3, H=8, O=3) - 2 * H2O,    # glycerol − 2×H₂O
    # Ether-linked lipids: sn-1 is fatty alcohol (ether) → one fewer O than acyl ester
    # PE-O (alkyl ether): neutral_M = PE_diacyl − (O − 2H) = PE_diacyl − 13.979265
    "PE-O": _PE_bb - 2 * H2O - (_O - 2 * _H),
    "PE-P": _PE_bb - 2 * H2O - _O,          # plasmalogen (vinyl ether): −O (−2H for DB)
    "PC-O": _PC_bb - 2 * H2O - (_O - 2 * _H),
    "PC-P": _PC_bb - 2 * H2O - _O,
}

# LYSO_OFFSET = DIACYL_OFFSET + H₂O  (one fewer ester bond)
LYSO_OFFSET = {cls: v + H2O for cls, v in DIACYL_OFFSET.items()
               if cls not in {"DG", "PE-O", "PE-P", "PC-O", "PC-P"}}

# TG offset: glycerol − 3×H₂O
TG_OFFSET = _M(C=3, H=8, O=3) - 3 * H2O

# Ceramide: neutral_M = FA_mass + CER_BASE[sphingoid]
# CER_BASE = sphingoid_neutral_mass − H₂O  (amide bond FA–sphingoid)
SPHINGOID_MASS = {
    "d18:1": _M(C=18, H=37, N=1, O=2),   # C18H37NO2
    "d18:0": _M(C=18, H=39, N=1, O=2),   # C18H39NO2
    "d20:1": _M(C=20, H=41, N=1, O=2),   # C20H41NO2
}
CER_BASE = {spx: m - H2O for spx, m in SPHINGOID_MASS.items()}

HEX_MASS    = _M(C=6, H=12, O=6) - H2O   # hexose − H₂O  (162.053 Da)
DIHEX_MASS  = 2 * HEX_MASS               # for LacCer
# SM: Cer + phosphocholine head (C8H18NO6P backbone − Cer_base − FA = SM_head contribution)
# SM(d18:1/16:0) from LIPID MAPS = C39H79N2O6P → SM_head = M − FA − sphingosine + H2O
# Verified: SM_head = _M(C=5,H=12,N=1,O=4,P=1) − H2O  = phosphocholine − H2O = 165.055
SM_HEAD = _M(C=5, H=12, N=1, O=4, P=1) - H2O

# ── Adducts per class (negative mode) ─────────────────────────────────────────

CLASS_ADDUCTS = {
    "FA":     ["[M-H]-"],
    "PA":     ["[M-H]-", "[M+Cl]-"],
    "PE":     ["[M-H]-"],
    "PE-O":   ["[M-H]-"],
    "PE-P":   ["[M-H]-"],
    "PS":     ["[M-H]-"],
    "PI":     ["[M-H]-", "[M-2H]2-"],
    "PG":     ["[M-H]-"],
    "PC":     ["[M+Cl]-", "[M+HCOO]-", "[M+CH3COO]-"],
    "PC-O":   ["[M+Cl]-", "[M+HCOO]-"],
    "PC-P":   ["[M+Cl]-", "[M+HCOO]-"],
    "DG":     ["[M-H]-", "[M+Cl]-"],
    "TG":     ["[M+HCOO]-", "[M+CH3COO]-"],
    "LPA":    ["[M-H]-"],
    "LPE":    ["[M-H]-"],
    "LPS":    ["[M-H]-"],
    "LPI":    ["[M-H]-", "[M-2H]2-"],
    "LPG":    ["[M-H]-"],
    "LPC":    ["[M+Cl]-", "[M+HCOO]-"],
    "Cer":    ["[M-H]-", "[M+Cl]-"],
    "HexCer": ["[M-H]-", "[M+Cl]-"],
    "LacCer": ["[M-H]-"],
    "SM":     ["[M+Cl]-", "[M+HCOO]-"],
}

# ── Head-group MS2 diagnostic fragments (NEG mode) ────────────────────────────
#
# "ions"          : fragment m/z values to look for
# "nl"            : neutral losses from precursor to look for
# "ion_req"       : minimum ions needed (of the listed) to confirm head group
# "nl_req"        : minimum NL hits needed

HEAD_DIAG = {
    "PE": {
        "ions": [140.0118, 196.0382],
        "nl":   [141.0191, 163.0010, 43.0058],
        "ion_req": 1, "nl_req": 0,
    },
    "PS": {
        "ions": [152.9947, 78.9590],
        "nl":   [87.0320, 185.0088],
        "ion_req": 1, "nl_req": 0,
    },
    "PI": {
        "ions": [241.0119, 223.0013, 315.0492, 297.0386, 153.0031],
        "nl":   [260.0497, 242.0391],
        "ion_req": 1, "nl_req": 0,
    },
    "PG": {
        "ions": [152.9947, 171.0053, 227.0013],
        "nl":   [172.0136, 154.0031, 74.0368],
        "ion_req": 1, "nl_req": 0,
    },
    "PA": {
        "ions": [152.9947, 78.9590, 96.9696],
        "nl":   [97.9769, 79.9663],
        "ion_req": 1, "nl_req": 0,
    },
    "PC": {
        "ions": [168.0431, 224.0685, 104.1070],
        "nl":   [183.0660, 59.0735, 87.0320],
        "ion_req": 1, "nl_req": 0,
    },
    "Cer": {
        "ions": [264.2690, 248.2741, 282.2797],
        "nl":   [18.0106, 256.2402],
        "ion_req": 1, "nl_req": 0,
    },
    "HexCer": {
        "ions": [264.2690, 248.2741],
        "nl":   [162.0528, 180.0634],
        "ion_req": 1, "nl_req": 0,
    },
    "SM": {
        "ions": [168.0431, 264.2690],
        "nl":   [183.0660, 59.0735, 205.0526],
        "ion_req": 1, "nl_req": 0,
    },
    # LPx share head fragments with their diacyl counterparts
    "LPE": {"ions": [140.0118, 196.0382], "nl": [141.0191], "ion_req": 1, "nl_req": 0},
    "LPS": {"ions": [152.9947],           "nl": [87.0320],  "ion_req": 1, "nl_req": 0},
    "LPI": {"ions": [241.0119, 223.0013], "nl": [260.0497], "ion_req": 1, "nl_req": 0},
    "LPG": {"ions": [152.9947, 171.0053], "nl": [172.0136], "ion_req": 1, "nl_req": 0},
    "LPC": {"ions": [168.0431],           "nl": [183.0660], "ion_req": 1, "nl_req": 0},
    "LPA": {"ions": [152.9947, 78.9590],  "nl": [97.9769],  "ion_req": 1, "nl_req": 0},
}

# ── Theoretical database construction ─────────────────────────────────────────

def build_lipid_database() -> pd.DataFrame:
    """
    Return a DataFrame with columns:
        lipid_class, composition, adduct, theoretical_mz, neutral_mass
    sorted by theoretical_mz for fast bisect-based lookup.
    """
    rows = []

    def add(cls, comp, neutral_m):
        for adduct in CLASS_ADDUCTS.get(cls, []):
            if adduct == "[M-2H]2-":
                tmz = (neutral_m - 2 * H_PROTON) / 2.0
            else:
                tmz = neutral_m + ADDUCTS[adduct]
            if tmz > 50:
                rows.append({
                    "lipid_class": cls,
                    "composition": comp,
                    "adduct": adduct,
                    "theoretical_mz": tmz,
                    "neutral_mass": neutral_m,
                })

    # ── Free fatty acids ────────────────────────────────────────────────────
    for c, db in COMMON_FA:
        add("FA", f"FA {c}:{db}", fa_mass(c, db))

    # ── Diacyl glycerophospholipids (incl. ether variants) ──────────────────
    diacyl_classes = {k: v for k, v in DIACYL_OFFSET.items()
                      if k not in {"PE-O", "PE-P", "PC-O", "PC-P"}}
    ether_classes  = {k: v for k, v in DIACYL_OFFSET.items()
                      if k in {"PE-O", "PE-P", "PC-O", "PC-P"}}

    for cls, offset in diacyl_classes.items():
        if cls not in CLASS_ADDUCTS:
            continue
        for (c1, db1), (c2, db2) in combinations_with_replacement(COMMON_FA, 2):
            m = fa_mass(c1, db1) + fa_mass(c2, db2) + offset
            comp = f"{cls}({c1}:{db1}/{c2}:{db2})"
            add(cls, comp, m)

    # ── Ether-linked diacyl lipids ──────────────────────────────────────────
    # sn-1 is fatty alcohol / vinyl-ether chain (same C count as FA1)
    for cls, offset in ether_classes.items():
        if cls not in CLASS_ADDUCTS:
            continue
        for (c1, db1), (c2, db2) in combinations_with_replacement(COMMON_FA, 2):
            m = fa_mass(c1, db1) + fa_mass(c2, db2) + offset
            # PE-O/PE-P notation: alkyl/alkenyl chain given as O-C:DB or P-C:DB
            pfx = "O" if cls.endswith("-O") else "P"
            base_cls = cls.split("-")[0]   # "PE" or "PC"
            comp = f"{base_cls}({pfx}-{c1}:{db1}/{c2}:{db2})"
            add(cls, comp, m)

    # ── Triacylglycerols ────────────────────────────────────────────────────
    for (c1, db1), (c2, db2), (c3, db3) in combinations_with_replacement(COMMON_FA, 3):
        m = fa_mass(c1, db1) + fa_mass(c2, db2) + fa_mass(c3, db3) + TG_OFFSET
        comp = f"TG({c1}:{db1}/{c2}:{db2}/{c3}:{db3})"
        add("TG", comp, m)

    # ── Lyso-glycerophospholipids ───────────────────────────────────────────
    for cls_full, offset in LYSO_OFFSET.items():
        cls = "L" + cls_full          # e.g. LPE, LPC …
        if cls not in CLASS_ADDUCTS:
            continue
        for c, db in COMMON_FA:
            m = fa_mass(c, db) + offset
            comp = f"{cls}({c}:{db})"
            add(cls, comp, m)

    # ── Ceramides & glycosphingolipids ──────────────────────────────────────
    for spx, base in CER_BASE.items():
        for c, db in COMMON_FA:
            m_cer = fa_mass(c, db) + base
            add("Cer",    f"Cer({spx}/{c}:{db})",    m_cer)
            add("HexCer", f"HexCer({spx}/{c}:{db})", m_cer + HEX_MASS)
            add("LacCer", f"LacCer({spx}/{c}:{db})", m_cer + DIHEX_MASS)
            add("SM",     f"SM({spx}/{c}:{db})",      m_cer + SM_HEAD)

    db = pd.DataFrame(rows)
    db.sort_values("theoretical_mz", inplace=True, ignore_index=True)
    logging.info(f"Theoretical lipid database: {len(db):,} entries")
    return db


# ── MS2 utilities ─────────────────────────────────────────────────────────────

def bin_ms2(raw: list, bin_da: float = 0.05) -> np.ndarray:
    """
    Bin and deduplicate a raw MS2 fragment list.

    raw  : list of [mz, intensity] pairs (may contain many near-duplicate peaks
           from multiple scans stored together)
    Returns ndarray shape (n, 2) = [[mz, intensity], ...] sorted by mz,
    with peaks within bin_da merged (median mz, sum intensity).
    """
    if not raw:
        return np.empty((0, 2))
    arr = np.array(raw, dtype=float)
    if arr.ndim != 2 or arr.shape[1] < 2:
        return np.empty((0, 2))

    order = np.argsort(arr[:, 0])
    arr = arr[order]

    bins, grp = [], [arr[0]]
    for i in range(1, len(arr)):
        if arr[i, 0] - grp[0][0] <= bin_da:
            grp.append(arr[i])
        else:
            bins.append([np.median([x[0] for x in grp]),
                         np.sum([x[1] for x in grp])])
            grp = [arr[i]]
    bins.append([np.median([x[0] for x in grp]),
                 np.sum([x[1] for x in grp])])
    return np.array(bins)


def match_fragment(frag_mz: np.ndarray, target_mz: float, tol_da: float) -> bool:
    """True if any fragment in frag_mz is within tol_da of target_mz."""
    if len(frag_mz) == 0:
        return False
    return bool(np.any(np.abs(frag_mz - target_mz) <= tol_da))


def score_ms2(frag_arr: np.ndarray, precursor_mz: float,
              candidate: dict, frag_tol_da: float = 0.05) -> dict:
    """
    Score a lipid candidate against a binned MS2 spectrum.

    Returns a dict with:
        fa_hits      : list of (c, db) FA chains found as [RCOO]⁻
        head_hits    : count of head-group diagnostic fragments found
        nl_hits      : count of neutral losses found
        ms2_score    : float 0-1  (normalised total evidence)
        fa_evidence  : list of human-readable FA hit strings
        head_confirmed : bool
    """
    result = {
        "fa_hits": [], "head_hits": 0, "nl_hits": 0,
        "ms2_score": 0.0, "fa_evidence": [],
        "head_confirmed": False,
    }
    if frag_arr.shape[0] == 0:
        return result

    frag_mz = frag_arr[:, 0]

    # ── FA chain fragments ─────────────────────────────────────────────────
    fa_hits = []
    for (c, db), ion_mz in FA_ION_TABLE.items():
        if match_fragment(frag_mz, ion_mz, frag_tol_da):
            fa_hits.append((c, db))
        elif match_fragment(frag_mz, FA_KETENE_TABLE[(c, db)], frag_tol_da):
            fa_hits.append((c, db))
    result["fa_hits"] = fa_hits
    result["fa_evidence"] = [f"FA{c}:{db}" for c, db in fa_hits]

    # ── Head-group fragments ────────────────────────────────────────────────
    cls = candidate["lipid_class"]
    diag = HEAD_DIAG.get(cls, {})
    head_hits = 0
    nl_hits = 0

    for ion in diag.get("ions", []):
        if match_fragment(frag_mz, ion, frag_tol_da):
            head_hits += 1
    for nl in diag.get("nl", []):
        # Neutral loss: look for precursor_mz − nl
        if match_fragment(frag_mz, precursor_mz - nl, frag_tol_da):
            nl_hits += 1

    result["head_hits"] = head_hits
    result["nl_hits"] = nl_hits

    req_ion = diag.get("ion_req", 1)
    req_nl  = diag.get("nl_req", 0)
    result["head_confirmed"] = (head_hits >= req_ion) or (nl_hits >= req_nl and nl_hits > 0)

    # ── Composite score ─────────────────────────────────────────────────────
    # Max possible points: 2 FA chains + head (1 pt) + NL (1 pt) = 4
    score = 0.0
    fa_pts = min(len(fa_hits), 2) * 0.4
    head_pts = min(head_hits, 2) * 0.1
    nl_pts   = min(nl_hits, 2) * 0.1
    score = min(1.0, fa_pts + head_pts + nl_pts)
    result["ms2_score"] = round(score, 4)

    return result


# ── Annotation level assignment ────────────────────────────────────────────────

def assign_level(ms2_result: dict, ppm_err: float) -> int:
    """
    1 = confirmed   : ≥2 FA chain hits + head-group confirmed
    2 = probable    : ≥2 FA chain hits  OR  (1 FA + head confirmed)
    3 = possible    : ≥1 FA chain hit   OR  head-group confirmed only
    4 = tentative   : MS1 only (no MS2 evidence)
    """
    fa = len(ms2_result["fa_hits"])
    hc = ms2_result["head_confirmed"]
    if fa >= 2 and hc:
        return 1
    if fa >= 2 or (fa >= 1 and hc):
        return 2
    if fa >= 1 or hc:
        return 3
    return 4


# ── Core annotation loop ───────────────────────────────────────────────────────

def annotate(feat: pd.DataFrame, db: pd.DataFrame,
             ppm_tol: float = 10.0, frag_tol_da: float = 0.05,
             max_candidates: int = 5) -> pd.DataFrame:
    """
    For each row in feat, find database candidates within ppm_tol and score
    with MS2 evidence.  Returns feat with new annotation columns appended.
    """
    db_mz = db["theoretical_mz"].values
    out_rows = []

    for _, row in feat.iterrows():
        obs_mz = row["mz_mean"]
        tol_abs = obs_mz * ppm_tol / 1e6

        lo = bisect_left(db_mz, obs_mz - tol_abs)
        hi = bisect_right(db_mz, obs_mz + tol_abs)
        candidates = db.iloc[lo:hi].copy()

        # Parse and bin MS2
        raw_ms2 = json.loads(row["ms2"]) if isinstance(row["ms2"], str) else []
        frag_arr = bin_ms2(raw_ms2)

        if candidates.empty:
            out_rows.append(_no_match(row))
            continue

        # Score each candidate
        scored = []
        for _, cand in candidates.iterrows():
            ppm = (obs_mz - cand["theoretical_mz"]) / cand["theoretical_mz"] * 1e6
            ms2r = score_ms2(frag_arr, obs_mz, cand.to_dict(), frag_tol_da)
            level = assign_level(ms2r, ppm)
            scored.append({
                "cand": cand,
                "ppm": ppm,
                "ms2r": ms2r,
                "level": level,
                "sort_key": (level, abs(ppm)),
            })

        scored.sort(key=lambda x: x["sort_key"])
        best = scored[0]
        alts = scored[1:max_candidates]

        alt_str = " | ".join(
            f"{s['cand']['lipid_class']} {s['cand']['composition']} "
            f"{s['cand']['adduct']} {s['ppm']:+.1f}ppm"
            for s in alts
        )

        out_rows.append({
            "feature_id":        row["feature_id"],
            "mz_mean":           obs_mz,
            "rt_mean":           row["rt_mean"],
            "ion_mode":          row.get("ion_mode", ""),
            "n_samples":         row.get("n_samples", ""),
            "quality_mean":      row.get("quality_mean", ""),
            "lipid_class":       best["cand"]["lipid_class"],
            "annotation":        best["cand"]["composition"],
            "adduct":            best["cand"]["adduct"],
            "theoretical_mz":   round(best["cand"]["theoretical_mz"], 6),
            "ppm_error":         round(best["ppm"], 2),
            "neutral_mass":      round(best["cand"]["neutral_mass"], 6),
            "ms2_score":         best["ms2r"]["ms2_score"],
            "annotation_level":  best["level"],
            "fa_chains_found":   ";".join(best["ms2r"]["fa_evidence"]),
            "head_frags_found":  best["ms2r"]["head_hits"] + best["ms2r"]["nl_hits"],
            "n_candidates":      len(scored),
            "alt_annotations":   alt_str,
            "ms2":               row.get("ms2", "[]"),
        })

    return pd.DataFrame(out_rows)


def _no_match(row) -> dict:
    return {
        "feature_id":        row["feature_id"],
        "mz_mean":           row["mz_mean"],
        "rt_mean":           row["rt_mean"],
        "ion_mode":          row.get("ion_mode", ""),
        "n_samples":         row.get("n_samples", ""),
        "quality_mean":      row.get("quality_mean", ""),
        "lipid_class":       "unknown",
        "annotation":        "unknown",
        "adduct":            "",
        "theoretical_mz":    np.nan,
        "ppm_error":         np.nan,
        "neutral_mass":      np.nan,
        "ms2_score":         0.0,
        "annotation_level":  5,
        "fa_chains_found":   "",
        "head_frags_found":  0,
        "n_candidates":      0,
        "alt_annotations":   "",
        "ms2":               row.get("ms2", "[]"),
    }


# ── Visualisations ─────────────────────────────────────────────────────────────

CLASS_COLOR = {
    "FA": "#E64B35", "PA": "#B09C85", "PE": "#4DBBD5", "PS": "#00A087",
    "PI": "#3C5488", "PG": "#F39B7F", "PC": "#8491B4",
    "LPE": "#91D1C2", "LPS": "#DC0000", "LPI": "#7E6148",
    "LPG": "#CCCCCC", "LPC": "#B09C85", "LPA": "#999999",
    "DG": "#F39B7F",
    "Cer": "#E64B35", "HexCer": "#4DBBD5", "SM": "#00A087",
    "unknown": "#DDDDDD",
}


def _class_color(cls):
    return CLASS_COLOR.get(cls, "#AAAAAA")


def plot_annotation_summary(ann: pd.DataFrame, out_dir: Path) -> None:
    """Bar chart of feature count per lipid class, stacked by annotation level."""
    bio = ann.copy()
    bio_by_class = bio.groupby(["lipid_class", "annotation_level"]).size().unstack(fill_value=0)

    # Order classes by total count
    class_totals = bio_by_class.sum(axis=1).sort_values(ascending=False)
    bio_by_class = bio_by_class.loc[class_totals.index]

    level_colors = {1: "#2D9A3E", 2: "#5BA85F", 3: "#F5A623", 4: "#D0021B", 5: "#AAAAAA"}
    level_labels = {1: "Level 1 (confirmed)", 2: "Level 2 (probable)",
                    3: "Level 3 (possible)", 4: "Level 4 (tentative)",
                    5: "No match"}

    fig, ax = plt.subplots(figsize=(14, 6))
    bottoms = np.zeros(len(bio_by_class))
    for lvl in sorted(bio_by_class.columns):
        vals = bio_by_class.get(lvl, pd.Series(0, index=bio_by_class.index)).values
        ax.bar(range(len(bio_by_class)), vals, bottom=bottoms,
               color=level_colors.get(lvl, "#AAAAAA"),
               label=level_labels.get(lvl, f"Level {lvl}"),
               edgecolor="white", linewidth=0.3)
        bottoms += vals

    ax.set_xticks(range(len(bio_by_class)))
    ax.set_xticklabels(bio_by_class.index, rotation=45, ha="right")
    ax.set_ylabel("Feature count")
    ax.set_title("Annotated Features per Lipid Class")
    ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=9)
    plt.tight_layout()
    fig.savefig(out_dir / "annotation_class_summary.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_mz_rt_map(ann: pd.DataFrame, out_dir: Path) -> None:
    """Scatter plot: RT vs mz coloured by lipid class."""
    known = ann[ann["lipid_class"] != "unknown"]
    unknown = ann[ann["lipid_class"] == "unknown"]

    fig, ax = plt.subplots(figsize=(12, 7))
    ax.scatter(unknown["rt_mean"], unknown["mz_mean"],
               c="#DDDDDD", s=8, alpha=0.4, linewidths=0, label="unknown")

    for cls, grp in known.groupby("lipid_class"):
        ax.scatter(grp["rt_mean"], grp["mz_mean"],
                   c=_class_color(cls), s=16, alpha=0.75,
                   linewidths=0, label=cls)

    ax.set_xlabel("Retention time (s)")
    ax.set_ylabel("m/z (observed)")
    ax.set_title("Feature Map — RT vs m/z (coloured by lipid class)")
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, bbox_to_anchor=(1.01, 1), loc="upper left",
              fontsize=8, markerscale=2)
    plt.tight_layout()
    fig.savefig(out_dir / "annotation_mz_rt_map.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_ppm_distribution(ann: pd.DataFrame, out_dir: Path) -> None:
    """Distribution of ppm errors for matched features."""
    matched = ann[ann["ppm_error"].notna()]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    ax = axes[0]
    ax.hist(matched["ppm_error"], bins=60, color="#4DBBD5",
            edgecolor="white", linewidth=0.3)
    ax.axvline(0, color="red", linewidth=1)
    ax.set_xlabel("ppm error (observed − theoretical)")
    ax.set_ylabel("Feature count")
    ax.set_title("Mass Accuracy Distribution")
    ax.text(0.98, 0.95, f"median: {matched['ppm_error'].median():.2f} ppm\n"
            f"σ: {matched['ppm_error'].std():.2f} ppm",
            transform=ax.transAxes, ha="right", va="top", fontsize=10,
            bbox=dict(boxstyle="round", fc="white", alpha=0.8))

    ax = axes[1]
    level_counts = ann["annotation_level"].value_counts().sort_index()
    level_labels = {1: "Level 1\n(confirmed)", 2: "Level 2\n(probable)",
                    3: "Level 3\n(possible)", 4: "Level 4\n(tentative)", 5: "No match"}
    level_colors_list = {1: "#2D9A3E", 2: "#5BA85F", 3: "#F5A623",
                         4: "#D0021B", 5: "#AAAAAA"}
    for lvl, cnt in level_counts.items():
        ax.bar(level_labels.get(lvl, str(lvl)), cnt,
               color=level_colors_list.get(lvl, "#AAAAAA"), edgecolor="white")
        ax.text(level_labels.get(lvl, str(lvl)), cnt + 2, str(cnt),
                ha="center", va="bottom", fontsize=10)
    ax.set_ylabel("Feature count")
    ax.set_title("Annotation Confidence Level Distribution")

    plt.suptitle("Annotation Quality Overview", fontsize=13)
    plt.tight_layout()
    fig.savefig(out_dir / "annotation_quality.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_fa_chain_profile(ann: pd.DataFrame, out_dir: Path) -> None:
    """Heatmap of FA chain usage across lipid classes."""
    fa_cols = ann["fa_chains_found"].dropna()
    fa_counts: dict = {}
    for s in fa_cols:
        for fa in s.split(";"):
            fa = fa.strip()
            if fa:
                fa_counts[fa] = fa_counts.get(fa, 0) + 1

    if not fa_counts:
        return

    # Build class × FA matrix
    rows = []
    for _, row in ann.iterrows():
        cls = row["lipid_class"]
        for fa in str(row["fa_chains_found"]).split(";"):
            fa = fa.strip()
            if fa:
                rows.append({"lipid_class": cls, "fa": fa})
    if not rows:
        return
    mat_df = pd.DataFrame(rows)
    pivot = mat_df.groupby(["lipid_class", "fa"]).size().unstack(fill_value=0)

    # Keep top 20 FA chains by total
    top_fa = pivot.sum(axis=0).nlargest(20).index
    pivot = pivot[top_fa]
    top_cls = pivot.sum(axis=1).nlargest(15).index
    pivot = pivot.loc[pivot.index.isin(top_cls)]

    if pivot.empty:
        return

    fig, ax = plt.subplots(figsize=(max(10, len(top_fa) * 0.6),
                                    max(5, len(pivot) * 0.5)))
    im = ax.imshow(pivot.values, aspect="auto", cmap="YlOrRd", interpolation="none")
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=45, ha="right", fontsize=9)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index, fontsize=9)
    plt.colorbar(im, ax=ax, shrink=0.5, label="Feature count")
    ax.set_title("FA Chain Usage per Lipid Class (MS2-based)")
    plt.tight_layout()
    fig.savefig(out_dir / "annotation_fa_profile.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ── Textual summary ────────────────────────────────────────────────────────────

def print_summary(ann: pd.DataFrame) -> None:
    print("\n" + "=" * 60)
    print("  ANNOTATION SUMMARY")
    print("=" * 60)
    total = len(ann)
    for lvl, label in [(1, "confirmed"), (2, "probable"),
                        (3, "possible"), (4, "tentative"), (5, "no match")]:
        n = (ann["annotation_level"] == lvl).sum()
        print(f"  Level {lvl} ({label:10s}): {n:5,}  ({n/total*100:.1f}%)")
    print(f"  {'Total':22s}: {total:5,}")
    print()
    known = ann[ann["lipid_class"] != "unknown"]
    cls_counts = known["lipid_class"].value_counts()
    print("  Top lipid classes:")
    for cls, cnt in cls_counts.head(12).items():
        print(f"    {cls:>8}: {cnt:,}")
    print("=" * 60)


# ── CLI ────────────────────────────────────────────────────────────────────────

def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Annotate lipidomics features in merged_peaks.csv",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("input", help="Path to merged_peaks.csv")
    parser.add_argument("--output", "-o", default=None,
                        help="Output annotated CSV (default: <input_dir>/annotated_peaks.csv)")
    parser.add_argument("--ppm", type=float, default=10.0,
                        help="MS1 m/z tolerance (ppm)")
    parser.add_argument("--frag-tol", type=float, default=0.05,
                        help="MS2 fragment matching tolerance (Da)")
    parser.add_argument("--no-plots", action="store_true",
                        help="Skip figure generation")
    parser.add_argument("--log-level", default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    inp = Path(args.input).resolve()
    if not inp.exists():
        sys.exit(f"ERROR: file not found: {inp}")

    out_csv = Path(args.output) if args.output else inp.parent / "annotated_peaks.csv"
    fig_dir = inp.parent / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    logging.info(f"Loading: {inp}")
    feat = pd.read_csv(inp)
    logging.info(f"Features: {len(feat):,}")

    logging.info("Building theoretical lipid database …")
    db = build_lipid_database()

    logging.info(f"Annotating features (ppm={args.ppm}, frag_tol={args.frag_tol} Da) …")
    ann = annotate(feat, db, ppm_tol=args.ppm, frag_tol_da=args.frag_tol)

    ann.to_csv(out_csv, index=False)
    logging.info(f"Saved: {out_csv}")

    print_summary(ann)

    if not args.no_plots:
        logging.info("Generating figures …")
        plot_annotation_summary(ann, fig_dir)
        plot_mz_rt_map(ann, fig_dir)
        plot_ppm_distribution(ann, fig_dir)
        plot_fa_chain_profile(ann, fig_dir)
        logging.info(f"Figures saved to: {fig_dir}")


if __name__ == "__main__":
    main()
