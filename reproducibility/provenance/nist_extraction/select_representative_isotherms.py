#!/usr/bin/env python
"""Select one representative experimental isotherm per CIF material and gas.

This does not claim the selected curve is absolutely correct. It chooses the
best-supported curve using explicit, auditable criteria: conversion validity,
physical plausibility, monotonicity/smoothness, point count, pressure coverage,
agreement with other curves at similar temperature/pressure, and match grade.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_POINTS = Path(r"E:\raspadata\totalset_all\nist_isodb_results\matched_isotherm_points.csv")
DEFAULT_QC = Path(r"E:\raspadata\totalset_all\nist_isodb_results\advanced_qc")
DEFAULT_OUT = Path(r"E:\raspadata\totalset_all\nist_isodb_results\representative_isotherms")

GAS_MOLAR_MASS_G_MOL = {
    "Ar": 39.948,
    "CF4": 88.0043,
    "CO2": 44.0095,
    "H2": 2.01588,
    "N2": 28.0134,
    "O2": 31.9988,
    "n-butane": 58.1222,
    "cyclopentane": 70.1329,
    "ethanol": 46.0684,
    "isobutane": 58.1222,
    "propane": 44.0956,
}


def safe_log_range(values: pd.Series) -> float:
    v = pd.to_numeric(values, errors="coerce")
    v = v[v > 0]
    if len(v) < 2:
        return 0.0
    return float(np.log10(v.max()) - np.log10(v.min()))


def curve_shape_metrics(g: pd.DataFrame) -> dict[str, float]:
    s = g.sort_values("pressure_bar")
    p = s["pressure_bar"].to_numpy(float)
    q = s["adsorption_mol_kg"].to_numpy(float)
    finite = np.isfinite(p) & np.isfinite(q) & (p > 0) & (q >= 0)
    p = p[finite]
    q = q[finite]
    if len(p) < 2:
        return {
            "negative_step_count": 0,
            "large_drop_count": 0,
            "zigzag_count": 0,
            "max_drop_fraction": 0.0,
            "smoothness_mad": 999.0,
        }
    dq = np.diff(q)
    max_q = max(float(np.nanmax(q)), 1e-9)
    negative_step_count = int(np.sum(dq < -max(0.03 * max_q, 0.05)))
    large_drop_count = int(np.sum(-dq > max(0.15 * max_q, 1.0)))
    max_drop_fraction = float(max(0.0, np.nanmax(-dq) / max_q)) if len(dq) else 0.0
    eps = max(0.02 * max_q, 0.02)
    signs = np.sign(dq[np.abs(dq) > eps])
    zigzag_count = int(np.sum(signs[1:] != signs[:-1])) if len(signs) >= 2 else 0
    if len(p) >= 5:
        y = np.log1p(q)
        smooth = pd.Series(y).rolling(5, center=True, min_periods=3).median().to_numpy()
        residual = np.abs(y - smooth)
        smoothness_mad = float(np.nanmedian(residual))
    else:
        smoothness_mad = 0.0
    return {
        "negative_step_count": negative_step_count,
        "large_drop_count": large_drop_count,
        "zigzag_count": zigzag_count,
        "max_drop_fraction": max_drop_fraction,
        "smoothness_mad": smoothness_mad,
    }


def load_qc_flags(qc_dir: Path) -> tuple[set[str], set[str]]:
    hard_point_iso: set[str] = set()
    bad_shape_iso: set[str] = set()
    point_path = qc_dir / "qc_flagged_points.csv"
    iso_path = qc_dir / "qc_flagged_isotherms.csv"
    if point_path.exists():
        p = pd.read_csv(point_path, low_memory=False)
        if "qc_severity" in p:
            hard_point_iso = set(p.loc[p["qc_severity"].eq("hard"), "nist_isotherm_basename"].astype(str))
    if iso_path.exists():
        s = pd.read_csv(iso_path, low_memory=False)
        if "nist_isotherm_basename" in s:
            hard_terms = "large_loading_drop|multiple_negative_steps|zigzag_loading|same_curve_duplicate_pressure_disagrees"
            bad_shape_iso = set(s.loc[s["qc_reasons"].astype(str).str.contains(hard_terms, regex=True), "nist_isotherm_basename"].astype(str))
    return hard_point_iso, bad_shape_iso


def build_curve_table(points: pd.DataFrame, qc_dir: Path, max_mass_kgkg: float) -> pd.DataFrame:
    hard_point_iso, bad_shape_iso = load_qc_flags(qc_dir)
    d = points.copy()
    for col in ["pressure_bar", "adsorption_mol_kg", "temperature_K"]:
        d[col] = pd.to_numeric(d[col], errors="coerce")
    d["mass_loading_kg_kg"] = d["adsorption_mol_kg"] * d["gas"].map(GAS_MOLAR_MASS_G_MOL) / 1000.0
    d["point_basic_ok"] = (
        d["pressure_bar"].gt(0)
        & d["adsorption_mol_kg"].ge(0)
        & d["temperature_K"].between(50, 500)
        & d["pressure_conversion_status"].eq("ok")
        & d["adsorption_conversion_status"].eq("ok")
        & d["mass_loading_kg_kg"].le(max_mass_kgkg)
    )

    rows = []
    for iso, g in d.groupby("nist_isotherm_basename", dropna=False):
        metrics = curve_shape_metrics(g)
        valid_points = int(g["point_basic_ok"].sum())
        total_points = int(len(g))
        valid_fraction = valid_points / max(total_points, 1)
        q = g.loc[g["point_basic_ok"], "adsorption_mol_kg"]
        p = g.loc[g["point_basic_ok"], "pressure_bar"]
        temp = float(g["temperature_K"].dropna().median()) if g["temperature_K"].notna().any() else np.nan
        basis = str(g["adsorption_basis"].dropna().iloc[0]) if g["adsorption_basis"].notna().any() else "unknown"
        pressure_basis = str(g["pressure_basis"].dropna().iloc[0]) if g["pressure_basis"].notna().any() else "unknown"
        match_grade = str(g["match_grade"].dropna().iloc[0]) if g["match_grade"].notna().any() else ""
        doi = str(g["experimental_doi"].dropna().iloc[0]) if g["experimental_doi"].notna().any() else ""
        hard_fail = str(iso) in hard_point_iso
        shape_fail = str(iso) in bad_shape_iso

        score = 0.0
        score += 35.0 * valid_fraction
        score += min(valid_points, 30) * 0.8
        score += min(safe_log_range(p), 4.0) * 4.0
        score += {"A": 8.0, "B": 5.0, "C": 1.0}.get(match_grade, 0.0)
        score += 4.0 if basis.lower() not in {"unknown", "", "nan"} else 0.0
        score += 2.0 if pressure_basis.lower() not in {"unknown", "", "nan"} else 0.0
        score += 3.0 if doi and doi.lower() != "nan" else 0.0
        score -= 80.0 if hard_fail else 0.0
        score -= 45.0 if shape_fail else 0.0
        score -= 12.0 * metrics["large_drop_count"]
        score -= 5.0 * metrics["negative_step_count"]
        score -= 2.0 * metrics["zigzag_count"]
        score -= min(metrics["smoothness_mad"], 2.0) * 8.0

        reasons = []
        if hard_fail:
            reasons.append("reject: hard point QC flag")
        if shape_fail:
            reasons.append("reject/rank-down: nonmonotonic or zigzag curve QC flag")
        if valid_fraction >= 0.98:
            reasons.append("nearly all points converted and physically plausible")
        if metrics["large_drop_count"] == 0 and metrics["negative_step_count"] == 0:
            reasons.append("monotonicity check passed")
        if valid_points >= 10:
            reasons.append(f"{valid_points} usable points")
        if safe_log_range(p) >= 1:
            reasons.append(f"pressure coverage {safe_log_range(p):.2f} decades")
        if match_grade:
            reasons.append(f"match grade {match_grade}")
        if doi and doi.lower() != "nan":
            reasons.append(f"DOI {doi}")

        rows.append(
            {
                "nist_isotherm_basename": iso,
                "cif_file": g["cif_file"].iloc[0],
                "gas": g["gas"].iloc[0],
                "temperature_K": temp,
                "nist_material_name": g["nist_material_name"].iloc[0],
                "nist_material_hashkey": g["nist_material_hashkey"].iloc[0],
                "experimental_doi": doi,
                "match_grade": match_grade,
                "adsorption_basis": basis,
                "pressure_basis": pressure_basis,
                "total_points": total_points,
                "valid_points": valid_points,
                "valid_fraction": valid_fraction,
                "pressure_min_bar": float(p.min()) if len(p) else np.nan,
                "pressure_max_bar": float(p.max()) if len(p) else np.nan,
                "pressure_log10_range": safe_log_range(p),
                "loading_min_molkg": float(q.min()) if len(q) else np.nan,
                "loading_max_molkg": float(q.max()) if len(q) else np.nan,
                "hard_point_qc_fail": hard_fail,
                "shape_qc_fail": shape_fail,
                **metrics,
                "representative_score": score,
                "selection_reasons": "; ".join(reasons),
            }
        )
    return pd.DataFrame(rows)


def add_consensus(curves: pd.DataFrame, points: pd.DataFrame) -> pd.DataFrame:
    """Add a curve-level agreement score against curves for the same CIF/gas/temp."""
    d = points.copy()
    d["temperature_bin_K"] = pd.to_numeric(d["temperature_K"], errors="coerce").round(0)
    d["logp_bin"] = np.log10(pd.to_numeric(d["pressure_bar"], errors="coerce")).round(2)
    d = d[d["pressure_bar"].gt(0) & d["adsorption_mol_kg"].ge(0)].copy()
    med = (
        d.groupby(["cif_file", "gas", "temperature_bin_K", "logp_bin"])["adsorption_mol_kg"]
        .median()
        .rename("consensus_median_molkg")
        .reset_index()
    )
    dd = d.merge(med, on=["cif_file", "gas", "temperature_bin_K", "logp_bin"], how="left")
    dd["consensus_rel_abs_dev"] = (
        (dd["adsorption_mol_kg"] - dd["consensus_median_molkg"]).abs()
        / dd["consensus_median_molkg"].clip(lower=1e-9)
    )
    agree = dd.groupby("nist_isotherm_basename")["consensus_rel_abs_dev"].median().rename("median_consensus_rel_abs_dev")
    out = curves.merge(agree, on="nist_isotherm_basename", how="left")
    out["median_consensus_rel_abs_dev"] = out["median_consensus_rel_abs_dev"].fillna(0.0)
    out["representative_score"] = out["representative_score"] - np.minimum(out["median_consensus_rel_abs_dev"], 5.0) * 6.0
    out["selection_reasons"] = out["selection_reasons"] + out["median_consensus_rel_abs_dev"].map(
        lambda x: f"; median deviation from same-T/P consensus {x:.2f}"
    )
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--points", type=Path, default=DEFAULT_POINTS)
    parser.add_argument("--qc-dir", type=Path, default=DEFAULT_QC)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--max-mass-kgkg", type=float, default=3.0)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    points = pd.read_csv(args.points, low_memory=False)
    curves = build_curve_table(points, args.qc_dir, args.max_mass_kgkg)
    curves = add_consensus(curves, points)

    curves = curves.sort_values(["cif_file", "gas", "representative_score"], ascending=[True, True, False])
    curves["rank_within_cif_gas"] = curves.groupby(["cif_file", "gas"]).cumcount() + 1
    selected = curves[curves["rank_within_cif_gas"].eq(1)].copy()
    selected["auto_decision"] = np.where(
        selected["hard_point_qc_fail"] | selected["shape_qc_fail"] | (selected["valid_points"] < 4),
        "best_available_but_manual_review_required",
        "selected_representative",
    )
    selected_names = set(selected["nist_isotherm_basename"].astype(str))
    selected_points = points[points["nist_isotherm_basename"].astype(str).isin(selected_names)].copy()

    curves.to_csv(args.out / "candidate_isotherm_scores.csv", index=False, encoding="utf-8-sig")
    selected.to_csv(args.out / "selected_representative_isotherms.csv", index=False, encoding="utf-8-sig")
    selected_points.to_csv(args.out / "selected_representative_points.csv", index=False, encoding="utf-8-sig")

    summary = {
        "candidate_isotherms": int(len(curves)),
        "selected_cif_gas_pairs": int(len(selected)),
        "selected_points": int(len(selected_points)),
        "manual_review_required_selected": int(selected["auto_decision"].eq("best_available_but_manual_review_required").sum()),
    }
    pd.Series(summary).to_csv(args.out / "selection_summary.csv", header=["value"], encoding="utf-8-sig")
    print(pd.Series(summary).to_string())
    print(f"Wrote outputs to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

