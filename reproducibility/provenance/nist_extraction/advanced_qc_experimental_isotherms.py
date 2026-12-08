#!/usr/bin/env python
"""Advanced QC for matched NIST experimental isotherms.

The script is intentionally conservative: it never edits the source extraction
files. It writes point-level, isotherm-level, and material-gas-level flags that
can be used for manual review or for a stricter training subset.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_POINTS = Path(r"E:\raspadata\totalset_all\nist_isodb_results\matched_isotherm_points.csv")
DEFAULT_OUT = Path(r"E:\raspadata\totalset_all\nist_isodb_results\advanced_qc")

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


def rel_spread(vals: pd.Series) -> float:
    arr = pd.to_numeric(vals, errors="coerce").dropna().to_numpy(float)
    if len(arr) < 2:
        return np.nan
    med = np.nanmedian(arr)
    if med <= 0 or not np.isfinite(med):
        return np.nan
    return float((np.nanmax(arr) - np.nanmin(arr)) / med)


def add_flag(flags: dict[int, list[str]], idxs, reason: str) -> None:
    for idx in idxs:
        flags.setdefault(int(idx), []).append(reason)


def point_qc(df: pd.DataFrame, max_mass_kgkg: float) -> pd.DataFrame:
    flags: dict[int, list[str]] = {}
    d = df.copy()
    d["mass_loading_kg_kg"] = d["adsorption_mol_kg"] * d["gas"].map(GAS_MOLAR_MASS_G_MOL) / 1000.0

    add_flag(flags, d.index[d["pressure_bar"].isna() | d["adsorption_mol_kg"].isna()], "nonfinite_converted_value")
    add_flag(flags, d.index[d["pressure_bar"].le(0)], "nonpositive_pressure")
    add_flag(flags, d.index[d["adsorption_mol_kg"].lt(0)], "negative_loading")
    add_flag(flags, d.index[~d["temperature_K"].between(50, 500)], "temperature_outside_50_500K")
    add_flag(flags, d.index[d["pressure_conversion_status"].ne("ok")], "pressure_conversion_not_ok")
    add_flag(flags, d.index[d["adsorption_conversion_status"].ne("ok")], "adsorption_conversion_not_ok")
    add_flag(flags, d.index[d["mass_loading_kg_kg"].gt(max_mass_kgkg)], f"mass_loading_gt_{max_mass_kgkg:g}_kgkg")

    # Robust within-isotherm point outliers in log loading vs log pressure.
    for iso, g in d.sort_values("pressure_bar").groupby("nist_isotherm_basename", dropna=False):
        good = g[g["pressure_bar"].gt(0) & g["adsorption_mol_kg"].ge(0)].copy()
        if len(good) < 6:
            continue
        x = np.log10(good["pressure_bar"].to_numpy(float))
        y = np.log1p(good["adsorption_mol_kg"].to_numpy(float))
        # Local median residual with a 5-point window.
        smooth = pd.Series(y).rolling(5, center=True, min_periods=3).median().to_numpy()
        residual = np.abs(y - smooth)
        med = np.nanmedian(residual)
        mad = np.nanmedian(np.abs(residual - med))
        threshold = max(0.75, med + 8.0 * max(mad, 1e-6))
        bad = good.index[residual > threshold]
        add_flag(flags, bad, "local_curve_outlier")

    rows = []
    for idx, reasons in flags.items():
        row = d.loc[idx].to_dict()
        row["qc_reasons"] = ";".join(sorted(set(reasons)))
        row["qc_severity"] = "hard" if any(
            r.startswith(("mass_loading_gt", "negative", "nonpositive", "nonfinite", "temperature_", "pressure_conversion", "adsorption_conversion"))
            for r in reasons
        ) else "soft"
        rows.append(row)
    return pd.DataFrame(rows)


def isotherm_qc(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for iso, g0 in df.groupby("nist_isotherm_basename", dropna=False):
        g = g0.sort_values("pressure_bar").copy()
        reasons = []
        p = g["pressure_bar"].to_numpy(float)
        q = g["adsorption_mol_kg"].to_numpy(float)
        finite = np.isfinite(p) & np.isfinite(q)
        p = p[finite]
        q = q[finite]
        if len(p) < 3:
            reasons.append("too_few_points")
        if len(p) >= 2 and np.any(np.diff(p) < 0):
            reasons.append("pressure_not_monotonic_after_sort_unexpected")
        if len(p) >= 4:
            max_q = max(float(np.nanmax(q)), 1e-9)
            drops = -np.diff(q)
            large_drop_count = int(np.sum(drops > max(0.15 * max_q, 1.0)))
            any_negative_slope = int(np.sum(np.diff(q) < -max(0.03 * max_q, 0.05)))
            if large_drop_count:
                reasons.append("large_loading_drop")
            if any_negative_slope >= 2:
                reasons.append("multiple_negative_steps")
            # Zigzag: direction changes in loading increments after ignoring tiny steps.
            dq = np.diff(q)
            eps = max(0.02 * max_q, 0.02)
            signs = np.sign(dq[np.abs(dq) > eps])
            if len(signs) >= 4 and np.sum(signs[1:] != signs[:-1]) >= 3:
                reasons.append("zigzag_loading")
            # Duplicate / near duplicate pressures disagreeing strongly.
            tmp = g.copy()
            tmp["logp_bin"] = np.log10(tmp["pressure_bar"]).round(3)
            duplicate_spreads = tmp.groupby("logp_bin")["adsorption_mol_kg"].apply(rel_spread)
            if duplicate_spreads.max(skipna=True) > 0.5:
                reasons.append("same_curve_duplicate_pressure_disagrees")
        if reasons:
            rows.append(
                {
                    "nist_isotherm_basename": iso,
                    "cif_file": g0["cif_file"].iloc[0],
                    "gas": g0["gas"].iloc[0],
                    "nist_material_name": g0["nist_material_name"].iloc[0],
                    "experimental_doi": g0["experimental_doi"].iloc[0],
                    "temperature_K": g0["temperature_K"].iloc[0],
                    "points": int(len(g0)),
                    "pressure_min_bar": float(g0["pressure_bar"].min()),
                    "pressure_max_bar": float(g0["pressure_bar"].max()),
                    "loading_min_molkg": float(g0["adsorption_mol_kg"].min()),
                    "loading_max_molkg": float(g0["adsorption_mol_kg"].max()),
                    "qc_reasons": ";".join(reasons),
                }
            )
    return pd.DataFrame(rows)


def material_gas_qc(df: pd.DataFrame, max_cross_rel_spread: float) -> pd.DataFrame:
    rows = []
    d = df[df["pressure_bar"].gt(0) & df["adsorption_mol_kg"].ge(0)].copy()
    d["temp_bin_K"] = d["temperature_K"].round(0)
    d["logp_bin"] = np.log10(d["pressure_bar"]).round(2)
    for (cif, gas, temp), g in d.groupby(["cif_file", "gas", "temp_bin_K"], dropna=False):
        if g["nist_isotherm_basename"].nunique() < 2:
            continue
        spreads = []
        worst = None
        for logp, b in g.groupby("logp_bin"):
            if b["nist_isotherm_basename"].nunique() < 2:
                continue
            s = rel_spread(b["adsorption_mol_kg"])
            if np.isfinite(s):
                spreads.append(s)
                if worst is None or s > worst["rel_spread"]:
                    worst = {
                        "pressure_bin_bar": float(10 ** logp),
                        "rel_spread": float(s),
                        "loading_min_molkg": float(b["adsorption_mol_kg"].min()),
                        "loading_max_molkg": float(b["adsorption_mol_kg"].max()),
                        "isotherms_in_bin": int(b["nist_isotherm_basename"].nunique()),
                    }
        if not spreads:
            continue
        max_spread = float(np.nanmax(spreads))
        if max_spread >= max_cross_rel_spread:
            rows.append(
                {
                    "cif_file": cif,
                    "gas": gas,
                    "temperature_bin_K": temp,
                    "nist_material_name": g["nist_material_name"].iloc[0],
                    "isotherms": int(g["nist_isotherm_basename"].nunique()),
                    "points": int(len(g)),
                    "overlap_bins": int(len(spreads)),
                    "median_rel_spread": float(np.nanmedian(spreads)),
                    "max_rel_spread": max_spread,
                    **(worst or {}),
                    "qc_reasons": "cross_isotherm_same_TP_disagreement",
                }
            )
    return pd.DataFrame(rows).sort_values("max_rel_spread", ascending=False)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--points", type=Path, default=DEFAULT_POINTS)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--max-mass-kgkg", type=float, default=3.0)
    parser.add_argument("--max-cross-rel-spread", type=float, default=1.0, help="flag if max same-T/P relative spread exceeds this value")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.points, low_memory=False)
    for col in ["pressure_bar", "adsorption_mol_kg", "temperature_K"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    point_flags = point_qc(df, args.max_mass_kgkg)
    iso_flags = isotherm_qc(df)
    mg_flags = material_gas_qc(df, args.max_cross_rel_spread)

    point_flags.to_csv(args.out / "qc_flagged_points.csv", index=False, encoding="utf-8-sig")
    iso_flags.to_csv(args.out / "qc_flagged_isotherms.csv", index=False, encoding="utf-8-sig")
    mg_flags.to_csv(args.out / "qc_cross_isotherm_disagreement.csv", index=False, encoding="utf-8-sig")

    flagged_iso_names = set(iso_flags.get("nist_isotherm_basename", pd.Series(dtype=str)).astype(str))
    hard_point_iso = set(
        point_flags.loc[point_flags.get("qc_severity", pd.Series(dtype=str)).eq("hard"), "nist_isotherm_basename"].astype(str)
    ) if len(point_flags) else set()
    review = df[
        df["nist_isotherm_basename"].astype(str).isin(flagged_iso_names | hard_point_iso)
    ].copy()
    review.to_csv(args.out / "qc_manual_review_points_for_flagged_isotherms.csv", index=False, encoding="utf-8-sig")

    clean = df[
        ~df["nist_isotherm_basename"].astype(str).isin(flagged_iso_names | hard_point_iso)
    ].copy()
    clean.to_csv(args.out / "qc_conservative_clean_points.csv", index=False, encoding="utf-8-sig")

    summary = {
        "total_points": int(len(df)),
        "point_flag_rows": int(len(point_flags)),
        "isotherm_flag_rows": int(len(iso_flags)),
        "cross_isotherm_disagreement_rows": int(len(mg_flags)),
        "manual_review_points": int(len(review)),
        "conservative_clean_points": int(len(clean)),
    }
    pd.Series(summary).to_csv(args.out / "qc_summary.csv", header=["value"], encoding="utf-8-sig")
    print(pd.Series(summary).to_string())
    print(f"Wrote QC outputs to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

