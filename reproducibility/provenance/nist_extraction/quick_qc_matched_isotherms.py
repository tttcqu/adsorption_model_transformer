#!/usr/bin/env python
"""Quick QC tables for matched NIST-ISODB isotherms."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


ROOT = Path(r"E:\raspadata\totalset_all\nist_isodb_results")


def main() -> None:
    points_path = ROOT / "matched_isotherm_points.csv"
    summary_path = ROOT / "matched_isotherm_summary.csv"

    p = pd.read_csv(points_path)
    s = pd.read_csv(summary_path)

    for col in ["pressure_bar", "adsorption_mol_kg", "temperature_K"]:
        p[col] = pd.to_numeric(p[col], errors="coerce")

    bad_mask = (
        p["pressure_bar"].isna()
        | p["adsorption_mol_kg"].isna()
        | (p["pressure_bar"] <= 0)
        | (p["adsorption_mol_kg"] < 0)
        | (p["adsorption_mol_kg"] > 80)
        | (p["temperature_K"] < 50)
        | (p["temperature_K"] > 500)
        | p["adsorption_basis"].fillna("unknown").eq("unknown")
        | p["pressure_conversion_status"].ne("ok")
        | p["adsorption_conversion_status"].ne("ok")
    )
    bad = p.loc[bad_mask].copy()
    bad.to_csv(ROOT / "quick_suspicious_points.csv", index=False, encoding="utf-8-sig")

    jump_rows = []
    for iso, g in p.sort_values(["nist_isotherm_basename", "pressure_bar"]).groupby("nist_isotherm_basename"):
        g = g.copy()
        q = g["adsorption_mol_kg"]
        pr = g["pressure_bar"]
        if len(g) < 4:
            continue
        if pr.diff().dropna().lt(0).any():
            jump_rows.append({"nist_isotherm_basename": iso, "reason": "pressure_not_monotonic"})
        max_q = max(1.0, q.max(skipna=True))
        if q.diff().dropna().lt(-0.2 * max_q).any():
            jump_rows.append({"nist_isotherm_basename": iso, "reason": "large_loading_drop"})

    jump = pd.DataFrame(jump_rows)
    jump.to_csv(ROOT / "quick_suspicious_isotherms.csv", index=False, encoding="utf-8-sig")

    grade_counts = s["match_grade"].value_counts(dropna=False).rename_axis("match_grade").reset_index(name="isotherms")
    grade_counts.to_csv(ROOT / "quick_match_grade_counts.csv", index=False, encoding="utf-8-sig")

    basis_counts = (
        p.groupby(["gas", "adsorption_basis"], dropna=False)
        .size()
        .reset_index(name="points")
        .sort_values(["gas", "points"], ascending=[True, False])
    )
    basis_counts.to_csv(ROOT / "quick_basis_counts.csv", index=False, encoding="utf-8-sig")

    top_extreme = (
        p.sort_values("adsorption_mol_kg", ascending=False)
        .head(200)
        [[
            "gas",
            "nist_material_name",
            "nist_isotherm_basename",
            "temperature_K",
            "pressure_bar",
            "adsorption_mol_kg",
            "adsorption_unit",
            "match_grade",
            "match_evidence",
            "cif_file",
        ]]
    )
    top_extreme.to_csv(ROOT / "quick_highest_loadings.csv", index=False, encoding="utf-8-sig")

    print("QC outputs written to:", ROOT)
    print("matched points:", len(p))
    print("matched isotherms:", len(s))
    print("suspicious points:", len(bad))
    print("suspicious isotherm flags:", len(jump))
    print("\nMatch grades:")
    print(grade_counts.to_string(index=False))
    print("\nTop basis counts:")
    print(basis_counts.head(20).to_string(index=False))


if __name__ == "__main__":
    main()
