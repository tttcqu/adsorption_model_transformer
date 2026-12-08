#!/usr/bin/env python
"""Conservative, multi-isotherm curation of matched NIST CO2/H2/N2 data.

The original extraction is read-only. Every source curve is retained in an
audit table; suspicious records are flagged for review rather than silently
discarded. Only explicit NIST simulation/model categories and confirmed
multicomponent records are excluded from the experimental-candidate exports.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


DEFAULT_ROOT = Path(r"E:\raspadata\totalset_all\nist_isodb_results")
DEFAULT_OUT = DEFAULT_ROOT / "reclean_co2_h2_n2_v1"
TARGET_GASES = {"CO2", "H2", "N2"}


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig", low_memory=False)


def finite_number(value: Any) -> float:
    value = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    return float(value) if pd.notna(value) and np.isfinite(value) else np.nan


def json_curve_metadata(path_value: Any) -> dict[str, Any]:
    path = Path(str(path_value))
    result: dict[str, Any] = {
        "json_category": "missing",
        "json_composition_type": "",
        "json_isotherm_type": "",
        "json_article_source": "",
        "json_adsorbate_count": np.nan,
        "json_adsorbates": "",
        "json_species_identifiers": "",
        "json_species_count": np.nan,
        "json_parse_status": "ok",
    }
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception as exc:
        result["json_parse_status"] = f"error:{type(exc).__name__}:{exc}"
        return result

    category = str(data.get("category") or "").strip().lower()
    result["json_category"] = category or "missing"
    result["json_composition_type"] = str(data.get("compositionType") or "")
    result["json_isotherm_type"] = str(data.get("isotherm_type") or "")
    result["json_article_source"] = str(data.get("articleSource") or "")

    adsorbates = data.get("adsorbates")
    if not isinstance(adsorbates, list):
        adsorbates = [adsorbates] if isinstance(adsorbates, dict) else []
    result["json_adsorbate_count"] = len(adsorbates)
    labels = []
    for item in adsorbates:
        if isinstance(item, dict):
            labels.append(str(item.get("name") or item.get("InChIKey") or ""))
        elif item is not None:
            labels.append(str(item))
    result["json_adsorbates"] = " | ".join(x for x in labels if x)

    species = set()
    points = data.get("isotherm_data")
    if isinstance(points, list):
        for point in points:
            if not isinstance(point, dict):
                continue
            species_data = point.get("species_data")
            if not isinstance(species_data, list):
                continue
            for component in species_data:
                if not isinstance(component, dict):
                    continue
                identifier = component.get("InChIKey") or component.get("name")
                if identifier:
                    species.add(str(identifier))
    result["json_species_identifiers"] = " | ".join(sorted(species))
    result["json_species_count"] = len(species)
    return result


def source_class(category: str) -> str:
    category = str(category or "missing").strip().lower()
    if category in {"sim", "simulation", "simulated", "mod", "model"}:
        return "explicit_nonexperimental"
    if category in {"exp", "experimental"}:
        return "confirmed_experimental_category"
    return "source_category_unclassified"


def add_flag(flags: list[str], condition: bool, label: str) -> None:
    if condition:
        flags.append(label)


def build_curve_records(points: pd.DataFrame, summary: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    summary = summary.drop_duplicates("nist_isotherm_file").copy()
    summary = summary[summary["gas"].isin(TARGET_GASES)].copy()
    points = points[points["gas"].isin(TARGET_GASES)].copy()
    metadata = {
        str(row["nist_isotherm_file"]): json_curve_metadata(row["nist_isotherm_file"])
        for _, row in summary.iterrows()
    }

    curve_rows: list[dict[str, Any]] = []
    point_groups = {str(k): g.copy() for k, g in points.groupby("nist_isotherm_file", dropna=False)}
    duplicate_fingerprints: dict[str, list[dict[str, Any]]] = {}

    for _, s in summary.iterrows():
        key = str(s["nist_isotherm_file"])
        g = point_groups.get(key, pd.DataFrame()).copy()
        jmeta = metadata[key]
        p = pd.to_numeric(g.get("pressure_bar", pd.Series(dtype=float)), errors="coerce").to_numpy(float)
        q = pd.to_numeric(g.get("adsorption_mol_kg", pd.Series(dtype=float)), errors="coerce").to_numpy(float)
        t = finite_number(s.get("temperature_K"))
        basis = str(s.get("adsorption_basis") or "unknown").strip().lower()
        pressure_basis = str(s.get("pressure_basis") or "unknown").strip().lower()
        source = source_class(jmeta["json_category"])
        point_source_count = int(jmeta["json_species_count"]) if pd.notna(jmeta["json_species_count"]) else 0
        ads_count = int(jmeta["json_adsorbate_count"]) if pd.notna(jmeta["json_adsorbate_count"]) else 0
        single_component = ads_count == 1 and point_source_count <= 1
        grade = str(s.get("match_grade") or "").strip().upper()

        p_status = g.get("pressure_conversion_status", pd.Series(index=g.index, dtype=object)).astype(str)
        q_status = g.get("adsorption_conversion_status", pd.Series(index=g.index, dtype=object)).astype(str)
        numeric_ok = (
            np.isfinite(p) & (p > 0) & np.isfinite(q) & (q >= 0)
            & p_status.eq("ok").to_numpy() & q_status.eq("ok").to_numpy()
            & np.isfinite(t) & (t > 0)
        ) if len(g) else np.array([], dtype=bool)
        valid = g.loc[numeric_ok].copy() if len(g) else g
        vp = pd.to_numeric(valid.get("pressure_bar", pd.Series(dtype=float)), errors="coerce").to_numpy(float)
        vq = pd.to_numeric(valid.get("adsorption_mol_kg", pd.Series(dtype=float)), errors="coerce").to_numpy(float)
        order = np.argsort(vp, kind="stable") if len(vp) else np.array([], dtype=int)
        vp = vp[order] if len(vp) else vp
        vq = vq[order] if len(vq) else vq
        n_unique_p = int(pd.Series(vp).nunique()) if len(vp) else 0
        duplicate_pressure_count = int(len(vp) - n_unique_p)
        conflicting_duplicate_pressure = False
        if len(vp):
            tmp = pd.DataFrame({"p": vp, "q": vq})
            conflicting_duplicate_pressure = bool(
                (tmp.groupby("p", dropna=False)["q"].nunique() > 1).any()
            )
        dq = np.diff(vq) if len(vq) > 1 else np.array([], dtype=float)
        negative_steps = int(np.sum(dq < 0))
        max_drop = float(np.max(-dq[dq < 0])) if np.any(dq < 0) else 0.0
        max_q = float(np.max(vq)) if len(vq) else np.nan
        monotonicity_interpretation = (
            "absolute_uptake_declines_flag_only" if basis == "absolute"
            else "excess_uptake_not_assumed_monotonic" if basis == "excess"
            else "basis_unknown_no_monotonic_exclusion"
        )

        flags: list[str] = []
        add_flag(flags, jmeta["json_parse_status"] != "ok", "raw_json_unreadable")
        add_flag(flags, source == "source_category_unclassified", "source_category_missing_or_unrecognized")
        add_flag(flags, not single_component, "single_component_not_confirmed_from_raw_json")
        add_flag(flags, grade not in {"A", "B"}, "structure_match_not_A_or_B")
        add_flag(flags, basis == "unknown", "adsorption_basis_unknown")
        add_flag(flags, pressure_basis == "unknown", "pressure_basis_unknown")
        add_flag(flags, int(numeric_ok.sum()) != len(g), "one_or_more_points_not_numerically_usable")
        add_flag(flags, n_unique_p < 4, "fewer_than_four_unique_convertible_pressures_shape_limited")
        add_flag(flags, duplicate_pressure_count > 0, "duplicate_convertible_pressures")
        add_flag(flags, conflicting_duplicate_pressure, "duplicate_pressure_has_different_uptake")
        add_flag(flags, basis == "absolute" and negative_steps > 0, "absolute_loading_has_downsteps_review_only")

        if source == "explicit_nonexperimental":
            disposition = "exclude_explicit_simulation_or_model"
        elif not single_component:
            disposition = "exclude_or_review_component_count"
        elif grade not in {"A", "B"}:
            disposition = "retain_raw_manual_structure_match"
        elif source == "confirmed_experimental_category":
            disposition = "confirmed_experimental_candidate"
        else:
            disposition = "provisional_candidate_source_category_unclassified"

        # A full-precision signature is only used to flag exact duplicate records;
        # duplicates remain in all audit exports and are not averaged or deleted.
        hkey = str(s.get("nist_material_hashkey") or s.get("nist_material_name") or "")
        doi = str(s.get("experimental_doi") or "")
        fingerprint = ""
        if len(vp) >= 2 and len(vp) == len(vq) and n_unique_p >= 2:
            signature_payload = {
                "material": hkey,
                "gas": str(s.get("gas")),
                "temperature_K": t,
                "adsorption_basis": basis,
                "pressure_basis": pressure_basis,
                "p": [float(x) for x in vp],
                "q": [float(x) for x in vq],
            }
            fingerprint = hashlib.sha256(
                json.dumps(signature_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest()
            duplicate_fingerprints.setdefault(fingerprint, []).append(
                {"nist_isotherm_file": key, "nist_isotherm_basename": s.get("nist_isotherm_basename"), "experimental_doi": doi}
            )

        row = s.to_dict()
        row.update(jmeta)
        row.update(
            {
                "curve_id": hashlib.sha1(key.encode("utf-8")).hexdigest()[:16],
                "source_class": source,
                "single_component_confirmed": single_component,
                "match_grade_normalized": grade,
                "curve_disposition": disposition,
                "raw_point_count": int(len(g)),
                "numerically_usable_point_count": int(numeric_ok.sum()),
                "unique_convertible_pressure_count": n_unique_p,
                "convertible_point_fraction": float(numeric_ok.mean()) if len(g) else 0.0,
                "pressure_min_bar_converted": float(np.min(vp)) if len(vp) else np.nan,
                "pressure_max_bar_converted": float(np.max(vp)) if len(vp) else np.nan,
                "loading_min_mol_kg_converted": float(np.min(vq)) if len(vq) else np.nan,
                "loading_max_mol_kg_converted": max_q,
                "duplicate_pressure_extra_rows": duplicate_pressure_count,
                "duplicate_pressure_conflict": conflicting_duplicate_pressure,
                "absolute_basis_downstep_count": negative_steps if basis == "absolute" else np.nan,
                "absolute_basis_max_downstep_mol_kg": max_drop if basis == "absolute" else np.nan,
                "monotonicity_interpretation": monotonicity_interpretation,
                "curve_qc_flags": ";".join(flags),
                "exact_payload_fingerprint": fingerprint,
            }
        )
        curve_rows.append(row)

    curves = pd.DataFrame(curve_rows)
    dup_rows = []
    for fingerprint, records in duplicate_fingerprints.items():
        if len(records) < 2:
            continue
        dup_rows.append(
            {
                "exact_payload_fingerprint": fingerprint,
                "duplicate_record_count": len(records),
                "records": " | ".join(str(x["nist_isotherm_basename"]) for x in records),
                "dois": " | ".join(sorted(set(str(x["experimental_doi"]) for x in records))),
                "nist_isotherm_files": " | ".join(str(x["nist_isotherm_file"]) for x in records),
            }
        )

    # Propagate source and curve-level QC fields back to every original point.
    add_cols = [
        "nist_isotherm_file", "curve_id", "json_category", "json_composition_type",
        "json_isotherm_type", "json_article_source", "json_adsorbate_count",
        "json_adsorbates", "json_species_identifiers", "json_species_count",
        "json_parse_status", "source_class", "single_component_confirmed",
        "curve_disposition", "curve_qc_flags", "exact_payload_fingerprint",
    ]
    point_audit = points.merge(curves[add_cols], on="nist_isotherm_file", how="left", suffixes=("", "_curve"))
    point_flags = []
    for _, row in point_audit.iterrows():
        flags: list[str] = []
        p = finite_number(row.get("pressure_bar"))
        q = finite_number(row.get("adsorption_mol_kg"))
        t = finite_number(row.get("temperature_K"))
        add_flag(flags, str(row.get("pressure_conversion_status")) != "ok", "pressure_conversion_not_ok")
        add_flag(flags, str(row.get("adsorption_conversion_status")) != "ok", "adsorption_conversion_not_ok")
        add_flag(flags, not np.isfinite(p), "pressure_not_finite")
        add_flag(flags, np.isfinite(p) and p <= 0, "pressure_not_positive")
        add_flag(flags, not np.isfinite(q), "loading_not_finite")
        add_flag(flags, np.isfinite(q) and q < 0, "loading_negative")
        add_flag(flags, not np.isfinite(t) or t <= 0, "temperature_missing_or_nonpositive")
        add_flag(flags, row.get("source_class") == "explicit_nonexperimental", "explicit_nonexperimental_source")
        add_flag(flags, row.get("source_class") == "source_category_unclassified", "source_category_unclassified")
        add_flag(flags, row.get("adsorption_basis") == "unknown", "adsorption_basis_unknown")
        add_flag(flags, row.get("pressure_basis") == "unknown", "pressure_basis_unknown")
        point_flags.append(";".join(flags))
    point_audit["point_qc_flags"] = point_flags
    point_audit["point_numerically_usable"] = point_audit["point_qc_flags"].map(
        lambda x: not any(term in x for term in [
            "pressure_conversion_not_ok", "adsorption_conversion_not_ok", "pressure_not_finite",
            "pressure_not_positive", "loading_not_finite", "loading_negative", "temperature_missing_or_nonpositive",
        ])
    )
    return curves, point_audit, pd.DataFrame(dup_rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--points", type=Path, default=DEFAULT_ROOT / "matched_isotherm_points.csv")
    parser.add_argument("--summary", type=Path, default=DEFAULT_ROOT / "matched_isotherm_summary.csv")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    points = read_csv(args.points)
    summary = read_csv(args.summary)
    curves, point_audit, duplicates = build_curve_records(points, summary)

    nonexperimental = curves["source_class"].eq("explicit_nonexperimental")
    experimental_or_provisional = ~nonexperimental
    confirmed = curves["source_class"].eq("confirmed_experimental_category")
    pure = curves["single_component_confirmed"].fillna(False)
    matched = curves["match_grade_normalized"].isin({"A", "B"})
    candidate_names = set(curves.loc[experimental_or_provisional & pure, "nist_isotherm_file"].astype(str))
    confirmed_names = set(curves.loc[confirmed & pure, "nist_isotherm_file"].astype(str))
    nonexperimental_names = set(curves.loc[nonexperimental, "nist_isotherm_file"].astype(str))

    curves.to_csv(args.out / "curve_audit.csv", index=False, encoding="utf-8-sig")
    point_audit.to_csv(args.out / "point_audit.csv.gz", index=False, encoding="utf-8-sig", compression="gzip")
    point_audit[point_audit["nist_isotherm_file"].astype(str).isin(candidate_names)].to_csv(
        args.out / "all_experimental_candidates_points.csv.gz", index=False, encoding="utf-8-sig", compression="gzip"
    )
    point_audit[point_audit["nist_isotherm_file"].astype(str).isin(confirmed_names)].to_csv(
        args.out / "confirmed_category_exp_points.csv.gz", index=False, encoding="utf-8-sig", compression="gzip"
    )
    point_audit[point_audit["nist_isotherm_file"].astype(str).isin(nonexperimental_names)].to_csv(
        args.out / "explicit_sim_model_points_for_audit.csv.gz", index=False, encoding="utf-8-sig", compression="gzip"
    )
    review_curves = curves[
        curves["curve_qc_flags"].astype(str).ne("")
        | curves["source_class"].eq("source_category_unclassified")
        | ~curves["single_component_confirmed"].fillna(False)
        | ~curves["match_grade_normalized"].isin({"A", "B"})
    ].copy()
    review_curves.to_csv(args.out / "manual_review_curves.csv", index=False, encoding="utf-8-sig")
    duplicates.to_csv(args.out / "exact_duplicate_curve_groups.csv", index=False, encoding="utf-8-sig")

    stats = []
    for gas, group in curves.groupby("gas"):
        point_g = point_audit[point_audit["gas"].eq(gas)]
        for source_name, source_mask in [
            ("confirmed_experimental_category", group["source_class"].eq("confirmed_experimental_category")),
            ("source_category_unclassified", group["source_class"].eq("source_category_unclassified")),
            ("explicit_nonexperimental", group["source_class"].eq("explicit_nonexperimental")),
        ]:
            selected = group[source_mask]
            files = set(selected["nist_isotherm_file"].astype(str))
            ps = point_g[point_g["nist_isotherm_file"].astype(str).isin(files)]
            stats.append(
                {
                    "gas": gas,
                    "source_class": source_name,
                    "isotherms": int(selected["nist_isotherm_file"].nunique()),
                    "materials_hashkeys": int(selected["nist_material_hashkey"].nunique()),
                    "matched_cifs": int(selected["cif_file"].nunique()),
                    "distinct_temperatures_K": int(selected["temperature_K"].nunique()),
                    "points": int(len(ps)),
                    "convertible_points": int(ps["point_numerically_usable"].sum()),
                    "curves_with_4plus_unique_pressures": int((selected["unique_convertible_pressure_count"] >= 4).sum()),
                    "curves_basis_unknown": int(selected["adsorption_basis"].astype(str).eq("unknown").sum()),
                    "curves_pressure_basis_relative": int(selected["pressure_basis"].astype(str).eq("relative").sum()),
                }
            )
    pd.DataFrame(stats).to_csv(args.out / "gas_statistics.csv", index=False, encoding="utf-8-sig")

    report = [
        "# CO2/H2/N2 NIST re-curation v1",
        "",
        "This is a new, non-destructive audit. The original matched NIST tables are not modified.",
        "No one-isotherm-per-MOF/gas selection is applied: each source JSON is retained as its own curve, including curves at different temperatures and from different papers.",
        "",
        "## Decision rules",
        "",
        "- Raw JSON category exp is labeled confirmed_experimental_category.",
        "- Raw JSON category sim/mod is labeled explicit_nonexperimental and excluded only from the experimental-candidate export; its points remain in the audit export.",
        "- Missing or unrecognized category is kept as source_category_unclassified, not silently called experimental and not discarded. DOI/articleSource review is needed before final inclusion.",
        "- Single-component status is checked from both the adsorbates array and species identities in isotherm_data. A confirmed mixture is not an experimental single-component candidate.",
        "- Unit conversion failures, nonpositive pressure, negative uptake, unknown adsorption basis, unknown pressure basis, duplicate pressures, and pressure-response irregularities are flagged. Original raw values remain available.",
        "- Unknown absolute/excess basis is never inferred. Excess uptake is not required to be monotone. Downsteps for explicitly absolute uptake are review flags only, not automatic exclusions.",
        "- Exact duplicate curve payloads are compared only when at least two distinct converted pressures are available. They are identified but not deleted or averaged; resolve them before train/test splitting to prevent duplicated observations across splits.",
        "- Four unique converted pressures is a descriptive marker for curves with enough points to inspect a shape; it is not a hard exclusion rule.",
        "",
        "## Files",
        "",
        "- curve_audit.csv: one row per matched source isotherm with JSON provenance, units, structure match, temperature, point counts and flags.",
        "- point_audit.csv.gz: all CO2/H2/N2 matched points with raw and converted values and point/curve flags.",
        "- all_experimental_candidates_points.csv.gz: single-component curves not explicitly marked sim/mod; includes unclassified-source records and weak structure matches, clearly labeled for review.",
        "- confirmed_category_exp_points.csv.gz: subset explicitly labeled exp in raw NIST JSON; structure match confidence remains separately visible.",
        "- explicit_sim_model_points_for_audit.csv.gz: category sim/mod points retained for traceability but not experimental candidates.",
        "- manual_review_curves.csv: curves requiring source, unit/basis, match or numerical review.",
        "- exact_duplicate_curve_groups.csv: exact payload duplicates; no rows are silently removed.",
        "- gas_statistics.csv: counts by gas and source category, including isotherms, temperatures, points and conversion status.",
        "",
        "This audit is not proof that every retained curve is correct. The final primary set should be frozen only after source-category, structure identity, and flagged-curve review.",
    ]
    (args.out / "README_zh.md").write_text("\n".join(report) + "\n", encoding="utf-8")

    print(f"Matched CO2/H2/N2 curves: {len(curves)}")
    print(curves.groupby(["gas", "source_class"]).size().to_string())
    print(f"Candidate curves (not explicitly sim/mod, single-component): {len(candidate_names)}")
    print(f"Explicit sim/model curves: {int(nonexperimental.sum())}")
    print(f"Point audit rows: {len(point_audit)}")
    print(f"Outputs: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
