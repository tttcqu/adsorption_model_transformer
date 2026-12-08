#!/usr/bin/env python
"""Conservative structure and cross-source audit for NIST CO2/H2/N2 curves.

This is a second-stage, non-destructive audit. It never removes or rewrites
source data. Comparisons are restricted to exact/unique structure mappings,
matching gas, temperature tolerance, pressure axis, and known adsorption basis.
Cross-source deviations are review flags only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml


DEFAULT_INPUT = Path(r"E:\raspadata\totalset_all\nist_isodb_results\reclean_co2_h2_n2_v1")
DEFAULT_OUT = Path(r"E:\raspadata\totalset_all\nist_isodb_results\cross_source_co2_h2_n2_v1")
DEFAULT_ONGARI_MAP = Path(r"E:\data\matching_isodb_csd-master\data\step-10.yaml")
TARGET_GASES = {"CO2", "H2", "N2"}
KNOWN_BASES = {"absolute", "excess"}
REFCODE_RE = re.compile(r"\b[A-Z]{6,8}(?:\d{2})?\b")


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig", low_memory=False)


def text(value: Any) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    return str(value).strip()


def truthy(value: Any) -> bool:
    return text(value).lower() in {"true", "1", "yes"}


def norm_doi(value: Any) -> str:
    doi = text(value).lower()
    doi = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", doi)
    doi = re.sub(r"^doi\s*:\s*", "", doi)
    return doi.strip().strip(" .")


def norm_code(value: Any) -> str:
    return re.sub(r"[^A-Z0-9]", "", text(value).upper())


def norm_material_name(value: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", text(value).lower())


def cif_refcode(row: pd.Series) -> str:
    value = text(row.get("csd_refcode"))
    if value:
        return norm_code(value)
    stem = Path(text(row.get("cif_file"))).stem
    stem = re.sub(r"(?i)(_clean|_freeonly|_iononly|_asr|_raw)$", "", stem)
    return norm_code(stem)


def raw_branch_metadata(path_value: Any) -> tuple[str, str]:
    """Read only explicit branch/direction keys; never infer from isotherm_type."""
    path = Path(text(path_value))
    try:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception:
        return "unreported", ""

    found: list[tuple[str, str]] = []

    def visit(node: Any, prefix: str = "") -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                full_key = f"{prefix}.{key}" if prefix else str(key)
                key_norm = re.sub(r"[^a-z0-9]", "", full_key.lower())
                if any(token in key_norm for token in ("branch", "direction", "adsorptiondesorption", "desorptionadsorption")):
                    if isinstance(value, (str, int, float, bool)):
                        found.append((full_key, str(value)))
                visit(value, full_key)
        elif isinstance(node, list):
            for index, value in enumerate(node):
                visit(value, f"{prefix}[{index}]")

    visit(raw)
    if not found:
        return "unreported", ""

    raw_value = " | ".join(f"{key}={value}" for key, value in found)
    value_text = " ".join(value.lower() for _, value in found)
    has_ads = "adsorp" in value_text and "desorp" not in value_text
    has_des = "desorp" in value_text
    if has_ads and not has_des:
        return "adsorption", raw_value
    if has_des and not has_ads:
        return "desorption", raw_value
    if has_ads and has_des:
        return "mixed_or_ambiguous", raw_value
    return "unclassified_explicit_branch_field", raw_value


def resolve_basis(row: pd.Series) -> tuple[str, str]:
    basis = text(row.get("adsorption_basis")).lower()
    if basis in KNOWN_BASES:
        return basis, "summary_field"
    # In the current JSON snapshot, isotherm_type is occasionally the uptake
    # basis (e.g. "excess"), not an adsorption/desorption branch label.
    raw_type = text(row.get("json_isotherm_type")).lower()
    if raw_type in KNOWN_BASES:
        return raw_type, "raw_json_isotherm_type"
    return "unknown", "not_reported"


def load_ongari_structure_map(path: Path) -> dict[str, list[tuple[str, dict[str, str]]]]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    result: dict[str, list[tuple[str, dict[str, str]]]] = {}
    if not isinstance(raw, dict):
        return result
    for material_name, candidates in raw.items():
        if not isinstance(candidates, dict):
            continue
        result.setdefault(norm_material_name(material_name), []).append(
            (str(material_name), {norm_code(code): text(sgh) for code, sgh in candidates.items()})
        )
    return result


def structure_assessment(
    row: pd.Series,
    ongari_map: dict[str, list[tuple[str, dict[str, str]]]],
) -> tuple[str, str, str, str]:
    """Use direct IDs first, then Ongari's desolvated structure-graph map."""
    nist_csd = norm_code(row.get("nist_csd_refcode"))
    nist_cod = norm_code(row.get("nist_cod_id"))
    evidence = text(row.get("match_evidence"))
    ongari_codes = sorted({norm_code(x) for x in REFCODE_RE.findall(evidence) if x})
    selected_code = cif_refcode(row)
    cif_path = Path(text(row.get("cif_path")))
    cif_exists = bool(text(row.get("cif_path"))) and cif_path.is_file()
    cif_cod = norm_code(row.get("cod_id"))

    if nist_csd:
        if cif_exists and selected_code == nist_csd:
            return "confirmed_direct_csd", f"CSD:{nist_csd}", "", "NIST CSD refcode exactly matches selected CIF"
        return "manual_review_direct_csd_conflict", f"CSD:{nist_csd}", "", "direct NIST CSD refcode does not verify selected CIF/path"
    if nist_cod:
        if cif_exists and cif_cod == nist_cod:
            return "confirmed_direct_cod", f"COD:{nist_cod}", "", "NIST COD ID exactly matches selected CIF metadata"
        return "manual_review_direct_cod_conflict", f"COD:{nist_cod}", "", "direct NIST COD ID does not verify selected CIF metadata/path"
    if not cif_exists:
        return "manual_review_cif_missing", "", "", "selected CIF path is missing or unreadable"

    name_key = norm_material_name(row.get("nist_material_name"))
    name_matches = ongari_map.get(name_key, [])
    if len(name_matches) == 1:
        _, candidates = name_matches[0]
        if selected_code not in candidates:
            return "manual_review_ongari_selected_cif_not_in_map", "", "", "selected CIF refcode is absent from Ongari step-10 mapping"
        graph_hashes = sorted({value for value in candidates.values() if value})
        graph_key = f"SGH:{graph_hashes[0]}" if len(graph_hashes) == 1 else ""
        if len(graph_hashes) > 1:
            return "ambiguous_multiple_structure_graphs", "", "", "Ongari step-10 mapping contains distinct desolvated structure-graph hashes"
        if len(candidates) == 1:
            return "confirmed_unique_ongari_csd", f"CSD:{selected_code}", graph_key, "one CSD refcode in Ongari step-10 mapping and selected CIF agrees"
        return (
            "manual_review_same_graph_multiple_cif_variants",
            "",
            graph_key,
            f"{len(candidates)} CSD refcodes share one Ongari structure-graph hash; exact CIF variant for this sample is unresolved",
        )
    if len(name_matches) > 1:
        return "manual_review_ongari_material_name_collision", "", "", "normalized NIST material name maps to multiple Ongari names"

    if len(ongari_codes) > 1:
        return "ambiguous_multiple_ongari_csd_candidates", "", "", "multiple CSD refcodes in match evidence: " + ";".join(ongari_codes)
    if len(ongari_codes) == 1:
        code = ongari_codes[0]
        if cif_exists and selected_code == code:
            return "manual_review_evidence_only_no_step10_name_map", "", "", "one refcode appears in old match evidence, but no material-level step-10 mapping verifies it"
        return "manual_review_ongari_cif_conflict", "", "", "unique evidence refcode does not verify selected CIF/path"
    if not cif_exists:
        return "manual_review_cif_missing", "", "", "selected CIF path is missing or unreadable"
    return "unconfirmed_name_or_formula_match", "", "", "a CIF was selected, but no unique CSD/COD identifier verifies it"


def numeric(value: Any) -> float:
    out = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    return float(out) if pd.notna(out) and np.isfinite(out) else np.nan


def build_curve_info(curves: pd.DataFrame, ongari_map: dict[str, list[tuple[str, dict[str, str]]]]) -> pd.DataFrame:
    out = curves.copy()
    resolved = out.apply(resolve_basis, axis=1)
    out["adsorption_basis_resolved"] = [x[0] for x in resolved]
    out["adsorption_basis_evidence"] = [x[1] for x in resolved]

    structure = out.apply(lambda row: structure_assessment(row, ongari_map), axis=1)
    out["structure_status"] = [x[0] for x in structure]
    out["structure_key"] = [x[1] for x in structure]
    out["structure_graph_key"] = [x[2] for x in structure]
    out["structure_evidence_strict"] = [x[3] for x in structure]
    out["source_doi_normalized"] = out["experimental_doi"].map(norm_doi)

    branches = out["nist_isotherm_file"].map(raw_branch_metadata)
    out["branch_status"] = [x[0] for x in branches]
    out["branch_metadata_raw"] = [x[1] for x in branches]
    out["branch_evidence_status"] = np.where(out["branch_status"].eq("unreported"), "not_in_NIST_JSON", "explicit_raw_JSON_field")

    temps = pd.to_numeric(out["temperature_K"], errors="coerce")
    out["temperature_K_numeric"] = temps
    out["pressure_axis_type"] = out["pressure_basis"].map(
        lambda x: "absolute_bar" if text(x).lower() == "absolute" else (
            "relative_p_over_p0" if text(x).lower() == "relative" else "unknown"
        )
    )
    out["curve_source_eligible"] = (
        out["source_class"].ne("explicit_nonexperimental")
        & out["single_component_confirmed"].map(truthy)
        & out["gas"].isin(TARGET_GASES)
    )
    return out


def make_curve_points(points: pd.DataFrame, curves: pd.DataFrame) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict[str, str]]:
    eligible = curves[curves["curve_source_eligible"]].copy()
    eligible_ids = set(eligible["nist_isotherm_file"].astype(str))
    subset = points[points["nist_isotherm_file"].astype(str).isin(eligible_ids)].copy()
    data: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    reasons: dict[str, str] = {}

    for _, curve in eligible.iterrows():
        file_key = str(curve["nist_isotherm_file"])
        group = subset[subset["nist_isotherm_file"].astype(str).eq(file_key)].copy()
        axis_type = curve["pressure_axis_type"]
        if axis_type == "absolute_bar":
            x = pd.to_numeric(group["pressure_bar"], errors="coerce")
            p_ok = group["pressure_conversion_status"].astype(str).eq("ok")
        elif axis_type == "relative_p_over_p0":
            x = pd.to_numeric(group["raw_pressure"], errors="coerce")
            p_ok = x.notna()
        else:
            reasons[file_key] = "pressure_definition_unknown"
            continue

        q = pd.to_numeric(group["adsorption_mol_kg"], errors="coerce")
        q_ok = group["adsorption_conversion_status"].astype(str).eq("ok")
        mask = p_ok & q_ok & x.notna() & q.notna() & np.isfinite(x) & np.isfinite(q) & (x > 0) & (q >= 0)
        valid = pd.DataFrame({"x": x[mask], "q": q[mask]}).dropna()
        if valid.empty:
            reasons[file_key] = "no_convertible_pressure_and_loading_points"
            continue

        # Conflicting values at the same pressure can indicate a mixed branch;
        # do not hide that ambiguity by averaging them.
        if valid.groupby("x")["q"].nunique().gt(1).any():
            reasons[file_key] = "conflicting_uptake_at_duplicate_pressure_possible_branch_mix"
            continue
        valid = valid.groupby("x", as_index=False)["q"].median().sort_values("x")
        if len(valid) < 4:
            reasons[file_key] = "fewer_than_four_unique_comparable_pressure_points"
            continue
        data[file_key] = (valid["x"].to_numpy(float), valid["q"].to_numpy(float))
        reasons[file_key] = "ready"
    return data, reasons


def interpolate_inside(x: np.ndarray, q: np.ndarray, xq: float) -> float | None:
    if xq < x[0] or xq > x[-1]:
        return None
    return float(np.interp(np.log(xq), np.log(x), q))


def uptake_sequence_similarity(
    left_file: str,
    right_file: str,
    curve_data: dict[str, tuple[np.ndarray, np.ndarray]],
) -> dict[str, Any]:
    """Detect likely re-digitization/republication from ordered uptake values."""
    lx, lq = curve_data[left_file]
    rx, rq = curve_data[right_file]
    left_seq = np.round(lq, 6).tolist()
    right_seq = np.round(rq, 6).tolist()
    matcher = SequenceMatcher(None, left_seq, right_seq, autojunk=False)
    blocks = [block for block in matcher.get_matching_blocks() if block.size]
    matched = sum(block.size for block in blocks)
    shared_values: set[float] = set()
    pressure_ratios: list[float] = []
    for block in blocks:
        for offset in range(block.size):
            li = block.a + offset
            ri = block.b + offset
            shared_values.add(float(left_seq[li]))
            if lx[li] > 0 and rx[ri] > 0:
                pressure_ratios.append(float(lx[li] / rx[ri]))
    fraction = matched / min(len(left_seq), len(right_seq)) if min(len(left_seq), len(right_seq)) else 0.0
    if pressure_ratios:
        log_ratios = np.log(np.asarray(pressure_ratios, dtype=float))
        ratio_median = float(np.exp(np.median(log_ratios)))
        ratio_log_mad = float(np.median(np.abs(log_ratios - np.median(log_ratios))))
    else:
        ratio_median = np.nan
        ratio_log_mad = np.nan
    likely_reused = fraction >= 0.8 and len(shared_values) >= 10
    return {
        "ordered_uptake_match_count": matched,
        "ordered_uptake_match_fraction_of_shorter": fraction,
        "ordered_unique_uptake_values_matched": len(shared_values),
        "pressure_scale_left_over_right_median": ratio_median,
        "pressure_scale_log_ratio_MAD": ratio_log_mad,
        "likely_same_underlying_uptake_series": likely_reused,
    }


def detect_reused_curve_pairs(
    curves: pd.DataFrame,
    curve_data: dict[str, tuple[np.ndarray, np.ndarray]],
    temperature_tolerance: float,
) -> dict[tuple[str, str], dict[str, Any]]:
    strict_ids = {"confirmed_direct_csd", "confirmed_direct_cod", "confirmed_unique_ongari_csd"}
    eligible = curves[
        curves["curve_source_eligible"].map(truthy)
        & curves["structure_status"].isin(strict_ids)
        & curves["source_doi_normalized"].ne("")
        & curves["nist_isotherm_file"].astype(str).isin(curve_data)
        & pd.to_numeric(curves["temperature_K_numeric"], errors="coerce").notna()
    ].copy()
    reused: dict[tuple[str, str], dict[str, Any]] = {}
    for _, cohort in eligible.groupby(["structure_key", "gas", "pressure_axis_type"], dropna=False):
        records = list(cohort.iterrows())
        for i, (_, left) in enumerate(records):
            left_file = str(left["nist_isotherm_file"])
            lx, _ = curve_data[left_file]
            for _, right in records[i + 1 :]:
                if left["source_doi_normalized"] == right["source_doi_normalized"]:
                    continue
                if abs(float(left["temperature_K_numeric"]) - float(right["temperature_K_numeric"])) > temperature_tolerance:
                    continue
                right_file = str(right["nist_isotherm_file"])
                rx, _ = curve_data[right_file]
                if max(lx[0], rx[0]) >= min(lx[-1], rx[-1]):
                    continue
                similarity = uptake_sequence_similarity(left_file, right_file, curve_data)
                if similarity["likely_same_underlying_uptake_series"]:
                    key = tuple(sorted((left_file, right_file)))
                    reused[key] = {
                        **similarity,
                        "curve_id_left": left["curve_id"],
                        "curve_id_right": right["curve_id"],
                        "isotherm_file_left": left["nist_isotherm_basename"],
                        "isotherm_file_right": right["nist_isotherm_basename"],
                        "doi_left": left["experimental_doi"],
                        "doi_right": right["experimental_doi"],
                        "gas": left["gas"],
                        "structure_key": left["structure_key"],
                        "temperature_K": left["temperature_K_numeric"],
                    }
    return reused


def longest_true_run(values: list[bool | None]) -> int:
    best = current = 0
    for value in values:
        if value is True:
            current += 1
            best = max(best, current)
        else:
            current = 0
    return best


def compare_curves(
    curves: pd.DataFrame,
    curve_data: dict[str, tuple[np.ndarray, np.ndarray]],
    point_reasons: dict[str, str],
    temperature_tolerance: float,
    min_peer_dois: int,
    grid_size: int,
    sustained_nodes: int,
    reused_pairs: dict[tuple[str, str], dict[str, Any]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    grid_rows: list[dict[str, Any]] = []
    ready = curves[curves["nist_isotherm_file"].astype(str).isin(curve_data)].copy()
    ready = ready[ready["structure_status"].isin({"confirmed_direct_csd", "confirmed_direct_cod", "confirmed_unique_ongari_csd"})]
    ready = ready[ready["adsorption_basis_resolved"].isin(KNOWN_BASES)]
    ready = ready[ready["pressure_axis_type"].ne("unknown")]
    ready = ready[ready["source_doi_normalized"].ne("")]
    ready = ready[pd.to_numeric(ready["temperature_K_numeric"], errors="coerce").notna()]

    for _, target in curves.iterrows():
        file_key = str(target["nist_isotherm_file"])
        base = target.to_dict()
        xq = curve_data.get(file_key)
        peers = pd.DataFrame()
        status = ""
        if not bool(target["curve_source_eligible"]):
            status = "not_single_component_candidate_or_explicit_nonexperimental"
        elif target["structure_status"] not in {"confirmed_direct_csd", "confirmed_direct_cod", "confirmed_unique_ongari_csd"}:
            status = "structure_not_uniquely_confirmed"
        elif target["adsorption_basis_resolved"] not in KNOWN_BASES:
            status = "adsorption_basis_unknown"
        elif target["pressure_axis_type"] == "unknown":
            status = "pressure_definition_unknown"
        elif not text(target.get("source_doi_normalized")):
            status = "source_doi_missing"
        elif xq is None:
            status = point_reasons.get(file_key, "curve_points_not_comparable")
        else:
            peers = ready[
                ready["structure_key"].eq(target["structure_key"])
                & ready["gas"].eq(target["gas"])
                & ready["adsorption_basis_resolved"].eq(target["adsorption_basis_resolved"])
                & ready["pressure_axis_type"].eq(target["pressure_axis_type"])
                & ready["branch_status"].eq(target["branch_status"])
                & (ready["temperature_K_numeric"] - float(target["temperature_K_numeric"])).abs().le(temperature_tolerance)
                & ready["source_doi_normalized"].ne(target["source_doi_normalized"])
            ].copy()
            target_reused_files = {
                other
                for left_file, right_file in reused_pairs
                for this_file, other in [(left_file, right_file), (right_file, left_file)]
                if this_file == file_key
            }
            suspected_reused_peer_count = int(
                peers[peers["nist_isotherm_file"].astype(str).isin(target_reused_files)]["source_doi_normalized"].nunique()
            )
            peers = peers[~peers["nist_isotherm_file"].astype(str).isin(target_reused_files)].copy()
            if peers.empty:
                status = "insufficient_independent_DOI_peers_after_reuse_screen" if suspected_reused_peer_count else "insufficient_independent_DOI_peers"
            else:
                x, q = xq
                log_grid = np.linspace(np.log(x[0]), np.log(x[-1]), grid_size)
                x_grid = np.exp(log_grid)
                target_q = np.interp(log_grid, np.log(x), q)
                outside: list[bool | None] = []
                outside_robust: list[bool | None] = []
                pairwise_grid_count = 0
                robust_grid_count = 0
                peer_counts: list[int] = []
                for pressure, observed in zip(x_grid, target_q):
                    by_doi: dict[str, list[float]] = {}
                    for _, peer in peers.iterrows():
                        peer_file = str(peer["nist_isotherm_file"])
                        px, pq = curve_data[peer_file]
                        estimate = interpolate_inside(px, pq, float(pressure))
                        if estimate is not None:
                            by_doi.setdefault(str(peer["source_doi_normalized"]), []).append(estimate)
                    doi_values = [float(np.median(values)) for values in by_doi.values()]
                    peer_counts.append(len(doi_values))
                    if len(doi_values) < 1:
                        outside.append(None)
                        outside_robust.append(None)
                        continue
                    pairwise_grid_count += 1
                    lower = float(np.min(doi_values))
                    upper = float(np.max(doi_values))
                    is_outside = bool(observed < lower or observed > upper)
                    outside.append(is_outside)
                    robust_reference = len(doi_values) >= min_peer_dois
                    if robust_reference:
                        robust_grid_count += 1
                        outside_robust.append(is_outside)
                    else:
                        outside_robust.append(None)
                    grid_rows.append(
                        {
                            "curve_id": target["curve_id"],
                            "nist_isotherm_basename": target["nist_isotherm_basename"],
                            "gas": target["gas"],
                            "structure_key": target["structure_key"],
                            "temperature_K": target["temperature_K_numeric"],
                            "adsorption_basis": target["adsorption_basis_resolved"],
                            "pressure_axis_type": target["pressure_axis_type"],
                            "branch_status": target["branch_status"],
                            "pressure_axis_value": pressure,
                            "target_loading_mol_kg": observed,
                            "peer_doi_count": len(doi_values),
                            "peer_loading_min_mol_kg": lower,
                            "peer_loading_median_mol_kg": float(np.median(doi_values)),
                            "peer_loading_max_mol_kg": upper,
                            "outside_peer_envelope": is_outside,
                            "peer_envelope_strength": "multi_source_reference" if robust_reference else "single_source_pairwise_only",
                        }
                    )
                max_peers = max(peer_counts, default=0)
                longest = longest_true_run(outside_robust)
                deviation_nodes = sum(v is True for v in outside)
                if robust_grid_count < max(5, grid_size // 3):
                    if pairwise_grid_count >= max(5, grid_size // 3):
                        status = "pairwise_deviation_cannot_adjudicate" if deviation_nodes else "pairwise_agreement_no_robust_consensus"
                    else:
                        status = "insufficient_shared_pressure_overlap"
                elif longest >= sustained_nodes:
                    status = (
                        "sustained_outside_peer_envelope_review_branch_unreported"
                        if target["branch_status"] == "unreported"
                        else "sustained_outside_peer_envelope_review"
                    )
                elif deviation_nodes:
                    status = "isolated_or_nonconsecutive_deviation_review_only"
                else:
                    status = "within_peer_envelope_at_comparable_pressures"

                base.update(
                    {
                        "independent_peer_DOI_count": int(peers["source_doi_normalized"].nunique()),
                        "suspected_reused_peer_DOI_count": suspected_reused_peer_count,
                        "max_peer_DOI_count_at_grid": int(max_peers),
                        "comparable_pressure_grid_points": int(pairwise_grid_count),
                        "multi_source_reference_grid_points": int(robust_grid_count),
                        "grid_points_outside_peer_envelope": int(deviation_nodes),
                        "longest_consecutive_outside_nodes": int(longest),
                    }
                )

        base["cross_source_status"] = status
        base["point_comparison_status"] = point_reasons.get(file_key, "not_evaluated")
        base["cross_source_is_exclusion"] = False
        base["cross_source_interpretation"] = (
            "review flag only; never an automatic deletion" if "review" in status or "deviation" in status
            else "no automatic exclusion"
        )
        rows.append(base)
    return pd.DataFrame(rows), pd.DataFrame(grid_rows)


def build_metadata_recovery_queue(
    curves: pd.DataFrame,
    curve_data: dict[str, tuple[np.ndarray, np.ndarray]],
    temperature_tolerance: float,
    reused_pairs: dict[tuple[str, str], dict[str, Any]],
) -> pd.DataFrame:
    """Find overlapping independent-source pairs before basis/branch is resolved."""
    strict_ids = {"confirmed_direct_csd", "confirmed_direct_cod", "confirmed_unique_ongari_csd"}
    eligible = curves[
        curves["curve_source_eligible"].map(truthy)
        & curves["structure_status"].isin(strict_ids)
        & curves["source_doi_normalized"].ne("")
        & curves["nist_isotherm_file"].astype(str).isin(curve_data)
    ].copy()
    rows: list[dict[str, Any]] = []
    pair_keys = ["structure_key", "gas", "pressure_axis_type"]
    for _, cohort in eligible.groupby(pair_keys, dropna=False):
        records = list(cohort.iterrows())
        for i, (_, left) in enumerate(records):
            for _, right in records[i + 1 :]:
                if left["source_doi_normalized"] == right["source_doi_normalized"]:
                    continue
                t_left = numeric(left.get("temperature_K_numeric"))
                t_right = numeric(right.get("temperature_K_numeric"))
                if not np.isfinite(t_left) or not np.isfinite(t_right) or abs(t_left - t_right) > temperature_tolerance:
                    continue
                lx, _ = curve_data[str(left["nist_isotherm_file"])]
                rx, _ = curve_data[str(right["nist_isotherm_file"])]
                overlap_min = max(float(lx[0]), float(rx[0]))
                overlap_max = min(float(lx[-1]), float(rx[-1]))
                if overlap_min >= overlap_max:
                    continue
                left_basis = left["adsorption_basis_resolved"]
                right_basis = right["adsorption_basis_resolved"]
                if left_basis in KNOWN_BASES and right_basis in KNOWN_BASES:
                    basis_pair = "same_known_basis" if left_basis == right_basis else "known_basis_mismatch"
                else:
                    basis_pair = "basis_review_needed"
                if left["branch_status"] == "unreported" or right["branch_status"] == "unreported":
                    branch_pair = "branch_review_needed"
                else:
                    branch_pair = "same_reported_branch" if left["branch_status"] == right["branch_status"] else "branch_mismatch"
                both_exp = (
                    left["source_class"] == "confirmed_experimental_category"
                    and right["source_class"] == "confirmed_experimental_category"
                )
                reuse_key = tuple(sorted((str(left["nist_isotherm_file"]), str(right["nist_isotherm_file"]))))
                reuse_info = reused_pairs.get(reuse_key, {})
                rows.append(
                    {
                        "gas": left["gas"],
                        "structure_key": left["structure_key"],
                        "nist_material_name_left": left["nist_material_name"],
                        "nist_material_name_right": right["nist_material_name"],
                        "nist_material_hashkey_left": left["nist_material_hashkey"],
                        "nist_material_hashkey_right": right["nist_material_hashkey"],
                        "curve_id_left": left["curve_id"],
                        "curve_id_right": right["curve_id"],
                        "isotherm_file_left": left["nist_isotherm_basename"],
                        "isotherm_file_right": right["nist_isotherm_basename"],
                        "doi_left": left["experimental_doi"],
                        "doi_right": right["experimental_doi"],
                        "source_category_left": left["source_class"],
                        "source_category_right": right["source_class"],
                        "both_source_categories_confirmed_exp": both_exp,
                        "temperature_left_K": t_left,
                        "temperature_right_K": t_right,
                        "temperature_difference_K": abs(t_left - t_right),
                        "pressure_axis_type": left["pressure_axis_type"],
                        "overlap_pressure_min": overlap_min,
                        "overlap_pressure_max": overlap_max,
                        "loading_basis_left": left_basis,
                        "loading_basis_right": right_basis,
                        "basis_pair_status": basis_pair,
                        "branch_left": left["branch_status"],
                        "branch_right": right["branch_status"],
                        "branch_pair_status": branch_pair,
                        "likely_same_underlying_uptake_series": bool(reuse_info.get("likely_same_underlying_uptake_series", False)),
                        "ordered_uptake_match_count": reuse_info.get("ordered_uptake_match_count", 0),
                        "ordered_uptake_match_fraction_of_shorter": reuse_info.get("ordered_uptake_match_fraction_of_shorter", 0.0),
                        "ordered_unique_uptake_values_matched": reuse_info.get("ordered_unique_uptake_values_matched", 0),
                        "pressure_scale_left_over_right_median": reuse_info.get("pressure_scale_left_over_right_median", np.nan),
                        "pressure_scale_log_ratio_MAD": reuse_info.get("pressure_scale_log_ratio_MAD", np.nan),
                        "independence_review_status": "possible_reuse_same_underlying_measurement_manual_check" if reuse_info else "no_near_identical_uptake_sequence_detected_not_proof_independent",
                        "manual_metadata_recovery_needed": basis_pair != "same_known_basis" or branch_pair != "same_reported_branch" or not both_exp,
                    }
                )
    result = pd.DataFrame(rows)
    if len(result):
        result = result.sort_values(
            ["both_source_categories_confirmed_exp", "basis_pair_status", "branch_pair_status", "temperature_difference_K"],
            ascending=[False, True, True, True],
        )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="v1 audit output directory")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--ongari-map", type=Path, default=DEFAULT_ONGARI_MAP, help="Ongari matching_isodb_csd/data/step-10.yaml")
    parser.add_argument("--temperature-tolerance-k", type=float, default=0.5)
    parser.add_argument("--min-peer-dois", type=int, default=2)
    parser.add_argument("--grid-size", type=int, default=21)
    parser.add_argument("--sustained-nodes", type=int, default=3)
    args = parser.parse_args()
    if args.temperature_tolerance_k < 0 or args.min_peer_dois < 1 or args.grid_size < 5 or args.sustained_nodes < 2:
        parser.error("temperature tolerance must be nonnegative, peer DOIs >= 1, grid >= 5, sustained nodes >= 2")

    args.out.mkdir(parents=True, exist_ok=True)
    if not args.ongari_map.is_file():
        parser.error(f"Ongari structure-graph map not found: {args.ongari_map}")
    ongari_map = load_ongari_structure_map(args.ongari_map)
    curves = read_csv(args.input / "curve_audit.csv")
    points = read_csv(args.input / "point_audit.csv.gz")
    curves = curves[curves["gas"].isin(TARGET_GASES)].copy()
    curves = build_curve_info(curves, ongari_map)
    curve_data, point_reasons = make_curve_points(points, curves)
    reused_pairs = detect_reused_curve_pairs(curves, curve_data, args.temperature_tolerance_k)
    comparison, grid = compare_curves(
        curves,
        curve_data,
        point_reasons,
        args.temperature_tolerance_k,
        args.min_peer_dois,
        args.grid_size,
        args.sustained_nodes,
        reused_pairs,
    )
    recovery_queue = build_metadata_recovery_queue(curves, curve_data, args.temperature_tolerance_k, reused_pairs)

    comparison.to_csv(args.out / "curve_structure_and_comparability.csv", index=False, encoding="utf-8-sig")
    grid.to_csv(args.out / "pressure_grid_comparison.csv", index=False, encoding="utf-8-sig")
    recovery_queue.to_csv(args.out / "metadata_recovery_queue.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(list(reused_pairs.values())).to_csv(args.out / "suspected_reused_curve_pairs.csv", index=False, encoding="utf-8-sig")

    point_status = comparison[["nist_isotherm_file", "structure_status", "structure_key", "adsorption_basis_resolved", "branch_status", "cross_source_status"]]
    point_export = points[points["gas"].isin(TARGET_GASES)].merge(point_status, on="nist_isotherm_file", how="left", suffixes=("", "_strict"))
    point_export.to_csv(args.out / "audited_points.csv.gz", index=False, encoding="utf-8-sig", compression="gzip")

    counts = []
    for gas, group in comparison.groupby("gas", dropna=False):
        for field, values in [
            ("structure_status", group["structure_status"]),
            ("adsorption_basis_resolved", group["adsorption_basis_resolved"]),
            ("pressure_axis_type", group["pressure_axis_type"]),
            ("branch_status", group["branch_status"]),
            ("cross_source_status", group["cross_source_status"]),
        ]:
            for value, count in values.fillna("missing").value_counts(dropna=False).items():
                counts.append({"gas": gas, "dimension": field, "status_or_value": value, "isotherms": int(count)})
    pd.DataFrame(counts).to_csv(args.out / "audit_counts.csv", index=False, encoding="utf-8-sig")

    confirmed_structure = {"confirmed_direct_csd", "confirmed_direct_cod", "confirmed_unique_ongari_csd"}
    feasibility = []
    for gas, group in comparison.groupby("gas", dropna=False):
        source_candidate = group["curve_source_eligible"].map(truthy)
        structure_ok = group["structure_status"].isin(confirmed_structure)
        basis_ok = group["adsorption_basis_resolved"].isin(KNOWN_BASES)
        pressure_ok = group["pressure_axis_type"].ne("unknown")
        cross_ready = source_candidate & structure_ok & basis_ok & pressure_ok & group["source_doi_normalized"].ne("")
        feasibility.append(
            {
                "gas": gas,
                "all_matched_isotherms": int(len(group)),
                "single_component_not_explicitly_sim_model": int(source_candidate.sum()),
                "unique_structure_identifier_confirmed": int((source_candidate & structure_ok).sum()),
                "same_SGH_multiple_CIF_variants_manual_review": int((source_candidate & group["structure_status"].eq("manual_review_same_graph_multiple_cif_variants")).sum()),
                "adsorption_basis_known_in_unique_structure_subset": int((source_candidate & structure_ok & basis_ok).sum()),
                "pressure_definition_known_in_that_subset": int((source_candidate & structure_ok & basis_ok & pressure_ok).sum()),
                "branch_explicitly_reported_in_that_subset": int((source_candidate & structure_ok & basis_ok & pressure_ok & group["branch_status"].ne("unreported")).sum()),
                "eligible_for_cross_source_comparison": int(cross_ready.sum()),
                "pairwise_only_no_robust_consensus": int(group["cross_source_status"].astype(str).str.startswith("pairwise_").sum()),
                "sustained_outside_envelope_review": int(group["cross_source_status"].astype(str).str.startswith("sustained_outside").sum()),
            }
        )
    feasibility_df = pd.DataFrame(feasibility)
    feasibility_df.to_csv(args.out / "feasibility_summary.csv", index=False, encoding="utf-8-sig")

    review = comparison[
        ~comparison["structure_status"].isin({"confirmed_direct_csd", "confirmed_direct_cod", "confirmed_unique_ongari_csd"})
        | comparison["adsorption_basis_resolved"].eq("unknown")
        | comparison["pressure_axis_type"].eq("unknown")
        | comparison["branch_status"].eq("unreported")
        | comparison["cross_source_status"].astype(str).str.contains("review|insufficient|unknown|unconfirmed|conflict", case=False, regex=True)
    ].copy()
    review.to_csv(args.out / "manual_review.csv", index=False, encoding="utf-8-sig")

    cohort_keys = ["gas", "structure_key", "adsorption_basis_resolved", "pressure_axis_type", "branch_status"]
    ready_for_cohort = comparison[
        comparison["structure_status"].isin({"confirmed_direct_csd", "confirmed_direct_cod", "confirmed_unique_ongari_csd"})
        & comparison["adsorption_basis_resolved"].isin(KNOWN_BASES)
        & comparison["pressure_axis_type"].ne("unknown")
    ]
    if len(ready_for_cohort):
        cohort = ready_for_cohort.groupby(cohort_keys, dropna=False).agg(
            isotherms=("curve_id", "nunique"),
            source_dois=("source_doi_normalized", "nunique"),
            min_temperature_K=("temperature_K_numeric", "min"),
            max_temperature_K=("temperature_K_numeric", "max"),
            cross_source_flags=("cross_source_status", lambda x: int(x.astype(str).str.contains("sustained_outside", regex=False).sum())),
        ).reset_index()
    else:
        cohort = pd.DataFrame(columns=cohort_keys + ["isotherms", "source_dois", "min_temperature_K", "max_temperature_K", "cross_source_flags"])
    cohort.to_csv(args.out / "strict_cohort_inventory.csv", index=False, encoding="utf-8-sig")

    report = f"""# NIST CO2/H2/N2 structure and cross-source audit

This is a non-destructive second-stage audit. It does not modify the source JSON, v1 audit, or any training data, and no isotherm is automatically deleted.

## Strict comparison requirements

- Structure: only a direct NIST CSD/COD identifier agreeing with an existing selected CIF, or exactly one CSD refcode in the Ongari step-10 material map agreeing with that CIF, is admitted to the strict cross-source cohort. The step-10 desolvated structure-graph hash is also checked. Multiple CSD refcodes with one shared graph hash establish a framework-graph family but do not identify which CIF cell/geometry represents the measured sample, so those remain manual review; different graph hashes are ambiguous structures.
- Adsorbate: only the existing single-component CO2/H2/N2 candidates are considered; explicit simulation/model records are not considered experimental candidates. Missing NIST category remains provisional, not confirmed experimental.
- Temperature: pairwise difference must be <= {args.temperature_tolerance_k:g} K. This is a configurable comparison tolerance, not a claim that the experiments are physically identical.
- Pressure: absolute pressure is compared only after conversion to bar; relative pressure is compared on its raw dimensionless p/p0 axis. The two axes are never mixed.
- Loading basis: only explicit absolute or excess curves are compared. Where the summary basis is missing, raw JSON isotherm_type is used only if its exact value is absolute/excess. Unknown basis is excluded from consensus.
- Branch: an explicit raw-JSON branch/direction field is used if present. The current NIST JSON records frequently do not report it. Unreported branches are kept as unreported and any sustained discrepancy remains exploratory/manual-review evidence, not a deletion basis.
- Source independence: all curves with the same normalized DOI are collapsed to one DOI-level value at each pressure; the target DOI is excluded from its peer reference.
- Pressure overlap: interpolation is piecewise linear in log pressure and only inside each measured range. No pressure extrapolation is used. At each grid point, at least {args.min_peer_dois} independent peer DOIs are required.
- A sustained outside-peer-envelope flag requires at least {args.sustained_nodes} consecutive grid nodes outside the full peer DOI range. It is a review flag only; it does not mean the curve is proven wrong.

## Output files

- curve_structure_and_comparability.csv: per-isotherm structure decision, resolved units/bases, DOI, branch status, overlap diagnostics and review status.
- pressure_grid_comparison.csv: target and peer envelope at each comparable pressure-grid point.
- strict_cohort_inventory.csv: inventory of curves admitted to the strict structure/basis/pressure-axis cohorts.
- feasibility_summary.csv: per-gas counts showing how many curves survive each evidence gate.
- metadata_recovery_queue.csv: different-DOI, same-structure/gas/near-temperature pairs with actual pressure overlap; basis, branch, and source-category review is still required before uptake comparison.
- suspected_reused_curve_pairs.csv: different-DOI curves whose ordered uptake values strongly overlap, suggesting the same underlying measurement was re-digitized or republished. These are not counted as independent peers until manually checked.
- manual_review.csv: ambiguous structure, unknown basis/branch, insufficient overlap, or cross-source discrepancy cases.
- audited_points.csv.gz: original point values plus the audit statuses; raw columns are preserved.
- audit_counts.csv: counts by gas and audit dimension.

## Limitations

DOI is a proxy for an independent literature source, not proof of experimental independence. A unique Ongari mapping is published crosswalk evidence, but it is not equivalent to a fresh CSD structure validation. NIST does not consistently encode adsorption/desorption branch, uptake basis, or experimental category. The outputs therefore separate confirmed, provisional, and unresolved evidence rather than manufacturing certainty.
"""
    (args.out / "README_zh.md").write_text(report, encoding="utf-8")

    print(f"Curves audited: {len(comparison)}")
    print("Structure status:")
    print(comparison["structure_status"].value_counts(dropna=False).to_string())
    print("Cross-source status:")
    print(comparison["cross_source_status"].value_counts(dropna=False).to_string())
    print("Feasibility by gas:")
    print(feasibility_df.to_string(index=False))
    print(f"Pressure-grid rows: {len(grid)}")
    print(f"Overlapping different-DOI pairs needing/eligible for metadata recovery: {len(recovery_queue)}")
    print(f"Likely reused/digitized curve pairs to de-duplicate at source level: {len(reused_pairs)}")
    print(f"Outputs: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
