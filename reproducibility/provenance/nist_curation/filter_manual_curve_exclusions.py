from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "nist_one_curve_per_mof_gas_temperature_v1"
OUTPUT = ROOT / "nist_one_curve_per_mof_gas_temperature_v1_manual_cleaned"
GALLERY_SCRIPT = SOURCE / "build_gallery.py"

# Transcribed from the user's corrected CIF / gas / temperature table.
TARGETS = [
    ("OFERUN_clean.cif", "Ar", 77),
    ("OFERUN_clean.cif", "Ar", 90),
    ("GEBPEK_clean.cif", "CO2", 195),
    ("PIDMEV_clean.cif", "CO2", 195),
    ("DIHVIB_clean.cif", "H2", 77),
    ("DIHVIB_clean.cif", "H2", 113),
    ("MIHHAN_SL.cif", "H2", 87),
    ("ORIWAP_clean.cif", "H2", 77),
    ("ORIWAP_clean.cif", "H2", 87),
    ("AWAWUR_clean.cif", "N2", 77),
    ("CIGXIA_clean.cif", "N2", 77),
    ("KETHEY_clean.cif", "N2", 77),
    ("UNIGEE_clean.cif", "N2", 78),
    ("LASDEQ_clean.cif", "O2", 77),
    ("DIHVIB_clean.cif", "n-butane", 298),
    ("DIHVIB_clean.cif", "n-butane", 373),
    ("OFERUN_clean.cif", "ethanol", 308),
    ("DIHVIB_clean.cif", "isobutane", 303),
    ("VELVIS_clean.cif", "propane", 298),
]


def load_gallery_module():
    spec = importlib.util.spec_from_file_location("nist_gallery", GALLERY_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load gallery builder: {GALLERY_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.HERE = OUTPUT
    return module


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {OUTPUT}")

    manifest_path = SOURCE / "curve_manifest.csv"
    points_path = SOURCE / "curve_points.csv.gz"
    manifest = pd.read_csv(manifest_path, low_memory=False)
    points = pd.read_csv(points_path, low_memory=False)
    manifest["temperature_K"] = pd.to_numeric(manifest["temperature_K"], errors="coerce")

    excluded_ids: set[str] = set()
    audit_rows = []
    for cif_file, gas, temperature in TARGETS:
        hit = manifest.loc[
            manifest["cif_file"].astype(str).eq(cif_file)
            & manifest["gas"].astype(str).eq(gas)
            & np.isclose(manifest["temperature_K"].to_numpy(dtype=float), temperature)
        ]
        if len(hit) == 0:
            audit_rows.append({
                "cif_file": cif_file,
                "gas": gas,
                "temperature_K": temperature,
                "decision": "NO_MATCH",
                "curve_id": "",
                "nist_isotherm_basename": "",
                "experimental_doi": "",
                "match_grade": "",
                "valid_points_removed": 0,
                "reason": "Requested CIF-gas-temperature condition is not present in the source manifest.",
            })
            continue
        if len(hit) != 1:
            raise ValueError(
                f"Expected exactly one curve for {(cif_file, gas, temperature)}, found {len(hit)}"
            )

        row = hit.iloc[0]
        curve_id = str(row["curve_id"])
        point_count = int(points["curve_id"].astype(str).eq(curve_id).sum())
        if point_count == 0:
            raise ValueError(f"Matched curve {curve_id} has no points in {points_path}")
        excluded_ids.add(curve_id)
        audit_rows.append({
            "cif_file": cif_file,
            "gas": gas,
            "temperature_K": temperature,
            "decision": "REMOVED_AS_REQUESTED",
            "curve_id": curve_id,
            "nist_isotherm_basename": row["nist_isotherm_basename"],
            "experimental_doi": row.get("experimental_doi", ""),
            "match_grade": row.get("match_grade", ""),
            "valid_points_removed": point_count,
            "reason": "User marked this isotherm for removal in the supplied table.",
        })

    OUTPUT.mkdir(parents=True)
    audit = pd.DataFrame(audit_rows)
    audit.to_csv(OUTPUT / "manual_exclusion_audit.csv", index=False, encoding="utf-8-sig")

    kept_manifest = manifest.loc[~manifest["curve_id"].astype(str).isin(excluded_ids)].copy()
    kept_points = points.loc[~points["curve_id"].astype(str).isin(excluded_ids)].copy()
    kept_manifest.to_csv(OUTPUT / "curve_manifest.csv", index=False, encoding="utf-8-sig")
    kept_points.to_csv(OUTPUT / "curve_points.csv.gz", index=False, compression="gzip", encoding="utf-8")

    condition_counts = (
        kept_manifest.groupby(["cif_file", "gas", "temperature_K"], dropna=False)
        .size().rename("source_curve_count").reset_index()
    )
    condition_counts.to_csv(OUTPUT / "condition_source_counts.csv", index=False, encoding="utf-8-sig")
    temperature_counts = condition_counts.groupby(["gas", "temperature_K"], dropna=False).agg(
        condition_count=("cif_file", "size"), source_curve_count=("source_curve_count", "sum")
    ).reset_index()
    temperature_counts.to_csv(OUTPUT / "temperature_counts.csv", index=False, encoding="utf-8-sig")

    gallery = load_gallery_module()
    summary_rows = []
    for gas in gallery.GAS_ORDER:
        curves_g = kept_manifest.loc[kept_manifest["gas"].eq(gas)]
        points_g = kept_points.loc[kept_points["gas"].eq(gas)]
        conditions_g = condition_counts.loc[condition_counts["gas"].eq(gas)]
        temps = pd.to_numeric(curves_g["temperature_K"], errors="coerce").dropna()
        summary_rows.append({
            "gas": gas,
            "source_curve_records": len(curves_g),
            "mof_gas_temperature_conditions": len(conditions_g),
            "mof_gas_pairs": curves_g[["cif_file", "gas"]].drop_duplicates().shape[0],
            "cif_count": curves_g["cif_file"].nunique(),
            "usable_points": len(points_g),
            "temperature_count": temps.nunique(),
            "temperature_min_K": temps.min() if len(temps) else np.nan,
            "temperature_max_K": temps.max() if len(temps) else np.nan,
            "unknown_adsorption_basis_curves": int(
                curves_g["adsorption_basis"].astype(str).str.lower().eq("unknown").sum()
            ),
        })
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUTPUT / "summary_by_gas.csv", index=False, encoding="utf-8-sig")
    gallery.make_overview_plot(summary)
    gallery.make_dashboard(kept_manifest, kept_points, summary)

    matched = int((audit["decision"] == "REMOVED_AS_REQUESTED").sum())
    removed_points = int(audit["valid_points_removed"].sum())
    total_points = int(pd.to_numeric(kept_points["pressure_bar"], errors="coerce").notna().sum())
    readme = f"""# NIST 等温线人工复核版

本目录由 `{SOURCE.name}` 派生，按用户提供的 CIF、气体和温度清单剔除指定曲线。原始目录未修改。

- 剔除请求：{len(TARGETS)} 条
- 命中并剔除：{matched} 条曲线，共 {removed_points:,} 个点
- 未命中：{len(TARGETS) - matched} 条请求；详见 `manual_exclusion_audit.csv`
- 保留：{len(kept_manifest):,} 条曲线、{total_points:,} 个可用点

`index.html` 是剔除后的交互图。`manual_exclusion_audit.csv` 记录了每条请求、NIST 文件名、DOI、匹配结果及剔除点数。数据仍是候选复核数据，人工剔除不代表其余曲线已被逐篇文献验证。
"""
    (OUTPUT / "README_zh.md").write_text(readme, encoding="utf-8")

    print(f"Output: {OUTPUT}")
    print(f"Removed curves: {matched}; removed points: {removed_points:,}")
    print(f"Remaining curves: {len(kept_manifest):,}; remaining points: {total_points:,}")
    print(f"No-match requests: {len(TARGETS) - matched}")


if __name__ == "__main__":
    main()
