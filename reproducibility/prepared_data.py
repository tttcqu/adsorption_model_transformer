"""Read the bundled raw-feature master; never rematch CIFs or change splits."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

CURVE_KEYS = ["framework_id", "gas_key", "temperature_K"]


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_master(path, verify_hash=True):
    path = Path(path)
    groups_path = path.parent / "feature_groups.json"
    gas_path = path.parent / "gas8_descriptors.csv"
    groups = json.loads(groups_path.read_text(encoding="utf-8"))
    if verify_hash:
        manifest = json.loads((path.parent / "manifest.json").read_text(encoding="utf-8"))
        if (sha256(path) != manifest["master_sha256"]
                or sha256(groups_path) != manifest["feature_groups_sha256"]
                or sha256(gas_path) != manifest["gas8_descriptors_sha256"]):
            raise ValueError("Bundled data/feature hash mismatch; input files changed.")
    data = pd.read_csv(path, low_memory=False)
    gas = pd.read_csv(gas_path)
    if gas.gas_key.duplicated().any() or set(data.gas_key) != set(gas.gas_key):
        raise ValueError("Gas descriptor table must cover each gas exactly once")
    for col in groups["gas"]:
        if col in data.columns:
            data = data.drop(columns=col)
    data = data.merge(gas[["gas_key", *groups["gas"]]], on="gas_key", how="left", validate="many_to_one", sort=False)
    if data.empty or data[CURVE_KEYS + ["split", "framework_type"]].isna().any().any():
        raise ValueError("Missing identity/split fields")
    if set(data.split) != {"train", "val", "test"}:
        raise ValueError("Expected exactly train/val/test splits")
    if data.gas_key.str.lower().isin(["pentane", "methanol", "methaol"]).any():
        raise ValueError("Excluded gas found in master")
    if data.groupby("framework_id").split.nunique().gt(1).any():
        raise ValueError("Unexpected framework identity overlap across splits")
    own = data.data_origin.eq("self_experiment")
    expected_train = own & data.nist_material_name.eq("UiO-66") & data.gas_key.eq("Ar")
    if expected_train.sum() != 46 or not data.loc[expected_train, "split"].eq("train").all():
        raise ValueError("The released split requires exactly the complete 46-point UiO-66 Ar training curve")
    if not data.loc[own & ~expected_train, "split"].eq("test").all():
        raise ValueError("Other self-experiment records must remain test")
    if data.duplicated(CURVE_KEYS + ["pressure_Pa"]).any() or data.source_row_index.duplicated().any():
        raise ValueError("Duplicate adsorption point identity")
    inputs = list(dict.fromkeys(c for cols in groups.values() for c in cols))
    if any(c.startswith("teacher_") or c in ["abs_loading_molkg", "split"] for c in inputs):
        raise ValueError("Target or teacher label included as input feature")
    if not np.isfinite(data[inputs + ["pressure_Pa", "abs_loading_molkg"]].to_numpy(float)).all():
        raise ValueError("Nonfinite features or targets")
    if data.pressure_Pa.le(0).any() or data.abs_loading_molkg.lt(0).any():
        raise ValueError("Invalid pressure/loading")
    labelled = data.teacher_shape.notna() | data.teacher_reliability.notna()
    if (data.teacher_shape.notna() != data.teacher_reliability.notna()).any():
        raise ValueError("Incomplete teacher shape/reliability pair")
    if not data.loc[labelled, "split"].eq("train").all() or data.loc[labelled, "pressure_Pa"].gt(1e6).any():
        raise ValueError("Teacher labels outside allowed training pressure range")
    teacher = data.loc[labelled, ["teacher_shape", "teacher_reliability"]].to_numpy(float)
    if not np.isfinite(teacher).all() or (teacher < 0).any() or (teacher > 1 + 1e-5).any():
        raise ValueError("Invalid cached teacher values")
    data["pressure_log10"] = np.log10(data.pressure_Pa.to_numpy(float))
    data["target_log1p_q"] = np.log1p(data.abs_loading_molkg.to_numpy(float))
    data["shape_prior_at_p"] = 0.0
    return data.reset_index(drop=True), groups


def build_dataset(args, out_dir):
    data, groups = load_master(args.loading)
    if data.pressure_Pa.max() > args.pressure_max_pa:
        raise ValueError("Pressure limit would silently drop data")
    data.groupby("split").agg(points=("framework_id", "size"), frameworks=("framework_id", "nunique")).to_csv(
        Path(out_dir) / "fixed_split_audit.csv")
    return data, groups["framework"], groups["gas"], groups["geometry"], ["temperature_K", "pressure_log10"]


def calc_curve_shape_metrics(frame, value_col):
    curves = diffs = seconds = violations = 0
    drop_sum = second_abs = second_sq = 0.0
    for _, sub in frame.sort_values(CURVE_KEYS + ["pressure_Pa"]).groupby(CURVE_KEYS, sort=False):
        if len(sub) < 2:
            continue
        y = np.log1p(np.clip(sub[value_col].to_numpy(float), 0, None))
        first = np.diff(y)
        negative = first < -1e-8
        curves += 1
        diffs += len(first)
        violations += int(negative.sum())
        drop_sum += float(-first[negative].sum())
        second = np.diff(y, n=2)
        seconds += len(second)
        second_abs += float(np.abs(second).sum())
        second_sq += float(np.square(second).sum())
    return dict(curves=curves, diffs=diffs,
                monotonic_violation_rate=violations/diffs if diffs else np.nan,
                mean_negative_log_drop=drop_sum/diffs if diffs else np.nan,
                mean_abs_second_log_diff=second_abs/seconds if seconds else np.nan,
                rmse_second_log_diff=math.sqrt(second_sq/seconds) if seconds else np.nan)
