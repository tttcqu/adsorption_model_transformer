#!/usr/bin/env python3
"""Mechanism-guided, curve-level Transformer for multigas MOF/COF adsorption."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch.utils.data import DataLoader, Dataset

import prepared_data as base


SCRIPT_DIR = Path(__file__).resolve().parent
CURVE_KEYS = ["framework_id", "gas_key", "temperature_K"]
MECHANISM_GROUPS = {
    "capacity": ["density_g_cm3", "ASA_m2_cm3", "GSA_m2_g", "VF", "PV_cm3_g"],
    "confinement": [
        "LCD_A", "PLD_A",
        "cof_pore_shape_LCD_over_PLD", "geom_nearest_mean_A",
    ],
    "dispersion": [
        "cof_frac_C", "cof_aromatic_proxy_C_over_H",
    ],
    "electrostatic": [
        "gas_abs_mu_D", "gas_abs_quadrupole_DA", "gas_alpha_A3", "cof_hetero_atom_fraction",
        "cof_frac_N", "cof_frac_O", "cof_frac_F", "cof_frac_S", "geom_frac_O",
    ],
    "heterogeneity": [
        "geom_n_element_types", "geom_pair_std_A", "geom_pair_q25_A", "geom_pair_q75_A",
        "cof_cell_anisotropy", "cof_pore_shape_LCD_over_PLD", "cof_hetero_atom_fraction",
    ],
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--loading", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--frameworks", default="mof,cof")
    p.add_argument("--pressure-max-pa", type=float, default=1_000_000.0)
    p.add_argument("--val-size", type=float, default=0.20)
    p.add_argument("--test-size", type=float, default=0.10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--hidden-dim", type=int, default=192)
    p.add_argument("--nhead", type=int, default=8)
    p.add_argument("--encoder-layers", type=int, default=2)
    p.add_argument("--decoder-layers", type=int, default=3)
    p.add_argument("--ffn-multiplier", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.10)
    p.add_argument("--curve-batch-size", type=int, default=128)
    p.add_argument("--eval-batch-size", type=int, default=256)
    p.add_argument("--epochs", type=int, default=600)
    p.add_argument("--patience", type=int, default=80)
    p.add_argument("--min-epochs", type=int, default=120)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--ensemble-size", type=int, default=5)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--endpoint-weight", type=float, default=0.25)
    p.add_argument("--target-shape-weight", type=float, default=0.10)
    p.add_argument("--smooth-weight", type=float, default=0.002)
    p.add_argument("--shape-prototypes", default="")
    p.add_argument("--shape-prototype-config", default="")
    p.add_argument("--shape-consistency-weight", type=float, default=0.001)
    p.add_argument("--use-public-teacher", action="store_true")
    p.add_argument("--distill-weight", type=float, default=0.0)
    p.add_argument("--reliability-weight", type=float, default=0.05)
    p.add_argument("--reliability-threshold", type=float, default=0.0)
    p.add_argument("--distill-anneal-epochs", type=int, default=0,
                   help="Linearly reduce public distillation and reliability weights to zero over this many epochs.")
    p.add_argument("--select-after-anneal", action="store_true",
                   help="Select the final checkpoint only after the public-teacher weight reaches zero.")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--reuse-existing-models", action="store_true", help="Reuse completed model_seed_*.pt files and train only missing seeds.")
    p.add_argument("--cpu", action="store_true")
    return p.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.benchmark = True


def standardization_stats(train: pd.DataFrame, groups: dict[str, list[str]]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    out = {}
    for name, cols in groups.items():
        values = train[cols].to_numpy(np.float32)
        mean = np.nanmean(values, axis=0).astype(np.float32)
        std = np.nanstd(values, axis=0).astype(np.float32)
        std[std < 1e-6] = 1.0
        out[name] = (mean, std)
    return out


class IsothermCurveDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, groups: dict[str, list[str]], stats, include_degenerate=True):
        self.curves = []
        ordered = frame.sort_values(CURVE_KEYS + ["pressure_Pa"])
        for _, sub in ordered.groupby(CURVE_KEYS, sort=False):
            if len(sub) < 2 and not include_degenerate:
                continue
            sub = sub.copy()
            arrays = {}
            for name, cols in groups.items():
                value = sub.iloc[[0]][cols].to_numpy(np.float32).reshape(-1)
                mean, std = stats[name]
                arrays[name] = ((value - mean) / std).astype(np.float32)
            arrays["pressure"] = sub["pressure_log10"].to_numpy(np.float32)
            arrays["target"] = sub["target_log1p_q"].to_numpy(np.float32)
            q=sub["abs_loading_molkg"].to_numpy(float)
            arrays["shape_valid"] = np.bool_(len(sub)>=2 and np.nanmax(q)>1e-10)
            arrays["shape_prior"] = sub.get("shape_prior_at_p", pd.Series(0.0, index=sub.index)).to_numpy(np.float32)
            arrays["teacher_shape"] = sub.get("teacher_shape", pd.Series(np.nan, index=sub.index)).to_numpy(np.float32)
            arrays["teacher_reliability"] = np.float32(sub.get("teacher_reliability", pd.Series(np.nan, index=sub.index)).iloc[0])
            arrays["row_index"] = sub.index.to_numpy(np.int64).copy()
            self.curves.append(arrays)

    def __len__(self):
        return len(self.curves)

    def __getitem__(self, index):
        return self.curves[index]


def collate_curves(samples):
    batch_size = len(samples)
    max_len = max(len(x["pressure"]) for x in samples)
    lengths = torch.tensor([len(x["pressure"]) for x in samples], dtype=torch.long)
    mask = torch.arange(max_len).unsqueeze(0) < lengths.unsqueeze(1)
    out = {"lengths": lengths, "mask": mask, "teacher_reliability": torch.tensor([x["teacher_reliability"] for x in samples],dtype=torch.float32),
           "shape_valid": torch.tensor([bool(x["shape_valid"]) for x in samples],dtype=torch.bool)}
    for name in ["framework", "gas", "geometry", "temperature", *MECHANISM_GROUPS]:
        out[name] = torch.tensor(np.stack([x[name] for x in samples]), dtype=torch.float32)
    for name in ["pressure", "target", "shape_prior", "teacher_shape"]:
        values = torch.zeros((batch_size, max_len), dtype=torch.float32)
        for i, sample in enumerate(samples):
            values[i, : lengths[i]] = torch.from_numpy(sample[name])
        out[name] = values
    row_index = torch.full((batch_size, max_len), -1, dtype=torch.long)
    for i, sample in enumerate(samples):
        row_index[i, : lengths[i]] = torch.from_numpy(sample["row_index"])
    out["row_index"] = row_index
    return out


class FeatureToken(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(),
        )

    def forward(self, x):
        return self.net(x)


class MechanismIsothermTransformer(nn.Module):
    """Predict endpoint capacity and a monotonic pressure-allocation distribution."""

    def __init__(self, dims: dict[str, int], args: argparse.Namespace):
        super().__init__()
        d = args.hidden_dim
        self.mechanism_names = list(MECHANISM_GROUPS)
        token_names = ["framework", "gas", "geometry", "temperature", *self.mechanism_names]
        self.token_names = token_names
        self.feature_tokens = nn.ModuleDict({name: FeatureToken(dims[name], d, args.dropout) for name in token_names})
        self.token_type = nn.Parameter(torch.randn(1, len(token_names), d) * 0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=args.nhead, dim_feedforward=d * args.ffn_multiplier,
            dropout=args.dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.context_encoder = nn.TransformerEncoder(enc_layer, num_layers=args.encoder_layers, norm=nn.LayerNorm(d))
        dec_layer = nn.TransformerDecoderLayer(
            d_model=d, nhead=args.nhead, dim_feedforward=d * args.ffn_multiplier,
            dropout=args.dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.curve_decoder = nn.TransformerDecoder(dec_layer, num_layers=args.decoder_layers, norm=nn.LayerNorm(d))
        self.pressure_mlp = FeatureToken(7, d, args.dropout)
        self.pressure_type = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.shape_base = nn.Linear(d, 1)
        self.mechanism_query = nn.Linear(d, d, bias=False)
        self.mechanism_key = nn.Linear(d, d, bias=False)
        self.mechanism_scale = nn.Parameter(torch.full((len(self.mechanism_names),), 0.10))
        self.capacity_head = nn.Sequential(
            nn.Linear(d * 2, d), nn.GELU(), nn.Dropout(args.dropout), nn.Linear(d, 1), nn.Softplus(),
        )
        self.reliability_head = nn.Sequential(nn.Linear(d, d//2), nn.GELU(), nn.Linear(d//2, 1), nn.Sigmoid())

    @staticmethod
    def pressure_features(pressure_log10):
        x = pressure_log10 / 6.0
        features = [x]
        for frequency in (1.0, 2.0, 4.0):
            features.extend([torch.sin(math.pi * frequency * x), torch.cos(math.pi * frequency * x)])
        return torch.stack(features, dim=-1)

    def forward(self, batch):
        tokens = torch.stack([self.feature_tokens[name](batch[name]) for name in self.token_names], dim=1)
        memory = self.context_encoder(tokens + self.token_type)
        pressure_tokens = self.pressure_mlp(self.pressure_features(batch["pressure"])) + self.pressure_type
        decoded = self.curve_decoder(
            pressure_tokens, memory, tgt_key_padding_mask=~batch["mask"],
        )

        base_logits = self.shape_base(decoded).squeeze(-1)
        mechanism_memory = memory[:, 4:, :]
        q = self.mechanism_query(decoded)
        k = self.mechanism_key(mechanism_memory)
        mechanism_contrib = torch.einsum("bld,bmd->blm", q, k) / math.sqrt(q.shape[-1])
        mechanism_contrib = mechanism_contrib * self.mechanism_scale.view(1, 1, -1)
        logits = base_logits + mechanism_contrib.sum(dim=-1)
        logits = logits.masked_fill(~batch["mask"], -1e4)
        increments = torch.softmax(logits, dim=1) * batch["mask"].float()
        shape = torch.cumsum(increments, dim=1) * batch["mask"].float()

        batch_index = torch.arange(decoded.shape[0], device=decoded.device)
        last_hidden = decoded[batch_index, batch["lengths"] - 1]
        pooled_context = memory.mean(dim=1)
        endpoint_log1p = self.capacity_head(torch.cat([pooled_context, last_hidden], dim=-1)).squeeze(-1)
        endpoint_q = torch.expm1(endpoint_log1p).clamp_min(0.0)
        pred_q = endpoint_q.unsqueeze(1) * shape
        pred_log1p = torch.log1p(pred_q)
        return {
            "pred_log1p": pred_log1p,
            "endpoint_log1p": endpoint_log1p,
            "shape": shape,
            "increments": increments,
            "mechanism_contrib": mechanism_contrib,
            "predicted_teacher_reliability": self.reliability_head(pooled_context).squeeze(-1),
        }


def curve_loss(outputs, batch, args, distill_multiplier=1.0):
    mask = batch["mask"]
    pred = outputs["pred_log1p"]
    target = batch["target"]
    point = F.smooth_l1_loss(pred[mask], target[mask], beta=0.05)

    b = torch.arange(target.shape[0], device=target.device)
    last_target = target[b, batch["lengths"] - 1]
    endpoint = F.smooth_l1_loss(outputs["endpoint_log1p"], last_target, beta=0.05)

    target_q = torch.expm1(target).clamp_min(0.0) * mask.float()
    target_max = target_q.max(dim=1, keepdim=True).values.clamp_min(1e-6)
    target_shape = target_q / target_max
    shape_mask=mask & batch["shape_valid"][:,None]
    shape = ((outputs["shape"] - target_shape) ** 2)[shape_mask].mean() if shape_mask.any() else pred.sum()*0.0

    smooth_terms = []
    for i, length in enumerate(batch["lengths"].tolist()):
        if length >= 3:
            y = pred[i, :length]
            smooth_terms.append(((y[2:] - 2 * y[1:-1] + y[:-2]) ** 2).mean())
    smooth = torch.stack(smooth_terms).mean() if smooth_terms else pred.sum() * 0.0

    prior = batch["shape_prior"]
    valid_prior = (prior.max(dim=1).values > 0) & (batch["lengths"] >= 3)
    if valid_prior.any() and args.shape_consistency_weight > 0:
        prior_mask = mask & valid_prior.unsqueeze(1)
        public_shape = ((outputs["shape"] - prior) ** 2)[prior_mask].mean()
    else:
        public_shape = pred.sum() * 0.0

    teacher=batch["teacher_shape"]; reliability=batch["teacher_reliability"]
    valid_teacher=torch.isfinite(reliability) & (batch["lengths"]>=2)
    effective_distill_weight = args.distill_weight * distill_multiplier
    effective_reliability_weight = args.reliability_weight * distill_multiplier
    if valid_teacher.any() and effective_distill_weight > 0:
        teacher_mask=mask & valid_teacher[:,None] & torch.isfinite(teacher)
        # The public teacher is defined only up to 1 MPa, while the target curve may
        # extend to 3 MPa. Renormalize the student's cumulative shape at the highest
        # teacher-labelled pressure before comparing; otherwise 1 MPa would be
        # incorrectly treated as the endpoint of the full target curve.
        teacher_endpoint = torch.where(
            teacher_mask, outputs["shape"], torch.zeros_like(outputs["shape"])
        ).max(dim=1, keepdim=True).values.clamp_min(1e-6)
        student_shape_in_teacher_range = outputs["shape"] / teacher_endpoint
        per_point=(student_shape_in_teacher_range-torch.nan_to_num(teacher))**2
        safe_reliability=torch.nan_to_num(reliability,nan=0.0).clamp(0,1)
        threshold=float(args.reliability_threshold)
        effective_reliability=((safe_reliability-threshold)/max(1.0-threshold,1e-6)).clamp(0,1)
        distill=(per_point*effective_reliability[:,None])[teacher_mask].mean()
        reliability_loss=F.mse_loss(outputs["predicted_teacher_reliability"][valid_teacher],reliability[valid_teacher].clamp(0,1))
    else:
        distill=pred.sum()*0.0; reliability_loss=pred.sum()*0.0

    total = (
        point
        + args.endpoint_weight * endpoint
        + args.target_shape_weight * shape
        + args.smooth_weight * smooth
        + args.shape_consistency_weight * public_shape
        + effective_distill_weight * distill
        + effective_reliability_weight * reliability_loss
    )
    return total, {
        "point_loss": point, "endpoint_loss": endpoint, "target_shape_loss": shape,
        "smooth_loss": smooth, "public_shape_loss": public_shape,
        "distill_loss": distill, "reliability_loss": reliability_loss,
    }


def distillation_multiplier(epoch, anneal_epochs):
    if anneal_epochs <= 0:
        return 1.0
    if anneal_epochs == 1:
        return 0.0
    return max(1.0 - (epoch - 1) / (anneal_epochs - 1), 0.0)


def move_batch(batch, device):
    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


@torch.no_grad()
def predict_curves(model, loader, device, n_rows, save_explanations=False):
    model.eval()
    pred = np.full(n_rows, np.nan, dtype=np.float32)
    shape = np.full(n_rows, np.nan, dtype=np.float32)
    increments = np.full(n_rows, np.nan, dtype=np.float32)
    endpoint = np.full(n_rows, np.nan, dtype=np.float32)
    contributions = np.full((n_rows, len(MECHANISM_GROUPS)), np.nan, dtype=np.float32)
    for batch in loader:
        batch = move_batch(batch, device)
        with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
            out = model(batch)
        valid = batch["mask"]
        rows = batch["row_index"][valid].cpu().numpy()
        pred[rows] = out["pred_log1p"][valid].float().cpu().numpy()
        if save_explanations:
            shape[rows] = out["shape"][valid].float().cpu().numpy()
            increments[rows] = out["increments"][valid].float().cpu().numpy()
            repeated_endpoint = out["endpoint_log1p"].unsqueeze(1).expand_as(valid)
            endpoint[rows] = repeated_endpoint[valid].float().cpu().numpy()
            contributions[rows] = out["mechanism_contrib"][valid].float().cpu().numpy()
    return pred, shape, increments, endpoint, contributions


def train_one(seed, data, groups, args, device, out_dir):
    seed_everything(seed)
    train = data[data["split"] == "train"].copy()
    val = data[data["split"] == "val"].copy().reset_index(drop=True)
    stats = standardization_stats(train, groups)
    train_ds = IsothermCurveDataset(train, groups, stats)
    val_ds = IsothermCurveDataset(val, groups, stats)
    loader_args = dict(num_workers=args.num_workers, collate_fn=collate_curves, pin_memory=device.type == "cuda")
    train_loader = DataLoader(train_ds, batch_size=args.curve_batch_size, shuffle=True, **loader_args)
    val_loader = DataLoader(val_ds, batch_size=args.eval_batch_size, shuffle=False, **loader_args)

    dims = {name: len(cols) for name, cols in groups.items()}
    model = MechanismIsothermTransformer(dims, args).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.6, patience=15, min_lr=2e-6)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
    latest_path = out_dir / f"checkpoint_seed_{seed}.pt"
    best_path = out_dir / f"model_seed_{seed}.pt"
    start_epoch, best_val, wait, history = 1, float("inf"), 0, []

    if args.resume and latest_path.exists():
        checkpoint = torch.load(latest_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scaler.load_state_dict(checkpoint["scaler"])
        start_epoch = checkpoint["epoch"] + 1
        best_val = checkpoint["best_val"]
        wait = checkpoint["wait"]
        history = checkpoint["history"]
        print(f"Resuming seed {seed} from epoch {start_epoch}", flush=True)

    epoch_started = time.time()
    selection_start_epoch = args.distill_anneal_epochs if args.select_after_anneal else 1
    selection_start_epoch = max(selection_start_epoch, 1)
    for epoch in range(start_epoch, args.epochs + 1):
        distill_multiplier = distillation_multiplier(epoch, args.distill_anneal_epochs)
        model.train()
        totals = []
        parts = {name: [] for name in ["point_loss", "endpoint_loss", "target_shape_loss", "smooth_loss", "public_shape_loss", "distill_loss", "reliability_loss"]}
        for batch in train_loader:
            batch = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
                outputs = model(batch)
                loss, loss_parts = curve_loss(outputs, batch, args, distill_multiplier)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite training loss: seed={seed}, epoch={epoch}")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(optimizer)
            scaler.update()
            totals.append(float(loss.detach().cpu()))
            for name, value in loss_parts.items():
                parts[name].append(float(value.detach().cpu()))

        val_pred, _, _, _, _ = predict_curves(model, val_loader, device, len(val))
        valid = np.isfinite(val_pred)
        if not valid.all():
            raise RuntimeError(f"Nonfinite validation predictions: seed={seed}, epoch={epoch}")
        val_rmse = math.sqrt(mean_squared_error(val.loc[valid, "target_log1p_q"], val_pred[valid]))
        scheduler.step(val_rmse)
        row = {
            "seed": seed, "epoch": epoch, "train_loss": float(np.mean(totals)),
            "val_log_rmse": val_rmse, "lr": optimizer.param_groups[0]["lr"],
            "distill_multiplier": distill_multiplier,
            "effective_distill_weight": args.distill_weight * distill_multiplier,
            "effective_reliability_weight": args.reliability_weight * distill_multiplier,
            **{name: float(np.mean(values)) for name, values in parts.items()},
        }
        history.append(row)
        eligible = epoch >= selection_start_epoch
        improved = eligible and val_rmse < best_val - 1e-6
        if improved:
            best_val, wait = val_rmse, 0
            torch.save({
                "model": model.state_dict(), "stats": stats, "groups": groups, "args": vars(args),
                "best_val_log_rmse": best_val,
            }, best_path)
        elif eligible:
            wait += 1
        else:
            wait = 0

        if improved or epoch == 1 or epoch % 5 == 0:
            elapsed = (time.time() - epoch_started) / 60
            print(
                f"seed={seed} epoch={epoch:04d} train={row['train_loss']:.5f} "
                f"val_log_rmse={val_rmse:.5f} best={best_val:.5f} lr={row['lr']:.2e} "
                f"distill_mult={distill_multiplier:.3f} "
                f"elapsed_min={elapsed:.1f}", flush=True,
            )
        if epoch % 5 == 0 or improved:
            torch.save({
                "epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(), "best_val": best_val, "wait": wait, "history": history,
            }, latest_path)
        if epoch >= args.min_epochs and wait >= args.patience:
            print(f"Early stopping seed={seed} at epoch={epoch}", flush=True)
            break

    best = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(best["model"])
    return model, stats, pd.DataFrame(history), best_val


def load_trained_seed(seed, groups, args, device, out_dir):
    path=out_dir/f"model_seed_{seed}.pt"
    checkpoint=torch.load(path,map_location=device,weights_only=False)
    dims={name:len(cols) for name,cols in groups.items()}
    model=MechanismIsothermTransformer(dims,args).to(device)
    model.load_state_dict(checkpoint["model"])
    return model,checkpoint["stats"],float(checkpoint.get("best_val_log_rmse",np.nan))


def loading_metrics(frame):
    y = frame["abs_loading_molkg"].to_numpy(float)
    p = frame["pred_abs_loading_molkg"].to_numpy(float)
    error = np.abs(p - y)
    return {
        "n": len(frame), "mae_molkg": mean_absolute_error(y, p),
        "rmse_molkg": math.sqrt(mean_squared_error(y, p)),
        "r2": r2_score(y, p), "median_ae_molkg": np.median(error), "p90_ae_molkg": np.quantile(error, 0.9),
    }


def build_metric_table(test):
    rows = [{"split": "test", "subset_type": None, "subset": None, **loading_metrics(test)}]
    for subset_type, column in [("gas", "gas_key"), ("framework_type", "framework_type")]:
        for value, sub in test.groupby(column):
            rows.append({"split": "test", "subset_type": subset_type, "subset": value, **loading_metrics(sub)})
    return pd.DataFrame(rows)


def curve_summary(frame):
    rows = []
    for key, sub in frame.sort_values(CURVE_KEYS + ["pressure_Pa"]).groupby(CURVE_KEYS, sort=False):
        p = sub["pressure_Pa"].to_numpy(float)
        shape = sub["pred_shape_fraction"].to_numpy(float)
        inc = np.clip(sub["pred_shape_increment"].to_numpy(float), 1e-12, None)
        p50_index = int(np.argmax(shape >= 0.5)) if np.any(shape >= 0.5) else len(shape) - 1
        peaks = int(np.sum((inc[1:-1] > inc[:-2]) & (inc[1:-1] >= inc[2:]))) if len(inc) >= 3 else 0
        rows.append({
            "framework_id": key[0], "gas_key": key[1], "temperature_K": key[2],
            "pred_P50_Pa": p[p50_index],
            "pred_low_pressure_fraction_at_0p1MPa": float(np.interp(100_000.0, p, shape)),
            "pred_increment_entropy": float(-(inc * np.log(inc)).sum()),
            "pred_peak_pressure_Pa": p[int(np.argmax(inc))], "pred_internal_peak_count": peaks,
        })
    return pd.DataFrame(rows)


def mechanism_summary(test):
    work = test.copy()
    work["pressure_region"] = pd.cut(
        work["pressure_Pa"], bins=[0, 10_000, 100_000, np.inf], labels=["low", "mid", "high"], include_lowest=True,
    )
    rows = []
    groupings = [("overall", None), ("gas", "gas_key"), ("framework_type", "framework_type"), ("pressure_region", "pressure_region")]
    for subset_type, column in groupings:
        groups = [("all", work)] if column is None else work.groupby(column, observed=True)
        for subset, sub in groups:
            for name in MECHANISM_GROUPS:
                values = sub[f"mechanism_{name}_logit"].to_numpy(float)
                rows.append({
                    "subset_type": subset_type, "subset": subset, "mechanism": name, "n": len(sub),
                    "mean_signed_logit": np.mean(values), "mean_abs_logit": np.mean(np.abs(values)),
                })
    return pd.DataFrame(rows)


def main():
    args = parse_args()
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"Device: {device}; CUDA devices: {torch.cuda.device_count()}", flush=True)

    data, framework_cols, gas_cols, geometry_cols, _ = base.build_dataset(args, out_dir)
    if args.use_public_teacher:
        print(f"Cached teacher labels for {int(data['teacher_shape'].notna().sum())} target training points.",flush=True)
    else:
        data["teacher_shape"]=np.nan; data["teacher_reliability"]=np.nan
    data = data.reset_index(drop=True)
    groups = {
        "framework": framework_cols, "gas": gas_cols, "geometry": geometry_cols,
        "temperature": ["temperature_K"], **MECHANISM_GROUPS,
    }
    split_counts = data.groupby("split")["framework_id"].agg(points="size", frameworks="nunique").reset_index()
    curve_counts = data.groupby("split").apply(lambda x: x[CURVE_KEYS].drop_duplicates().shape[0]).rename("curves").reset_index()
    split_counts = split_counts.merge(curve_counts, on="split")
    split_counts.to_csv(out_dir / "split_counts.csv", index=False, encoding="utf-8-sig")
    with (out_dir / "input_features.json").open("w", encoding="utf-8") as handle:
        json.dump({
            "model": "MechanismIsothermTransformer", "feature_groups": groups,
            "pressure_representation": "continuous log10(P) pressure tokens with Fourier features",
            "output": "endpoint capacity times cumulative nonnegative pressure-allocation increments",
            "split": "Original 7:2:1 framework membership preserved after removing pentane/methanol",
        }, handle, indent=2)
    with (out_dir / "distillation_config.json").open("w", encoding="utf-8") as handle:
        json.dump({
            "teacher_labels": "cached in master table; train only" if args.use_public_teacher else "disabled",
            "distill_weight": args.distill_weight,
            "reliability_weight": args.reliability_weight,
            "reliability_threshold": args.reliability_threshold,
            "effective_reliability": "max((r-r0)/(1-r0), 0)",
            "distill_anneal_epochs": args.distill_anneal_epochs,
            "select_after_anneal": args.select_after_anneal,
            "schedule": "linear from 1 to 0; both distillation and teacher-reliability auxiliary losses are annealed",
            "cross_pressure_normalization": "student cumulative shape is renormalized at the highest teacher-labelled pressure (1 MPa); target point/shape losses still use all pressures",
        }, handle, indent=2)
    print(split_counts.to_string(index=False), flush=True)

    test = data[data["split"] == "test"].copy().reset_index(drop=True)
    all_pred, all_shape, all_inc, all_endpoint, all_contrib = [], [], [], [], []
    histories, model_rows, seed_metric_frames = [], [], []
    for ensemble_index in range(args.ensemble_size):
        seed = args.seed + ensemble_index * 100
        completed_path=out_dir/f"model_seed_{seed}.pt"
        if args.reuse_existing_models and completed_path.exists():
            model,stats,best_val=load_trained_seed(seed,groups,args,device,out_dir)
            history=pd.DataFrame()
            print(f"Reused completed model seed {seed}; best val log RMSE={best_val:.5f}",flush=True)
        else:
            model, stats, history, best_val = train_one(seed, data, groups, args, device, out_dir)
        if not history.empty: histories.append(history)
        model_rows.append({"seed": seed, "best_val_log_rmse": best_val})
        test_ds = IsothermCurveDataset(test, groups, stats)
        test_loader = DataLoader(
            test_ds, batch_size=args.eval_batch_size, shuffle=False, num_workers=args.num_workers,
            collate_fn=collate_curves, pin_memory=device.type == "cuda",
        )
        pred, shape, inc, endpoint, contrib = predict_curves(model, test_loader, device, len(test), True)
        if not np.isfinite(pred).all() or not np.isfinite(np.expm1(pred)).all():
            raise RuntimeError(f"Nonfinite test predictions for seed {seed}")
        all_pred.append(pred); all_shape.append(shape); all_inc.append(inc); all_endpoint.append(endpoint); all_contrib.append(contrib)
        seed_test=test.copy()
        seed_test["pred_abs_loading_molkg"]=np.clip(np.expm1(pred),0,None)
        seed_metrics=build_metric_table(seed_test); seed_metrics.insert(0,"seed",seed); seed_metric_frames.append(seed_metrics)
        print(f"Finished ensemble seed {seed}; best val log RMSE={best_val:.5f}", flush=True)

    pred_stack = np.stack(all_pred)
    missing=np.flatnonzero(~np.isfinite(pred_stack).any(axis=0))
    if len(missing):
        raise RuntimeError(f"Prediction coverage failure: {len(missing)} test rows have no prediction")
    test["pred_log1p_q"] = np.nanmean(pred_stack, axis=0)
    test["pred_log1p_q_std"] = np.nanstd(pred_stack, axis=0)
    test["pred_abs_loading_molkg"] = np.clip(np.expm1(test["pred_log1p_q"]), 0.0, None)
    test["abs_error_molkg"] = np.abs(test["pred_abs_loading_molkg"] - test["abs_loading_molkg"])
    test["pred_shape_fraction"] = np.nanmean(np.stack(all_shape), axis=0)
    test["pred_shape_increment"] = np.nanmean(np.stack(all_inc), axis=0)
    test["pred_endpoint_log1p_q"] = np.nanmean(np.stack(all_endpoint), axis=0)
    mean_contrib = np.nanmean(np.stack(all_contrib), axis=0)
    for index, name in enumerate(MECHANISM_GROUPS):
        test[f"mechanism_{name}_logit"] = mean_contrib[:, index]

    metrics = build_metric_table(test)
    metrics.to_csv(out_dir / "isobutane_style_loading_metrics.csv", index=False, encoding="utf-8-sig")
    metrics[metrics["subset_type"] == "gas"].sort_values("r2").to_csv(out_dir / "test_metrics_by_gas.csv", index=False, encoding="utf-8-sig")
    test.to_csv(out_dir / "isobutane_style_test_predictions.csv.gz", index=False)
    curve_summary(test).to_csv(out_dir / "curve_mechanism_summary.csv", index=False, encoding="utf-8-sig")
    mechanism_summary(test).to_csv(out_dir / "mechanism_channel_summary.csv", index=False, encoding="utf-8-sig")
    if histories:
        new_history=pd.concat(histories,ignore_index=True)
        history_path=out_dir/"training_history.csv"
        if history_path.exists() and args.reuse_existing_models:
            old=pd.read_csv(history_path); new_history=pd.concat([old,new_history],ignore_index=True).drop_duplicates(["seed","epoch"],keep="last")
        new_history.to_csv(history_path,index=False,encoding="utf-8-sig")
    seed_metrics=pd.concat(seed_metric_frames,ignore_index=True)
    seed_metrics.to_csv(out_dir/"per_seed_test_metrics.csv",index=False,encoding="utf-8-sig")
    summary=(seed_metrics.groupby(["subset_type","subset"],dropna=False)
             .agg(seeds=("seed","nunique"),mae_mean=("mae_molkg","mean"),mae_std=("mae_molkg","std"),
                  rmse_mean=("rmse_molkg","mean"),rmse_std=("rmse_molkg","std"),r2_mean=("r2","mean"),r2_std=("r2","std")).reset_index())
    summary.to_csv(out_dir/"per_seed_metrics_mean_std.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(model_rows).to_csv(out_dir / "ensemble_models.csv", index=False, encoding="utf-8-sig")
    with (out_dir / "training_table_reference.json").open("w", encoding="utf-8") as handle:
        json.dump({"master_table": str(Path(args.loading).resolve()), "rows": len(data)}, handle, indent=2)
    shape_rows = []
    for label, column in [("true", "abs_loading_molkg"), ("pred", "pred_abs_loading_molkg")]:
        row = {"split": "test", "subset_type": None, "subset": None, "curve_value": label}
        row.update(base.calc_curve_shape_metrics(test, column)); shape_rows.append(row)
        for gas, sub in test.groupby("gas_key"):
            row = {"split": "test", "subset_type": "gas", "subset": gas, "curve_value": label}
            row.update(base.calc_curve_shape_metrics(sub, column)); shape_rows.append(row)
        for framework_type, sub in test.groupby("framework_type"):
            row = {"split": "test", "subset_type": "framework_type", "subset": framework_type, "curve_value": label}
            row.update(base.calc_curve_shape_metrics(sub, column)); shape_rows.append(row)
    pd.DataFrame(shape_rows).to_csv(out_dir / "curve_shape_metrics.csv", index=False, encoding="utf-8-sig")

    print("\nLoading metrics:", flush=True)
    print(metrics.to_string(index=False), flush=True)
    print(f"\nWrote outputs to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
