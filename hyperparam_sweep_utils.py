from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import yaml

from evaluation.metrics import (
    build_user_prototypes,
    compute_auc,
    compute_combined_score,
    compute_eer,
    compute_event_latents,
    compute_prototype_distances,
    compute_reconstruction_errors,
    compute_roc,
)
from main import build_models, load_processed_data
from utils.ddp_utils import unwrap_model


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def split_processed_data(cfg: dict) -> dict[str, np.ndarray]:
    processed_dir = Path(cfg["paths"]["processed_dir"])
    x_event, x_time, labels, user_ids, split = load_processed_data(processed_dir)

    train_mask = split == "train"
    eval_mask = split == "eval"

    return {
        "x_event": x_event,
        "x_time": x_time,
        "labels": labels,
        "user_ids": user_ids,
        "split": split,
        "x_event_train": x_event[train_mask],
        "x_time_train": x_time[train_mask],
        "labels_train": labels[train_mask],
        "user_ids_train": user_ids[train_mask],
        "x_event_eval": x_event[eval_mask],
        "x_time_eval": x_time[eval_mask],
        "labels_eval": labels[eval_mask],
        "user_ids_eval": user_ids[eval_mask],
    }


def build_sequence_datasets(data: dict[str, np.ndarray], cfg: dict):
    from evaluation.metrics import _build_train_eval_datasets

    return _build_train_eval_datasets(
        data["x_event_train"],
        data["x_time_train"],
        data["labels_train"],
        data["user_ids_train"],
        data["x_event_eval"],
        data["x_time_eval"],
        data["labels_eval"],
        data["user_ids_eval"],
        int(cfg["data"]["seq_len"]),
        cfg["data"].get("stride", None),
    )


def build_models_for_eval(cfg: dict, device: torch.device, feature_dim: int):
    event_model, time_model = build_models(cfg, device, feature_dim)
    event_model.eval()
    time_model.eval()
    return event_model, time_model


def load_checkpoint(model, ckpt_path: Path, device: torch.device) -> dict:
    ckpt = torch.load(ckpt_path, map_location=device)
    unwrap_model(model).load_state_dict(ckpt["model_state"])
    return ckpt


def resolve_latest_checkpoint(ckpt_dir: Path, prefix: str) -> Path:
    candidates = sorted(ckpt_dir.glob(f"{prefix}*.pt"))
    if not candidates:
        raise FileNotFoundError(f"No checkpoints found for prefix '{prefix}' in {ckpt_dir}")
    return candidates[-1]


def resolve_best_event_time_pair(
    cfg: dict,
    data: dict[str, np.ndarray],
    device: torch.device,
    checkpoint_dir: Path | None = None,
) -> tuple[Path, Path, float]:
    from evaluation.metrics import compute_sequence_metrics

    ckpt_dir = Path(checkpoint_dir or cfg["paths"]["checkpoint_dir"])
    event_ckpts = sorted(ckpt_dir.glob("event_epoch*.pt"))
    time_ckpts = sorted(ckpt_dir.glob("time_epoch*.pt"))
    if not event_ckpts or not time_ckpts:
        raise FileNotFoundError(
            f"Missing checkpoints in {ckpt_dir}. Expected event_epoch*.pt and time_epoch*.pt"
        )

    time_by_epoch: dict[int, Path] = {}
    for path in time_ckpts:
        ckpt = torch.load(path, map_location=device)
        time_by_epoch[int(ckpt["epoch"])] = path

    event_model, time_model = build_models_for_eval(cfg, device, int(data["x_event"].shape[-1]))

    best_event: Path | None = None
    best_time: Path | None = None
    best_auc = -float("inf")

    for event_path in event_ckpts:
        event_ckpt = load_checkpoint(event_model, event_path, device)
        epoch = int(event_ckpt["epoch"])
        time_path = time_by_epoch.get(epoch)
        if time_path is None:
            continue
        load_checkpoint(time_model, time_path, device)

        metrics = compute_sequence_metrics(
            event_model=event_model,
            time_model=time_model,
            X_event_train=data["x_event_train"],
            X_time_train=data["x_time_train"],
            labels_train=data["labels_train"],
            user_ids_train=data["user_ids_train"],
            X_event_eval=data["x_event_eval"],
            X_time_eval=data["x_time_eval"],
            labels_eval=data["labels_eval"],
            user_ids_eval=data["user_ids_eval"],
            cfg=cfg,
            device=device,
        )
        auc = float(metrics["auc"])
        if auc > best_auc:
            best_auc = auc
            best_event = event_path
            best_time = time_path

    if best_event is None or best_time is None:
        raise RuntimeError(f"Could not find any matched event/time checkpoint pairs in {ckpt_dir}")

    return best_event, best_time, best_auc


def compute_cached_sequence_artifacts(
    cfg: dict,
    data: dict[str, np.ndarray],
    device: torch.device,
    event_ckpt_path: Path,
    time_ckpt_path: Path,
) -> dict[str, np.ndarray]:
    event_model, time_model = build_models_for_eval(cfg, device, int(data["x_event"].shape[-1]))
    load_checkpoint(event_model, event_ckpt_path, device)
    load_checkpoint(time_model, time_ckpt_path, device)

    train_dataset, eval_dataset = build_sequence_datasets(data, cfg)

    er_event, er_time, seq_user_ids, seq_labels = compute_reconstruction_errors(
        event_model, time_model, eval_dataset, device
    )
    train_latents, train_seq_user_ids, _ = compute_event_latents(
        event_model, train_dataset, device
    )
    eval_latents, _, _ = compute_event_latents(
        event_model, eval_dataset, device
    )
    prototypes, global_proto = build_user_prototypes(train_latents, train_seq_user_ids)
    proto_distance = compute_prototype_distances(
        eval_latents,
        seq_user_ids,
        prototypes,
        global_proto,
    )

    return {
        "er_event": er_event,
        "er_time": er_time,
        "seq_user_ids": seq_user_ids,
        "seq_labels": seq_labels,
        "proto_distance": proto_distance,
    }


def compute_metrics_for_alpha(
    artifacts: dict[str, np.ndarray],
    alpha: float,
    beta_proto: float,
) -> dict[str, float]:
    scores = compute_combined_score(
        artifacts["er_event"],
        artifacts["er_time"],
        alpha=alpha,
        proto_distance=artifacts["proto_distance"],
        beta_proto=beta_proto,
        labels=artifacts["seq_labels"],
    )
    fpr, tpr, _ = compute_roc(scores, artifacts["seq_labels"])
    return {
        "auc": compute_auc(fpr, tpr),
        "eer": compute_eer(fpr, tpr),
    }


def make_cfg_with_overrides(
    cfg: dict,
    *,
    alpha: float | None = None,
    lambda_adv: float | None = None,
) -> dict:
    cfg_copy = deepcopy(cfg)
    if alpha is not None:
        cfg_copy["scoring"]["alpha"] = float(alpha)
    if lambda_adv is not None:
        cfg_copy["training"]["event"]["lambda_adv"] = float(lambda_adv)
    return cfg_copy
