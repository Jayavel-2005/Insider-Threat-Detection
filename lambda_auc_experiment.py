from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from hyperparam_sweep_utils import (
    build_models_for_eval,
    compute_cached_sequence_artifacts,
    compute_metrics_for_alpha,
    load_checkpoint,
    load_config,
    split_processed_data,
)
from training.train_event import train_event
from training.train_time import train_time


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Paper-style lambda sweep for MP5 with sequence-level AUC/EER.",
    )
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument(
        "--lambda-list",
        type=float,
        nargs="+",
        default=[0.0, 0.001, 0.005, 0.01, 0.05, 0.1],
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=None,
        help="Alpha used during lambda comparison. Defaults to config scoring.alpha.",
    )
    parser.add_argument(
        "--beta-proto",
        type=float,
        default=None,
        help="Prototype weight used during lambda comparison. Defaults to config scoring.beta_proto.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse existing lambda-specific event checkpoints when available.",
    )
    return parser.parse_args()


def _time_model_ready(time_ckpt_dir: Path) -> bool:
    return bool(sorted(time_ckpt_dir.glob("time_epoch*.pt")))


def ensure_time_model(
    cfg: dict,
    data: dict[str, np.ndarray],
    device: torch.device,
    output_root: Path,
):
    time_ckpt_dir = output_root / "models" / "time_model"
    time_log_dir = output_root / "logs" / "time_model"

    model_cfg = cfg["model"]
    time_model = build_models_for_eval(cfg, device, int(data["x_event"].shape[-1]))[1]

    if not _time_model_ready(time_ckpt_dir):
        train_time(
            model=time_model,
            X_event=data["x_event_train"],
            X_time=data["x_time_train"],
            labels=data["labels_train"],
            user_ids=data["user_ids_train"],
            cfg=cfg,
            device=device,
            rank=0,
            world_size=1,
            log_dir=str(time_log_dir),
            ckpt_dir=str(time_ckpt_dir),
            resume=False,
        )

    latest_time_ckpt = sorted(time_ckpt_dir.glob("time_epoch*.pt"))[-1]
    load_checkpoint(time_model, latest_time_ckpt, device)
    return time_model, latest_time_ckpt


def train_or_load_event_model(
    cfg: dict,
    data: dict[str, np.ndarray],
    device: torch.device,
    lambda_adv: float,
    output_root: Path,
    resume: bool,
):
    event_ckpt_dir = output_root / "models" / f"event_lambda_{lambda_adv:.4f}"
    event_log_dir = output_root / "logs" / f"event_lambda_{lambda_adv:.4f}"

    event_model = build_models_for_eval(cfg, device, int(data["x_event"].shape[-1]))[0]

    if not event_ckpt_dir.exists() or not sorted(event_ckpt_dir.glob("event_epoch*.pt")):
        cfg_lambda = deepcopy(cfg)
        cfg_lambda["training"]["event"]["lambda_adv"] = float(lambda_adv)
        train_event(
            model=event_model,
            X_event=data["x_event_train"],
            X_time=data["x_time_train"],
            labels=data["labels_train"],
            user_ids=data["user_ids_train"],
            cfg=cfg_lambda,
            device=device,
            rank=0,
            world_size=1,
            log_dir=str(event_log_dir),
            ckpt_dir=str(event_ckpt_dir),
            resume=False,
        )
    elif resume:
        cfg_lambda = deepcopy(cfg)
        cfg_lambda["training"]["event"]["lambda_adv"] = float(lambda_adv)
        train_event(
            model=event_model,
            X_event=data["x_event_train"],
            X_time=data["x_time_train"],
            labels=data["labels_train"],
            user_ids=data["user_ids_train"],
            cfg=cfg_lambda,
            device=device,
            rank=0,
            world_size=1,
            log_dir=str(event_log_dir),
            ckpt_dir=str(event_ckpt_dir),
            resume=True,
        )

    return event_model, event_ckpt_dir


def select_best_event_ckpt(
    cfg: dict,
    data: dict[str, np.ndarray],
    device: torch.device,
    event_ckpt_dir: Path,
    time_ckpt_path: Path,
    alpha: float,
    beta_proto: float,
) -> tuple[Path, float, float]:
    best_path: Path | None = None
    best_auc = -float("inf")
    best_eer = float("nan")

    time_model = build_models_for_eval(cfg, device, int(data["x_event"].shape[-1]))[1]
    load_checkpoint(time_model, time_ckpt_path, device)

    for event_ckpt_path in sorted(event_ckpt_dir.glob("event_epoch*.pt")):
        artifacts = compute_cached_sequence_artifacts(
            cfg=cfg,
            data=data,
            device=device,
            event_ckpt_path=event_ckpt_path,
            time_ckpt_path=time_ckpt_path,
        )
        metrics = compute_metrics_for_alpha(
            artifacts=artifacts,
            alpha=alpha,
            beta_proto=beta_proto,
        )
        if float(metrics["auc"]) > best_auc:
            best_auc = float(metrics["auc"])
            best_eer = float(metrics["eer"])
            best_path = event_ckpt_path

    if best_path is None:
        raise FileNotFoundError(f"No event checkpoints found in {event_ckpt_dir}")

    return best_path, best_auc, best_eer


def save_outputs(results_df: pd.DataFrame, output_root: Path) -> None:
    results_dir = output_root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    csv_path = results_dir / "lambda_auc_results.csv"
    json_path = results_dir / "lambda_auc_results.json"
    plot_path = results_dir / "lambda_auc_curve.png"

    results_df.to_csv(csv_path, index=False)
    json_path.write_text(results_df.to_json(orient="records", indent=2), encoding="utf-8")

    best_idx = int(results_df["auc"].idxmax())
    best_lambda = float(results_df.loc[best_idx, "lambda_adv"])
    best_auc = float(results_df.loc[best_idx, "auc"])

    fig, ax1 = plt.subplots(figsize=(10, 6), dpi=160)
    ax2 = ax1.twinx()

    ax1.plot(
        results_df["lambda_adv"],
        results_df["auc"],
        color="royalblue",
        marker="o",
        linestyle="-.",
        linewidth=1.8,
        label="AUC",
    )
    ax2.plot(
        results_df["lambda_adv"],
        results_df["eer"],
        color="tomato",
        marker="s",
        linestyle="--",
        linewidth=1.6,
        label="EER",
    )

    for _, row in results_df.iterrows():
        ax1.text(row["lambda_adv"], row["auc"] + 0.0008, f"{row['auc']:.4f}", ha="center", fontsize=9)
        ax2.text(row["lambda_adv"], row["eer"] + 0.0005, f"{row['eer']:.4f}", ha="center", fontsize=9, color="tomato")

    ax1.set_xlabel("Value of Lamda")
    ax1.set_ylabel("AUC")
    ax2.set_ylabel("EER")
    ax1.set_title("Lambda Sweep on MP5 Sequence-Level AUC/EER")
    ax1.grid(alpha=0.25)
    ax1.scatter([best_lambda], [best_auc], color="black", s=45, zorder=5)

    lines = ax1.get_lines() + ax2.get_lines()
    labels = [line.get_label() for line in lines]
    ax1.legend(lines, labels, loc="upper right")

    plt.tight_layout()
    plt.savefig(plot_path)
    plt.close(fig)

    print(f"Saved CSV: {csv_path}")
    print(f"Saved JSON: {json_path}")
    print(f"Saved plot: {plot_path}")
    print(f"Best lambda: {best_lambda:.4f}")
    print(f"Best sequence AUC: {best_auc:.6f}")


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    data = split_processed_data(cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    alpha = float(cfg["scoring"]["alpha"] if args.alpha is None else args.alpha)
    beta_proto = float(cfg["scoring"]["beta_proto"] if args.beta_proto is None else args.beta_proto)
    output_root = Path(cfg["project"]["output_dir"]) / "paper_style_lambda_sweep"

    _, time_ckpt_path = ensure_time_model(cfg, data, device, output_root)

    results: list[dict[str, float | str]] = []
    for lambda_adv in args.lambda_list:
        _, event_ckpt_dir = train_or_load_event_model(
            cfg=cfg,
            data=data,
            device=device,
            lambda_adv=float(lambda_adv),
            output_root=output_root,
            resume=args.resume,
        )
        best_event_ckpt, auc, eer = select_best_event_ckpt(
            cfg=cfg,
            data=data,
            device=device,
            event_ckpt_dir=event_ckpt_dir,
            time_ckpt_path=time_ckpt_path,
            alpha=alpha,
            beta_proto=beta_proto,
        )
        results.append(
            {
                "lambda_adv": float(lambda_adv),
                "alpha": alpha,
                "beta_proto": beta_proto,
                "auc": auc,
                "eer": eer,
                "event_ckpt": str(best_event_ckpt),
                "time_ckpt": str(time_ckpt_path),
            }
        )

    results_df = pd.DataFrame(results).sort_values("lambda_adv").reset_index(drop=True)
    save_outputs(results_df, output_root)


if __name__ == "__main__":
    main()
