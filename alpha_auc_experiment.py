from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from hyperparam_sweep_utils import (
    compute_cached_sequence_artifacts,
    compute_metrics_for_alpha,
    load_config,
    resolve_best_event_time_pair,
    split_processed_data,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Paper-style alpha sweep for MP5 sequence-level AUC/EER.",
    )
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--alpha-min", type=float, default=0.0)
    parser.add_argument("--alpha-max", type=float, default=1.0)
    parser.add_argument("--alpha-step", type=float, default=0.01)
    parser.add_argument("--beta-proto", type=float, default=None)
    parser.add_argument("--event-ckpt", type=str, default=None)
    parser.add_argument("--time-ckpt", type=str, default=None)
    parser.add_argument(
        "--use-latest",
        action="store_true",
        help="Use latest checkpoints instead of selecting the best event/time pair by sequence AUC.",
    )
    return parser.parse_args()


def resolve_checkpoint_paths(args: argparse.Namespace, cfg: dict, data: dict[str, np.ndarray], device: torch.device):
    ckpt_dir = Path(cfg["paths"]["checkpoint_dir"])
    if args.event_ckpt and args.time_ckpt:
        return Path(args.event_ckpt), Path(args.time_ckpt), float("nan")

    if args.use_latest:
        event_ckpts = sorted(ckpt_dir.glob("event_epoch*.pt"))
        time_ckpts = sorted(ckpt_dir.glob("time_epoch*.pt"))
        if not event_ckpts or not time_ckpts:
            raise FileNotFoundError(f"Missing checkpoints in {ckpt_dir}")
        return event_ckpts[-1], time_ckpts[-1], float("nan")

    return resolve_best_event_time_pair(cfg, data, device, ckpt_dir)


def build_results(
    args: argparse.Namespace,
    cfg: dict,
    artifacts: dict[str, np.ndarray],
) -> pd.DataFrame:
    beta_proto = float(
        cfg["scoring"]["beta_proto"] if args.beta_proto is None else args.beta_proto
    )

    alpha_values = np.round(
        np.arange(args.alpha_min, args.alpha_max + (args.alpha_step * 0.5), args.alpha_step),
        4,
    )
    rows: list[dict[str, float]] = []
    for alpha in alpha_values:
        metrics = compute_metrics_for_alpha(
            artifacts=artifacts,
            alpha=float(alpha),
            beta_proto=beta_proto,
        )
        rows.append(
            {
                "alpha": float(alpha),
                "auc": float(metrics["auc"]),
                "eer": float(metrics["eer"]),
                "beta_proto": beta_proto,
            }
        )

    return pd.DataFrame(rows)


def save_outputs(
    results_df: pd.DataFrame,
    output_dir: Path,
    best_event_ckpt: Path,
    best_time_ckpt: Path,
    selected_pair_auc: float,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / "alpha_auc_results.csv"
    plot_path = output_dir / "alpha_auc_curve.png"

    results_df.to_csv(csv_path, index=False)

    best_idx = int(results_df["auc"].idxmax())
    best_alpha = float(results_df.loc[best_idx, "alpha"])
    best_auc = float(results_df.loc[best_idx, "auc"])

    plt.figure(figsize=(10, 6), dpi=160)
    plt.plot(results_df["alpha"], results_df["auc"], color="royalblue", linewidth=2.2)
    plt.axvline(best_alpha, color="black", linestyle="--", linewidth=1.8)
    plt.scatter([best_alpha], [best_auc], color="red", s=55, zorder=5)
    plt.text(
        max(results_df["alpha"].min() + 0.02, best_alpha - 0.38),
        best_auc + 0.00025,
        f"Best Alpha = {best_alpha:.2f}, Max AUC = {best_auc:.4f}",
        fontsize=10,
    )
    plt.xlabel("Value of Alpha")
    plt.ylabel("AUC")
    plt.title("Alpha Sweep on MP5 Sequence-Level AUC")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(plot_path)
    plt.close()

    summary_path = output_dir / "alpha_auc_summary.txt"
    summary_path.write_text(
        "\n".join(
            [
                f"best_alpha={best_alpha:.4f}",
                f"best_auc={best_auc:.6f}",
                f"best_eer={float(results_df.loc[best_idx, 'eer']):.6f}",
                f"beta_proto={float(results_df.loc[best_idx, 'beta_proto']):.4f}",
                f"event_ckpt={best_event_ckpt}",
                f"time_ckpt={best_time_ckpt}",
                f"selected_pair_auc={selected_pair_auc:.6f}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    print(f"Saved CSV: {csv_path}")
    print(f"Saved plot: {plot_path}")
    print(f"Saved summary: {summary_path}")
    print(f"Best alpha: {best_alpha:.2f}")
    print(f"Best sequence AUC: {best_auc:.6f}")
    print(f"Selected event checkpoint: {best_event_ckpt}")
    print(f"Selected time checkpoint: {best_time_ckpt}")


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    data = split_processed_data(cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    event_ckpt, time_ckpt, pair_auc = resolve_checkpoint_paths(args, cfg, data, device)
    artifacts = compute_cached_sequence_artifacts(
        cfg=cfg,
        data=data,
        device=device,
        event_ckpt_path=event_ckpt,
        time_ckpt_path=time_ckpt,
    )
    results_df = build_results(args, cfg, artifacts)

    output_dir = Path(cfg["project"]["output_dir"]) / "paper_style_sweeps"
    save_outputs(results_df, output_dir, event_ckpt, time_ckpt, pair_auc)


if __name__ == "__main__":
    main()
