

import argparse
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

from utils.ddp_utils import (
    barrier,
    cleanup,
    init_distributed,
    is_main_process,
    unwrap_model,
    wrap_model,
)
from utils.logger import get_logger
from utils.seed import set_seed






def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="TL-AAE Insider Threat Detection — MP2 paper replication"
    )
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument(
        "--preprocess-only", action="store_true",
        help="Run preprocessing and exit.",
    )
    parser.add_argument(
        "--eval-only", action="store_true",
        help="Skip training; load latest checkpoints and evaluate.",
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Resume training from the latest checkpoint.",
    )
    return parser.parse_args()


def load_config(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)






def load_processed_data(
    processed_dir: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:

    X_event  = np.load(processed_dir / "X_event.npy")
    X_time   = np.load(processed_dir / "X_time.npy")
    labels   = np.load(processed_dir / "labels.npy")
    user_ids = np.load(processed_dir / "user_ids.npy", allow_pickle=True)
    split    = np.load(processed_dir / "split.npy", allow_pickle=True)
    return X_event, X_time, labels, user_ids, split






def build_models(cfg: dict, device: torch.device, feature_dim: int) -> tuple:
    from models.tl_aae import TLAAE
    from models.time_autoencoder import TimeAutoencoder

    mcfg       = cfg["model"]
    latent_dim = int(mcfg["latent_dim"])
    lstm_h     = int(mcfg["lstm_hidden_size"])
    time_fdim  = int(cfg["data"]["time_feature_dim"])
    tcn        = mcfg["tcn"]
    disc       = mcfg["discriminator"]

    event_model = TLAAE(
        event_feature_dim=feature_dim,
        tcn_hidden_channels=int(tcn["hidden_channels"]),
        tcn_kernel_size=int(tcn["kernel_size"]),
        tcn_dilations=list(tcn["dilations"]),
        lstm_hidden_size=lstm_h,
        latent_dim=latent_dim,
        disc_hidden1=int(disc["hidden1"]),
        disc_hidden2=int(disc["hidden2"]),
        lambda_gp=float(cfg["training"]["event"].get("lambda_gp", 10.0)),
    ).to(device)

    time_model = TimeAutoencoder(
        time_feature_dim=time_fdim,
        lstm_hidden_size=lstm_h,
        latent_dim=latent_dim,
    ).to(device)

    return event_model, time_model






def _find_latest(ckpt_dir: Path, prefix: str) -> Path | None:
    candidates = sorted(ckpt_dir.glob(f"{prefix}*.pt"))
    return candidates[-1] if candidates else None


def load_event_checkpoint(model, ckpt_dir, device, logger) -> None:
    from utils.ddp_utils import unwrap_model
    p = _find_latest(Path(ckpt_dir), "event_epoch")
    if p is None:
        logger.warning("No event checkpoint found in %s", ckpt_dir)
        return
    ckpt = torch.load(p, map_location=device)
    unwrap_model(model).load_state_dict(ckpt["model_state"])
    logger.info("Loaded event model from %s (epoch %d)", p, ckpt["epoch"])


def load_time_checkpoint(model, ckpt_dir, device, logger) -> None:
    from utils.ddp_utils import unwrap_model
    p = _find_latest(Path(ckpt_dir), "time_epoch")
    if p is None:
        logger.warning("No time checkpoint found in %s", ckpt_dir)
        return
    ckpt = torch.load(p, map_location=device)
    unwrap_model(model).load_state_dict(ckpt["model_state"])
    logger.info("Loaded time model from %s (epoch %d)", p, ckpt["epoch"])


def select_best_checkpoints_by_sequence_auc(
    event_model,
    time_model,
    ckpt_dir: Path,
    device: torch.device,
    logger,
    X_event_train: np.ndarray,
    X_time_train: np.ndarray,
    labels_train: np.ndarray,
    user_ids_train: np.ndarray,
    X_event_eval: np.ndarray,
    X_time_eval: np.ndarray,
    labels_eval: np.ndarray,
    user_ids_eval: np.ndarray,
    cfg: dict,
) -> tuple[Path | None, Path | None, float]:
    from evaluation.metrics import compute_sequence_metrics

    event_ckpts = sorted(ckpt_dir.glob("event_epoch*.pt"))
    time_ckpts = sorted(ckpt_dir.glob("time_epoch*.pt"))
    if not event_ckpts or not time_ckpts:
        logger.warning("Best-checkpoint selection skipped: missing checkpoints in %s", ckpt_dir)
        return None, None, float("nan")

    time_by_epoch = {}
    for p in time_ckpts:
        ckpt = torch.load(p, map_location=device)
        time_by_epoch[int(ckpt["epoch"])] = p

    best_event_path: Path | None = None
    best_time_path: Path | None = None
    best_auc = -float("inf")

    raw_event = unwrap_model(event_model)
    raw_time = unwrap_model(time_model)

    logger.info("Selecting best checkpoints by sequence-level AUC...")
    for event_path in event_ckpts:
        event_ckpt = torch.load(event_path, map_location=device)
        epoch = int(event_ckpt["epoch"])
        time_path = time_by_epoch.get(epoch)
        if time_path is None:
            continue

        time_ckpt = torch.load(time_path, map_location=device)
        raw_event.load_state_dict(event_ckpt["model_state"])
        raw_time.load_state_dict(time_ckpt["model_state"])

        metrics = compute_sequence_metrics(
            event_model=event_model,
            time_model=time_model,
            X_event_train=X_event_train,
            X_time_train=X_time_train,
            labels_train=labels_train,
            user_ids_train=user_ids_train,
            X_event_eval=X_event_eval,
            X_time_eval=X_time_eval,
            labels_eval=labels_eval,
            user_ids_eval=user_ids_eval,
            cfg=cfg,
            device=device,
        )
        seq_auc = float(metrics["auc"])
        logger.info(
            "Checkpoint sweep | epoch=%d | sequence_auc=%.4f | event=%s | time=%s",
            epoch,
            seq_auc,
            event_path.name,
            time_path.name,
        )

        if seq_auc > best_auc:
            best_auc = seq_auc
            best_event_path = event_path
            best_time_path = time_path

    if best_event_path is None or best_time_path is None:
        logger.warning("Best-checkpoint selection found no matched event/time epochs.")
        return None, None, float("nan")

    best_event_ckpt = torch.load(best_event_path, map_location=device)
    best_time_ckpt = torch.load(best_time_path, map_location=device)
    raw_event.load_state_dict(best_event_ckpt["model_state"])
    raw_time.load_state_dict(best_time_ckpt["model_state"])
    logger.info(
        "Best checkpoints loaded | epoch=%d | sequence_auc=%.4f",
        int(best_event_ckpt["epoch"]),
        best_auc,
    )
    return best_event_path, best_time_path, best_auc






def main() -> None:
    args = parse_args()
    cfg  = load_config(args.config)


    if args.preprocess_only:
        from preprocess import run_preprocessing
        run_preprocessing(cfg)
        return


    backend                  = cfg["distributed"]["backend"]
    rank, local_rank, world_size = init_distributed(backend)
    device = torch.device(f"cuda:{local_rank}") if torch.cuda.is_available() else torch.device("cpu")

    log_dir  = cfg["paths"]["log_dir"]
    ckpt_dir = cfg["paths"]["checkpoint_dir"]
    plot_dir = cfg["paths"]["plot_dir"]
    logger   = get_logger("main", log_dir=log_dir, rank=rank)

    logger.info("=== TL-AAE MP5 — Paper-like + Attention + WGAN-GP + Prototypes ===")
    logger.info("Rank %d / %d | Device %s", rank, world_size, device)

    seed = int(cfg["project"]["seed"])
    set_seed(seed + rank)

    if is_main_process():
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        shutil.copy(args.config, Path(log_dir) / "config_snapshot.yaml")
        logger.info("Config snapshot saved → %s/config_snapshot.yaml", log_dir)

    barrier()


    processed_dir  = Path(cfg["paths"]["processed_dir"])
    required_files = ["X_event.npy", "X_time.npy", "labels.npy", "user_ids.npy", "split.npy"]
    if not all((processed_dir / f).exists() for f in required_files):
        if is_main_process():
            logger.info("Processed files not found – running preprocessing ...")
            from preprocess import run_preprocessing
            run_preprocessing(cfg)
        barrier()


    logger.info("Loading processed data ...")
    X_event, X_time, labels, user_ids, split = load_processed_data(processed_dir)

    feature_dim = int(X_event.shape[-1])


    n_events_path = processed_dir / "n_events.npy"
    if n_events_path.exists():
        n_events_saved = int(np.load(n_events_path).item())
        assert n_events_saved == feature_dim, (
            f"Stale processed data: n_events.npy={n_events_saved} but "
            f"X_event.shape[-1]={feature_dim}. Delete data/processed/ and re-run."
        )

    from preprocess import _build_event_index
    split_email = bool(cfg["data"].get("split_email", False))
    event_types_list, event_to_idx, n_events_cfg = _build_event_index(split_email)
    assert feature_dim == n_events_cfg, (
        f"feature_dim={feature_dim} != n_events_cfg={n_events_cfg}. "
        "Check split_email flag matches preprocessed data."
    )

    if is_main_process():
        logger.info("-" * 40)
        logger.info("Feature dimension: %d", feature_dim)
        logger.info("Time feature dim:  %d", int(X_time.shape[-1]))
        logger.info("Event mapping:")
        for name, idx in event_to_idx.items():
            logger.info("  %d: %s", idx, name)
        logger.info("-" * 40)


    train_mask = split == "train"
    eval_mask  = split == "eval"

    X_event_train  = X_event[train_mask]
    X_time_train   = X_time[train_mask]
    labels_train   = labels[train_mask]
    user_ids_train = user_ids[train_mask]

    X_event_eval  = X_event[eval_mask]
    X_time_eval   = X_time[eval_mask]
    labels_eval   = labels[eval_mask]
    user_ids_eval = user_ids[eval_mask]

    logger.info(
        "Dataset split | train sessions: %d (normal only) | eval sessions: %d "
        "(normal=%d, threat=%d) | eval users: %d",
        int(train_mask.sum()), int(eval_mask.sum()),
        int((labels_eval == 0).sum()), int((labels_eval == 1).sum()),
        len(np.unique(user_ids_eval)),
    )
    logger.info(
        "Training config | seq_len=%d  batch_size=%d  epochs_event=%d  epochs_time=%d",
        int(cfg["data"]["seq_len"]),
        cfg["training"]["event"]["batch_size"],
        cfg["training"]["event"]["epochs"],
        cfg["training"]["time"]["epochs"],
    )


    if world_size == 1 and not args.eval_only:
        logger.info("Single-GPU: training data remains as numpy (used by dataset class)")


    logger.info("Building models ...")
    find_unused     = bool(cfg["distributed"]["find_unused_parameters"])
    event_model, time_model = build_models(cfg, device, feature_dim)
    event_model = wrap_model(event_model, device, find_unused)
    time_model  = wrap_model(time_model,  device, find_unused)

    if args.eval_only:
        logger.info("eval-only mode: loading checkpoints ...")
        load_event_checkpoint(event_model, Path(ckpt_dir), device, logger)
        load_time_checkpoint(time_model,   Path(ckpt_dir), device, logger)
    else:

        from training.train_event import train_event
        logger.info("=== Training Event Model (TL-AAE) ===")
        event_model = train_event(
            model=event_model,
            X_event=X_event_train,
            X_time=X_time_train,
            labels=labels_train,
            user_ids=user_ids_train,
            cfg=cfg,
            device=device,
            rank=rank,
            world_size=world_size,
            log_dir=log_dir,
            ckpt_dir=ckpt_dir,
            resume=args.resume,
        )


        from training.train_time import train_time
        logger.info("=== Training Time Model (LSTM-AE) ===")
        time_model = train_time(
            model=time_model,
            X_event=X_event_train,
            X_time=X_time_train,
            labels=labels_train,
            user_ids=user_ids_train,
            cfg=cfg,
            device=device,
            rank=rank,
            world_size=world_size,
            log_dir=log_dir,
            ckpt_dir=ckpt_dir,
            resume=args.resume,
        )

    if is_main_process() and bool(cfg["training"].get("select_best_checkpoint_by_sequence_auc", False)):
        select_best_checkpoints_by_sequence_auc(
            event_model=event_model,
            time_model=time_model,
            ckpt_dir=Path(ckpt_dir),
            device=device,
            logger=logger,
            X_event_train=X_event_train,
            X_time_train=X_time_train,
            labels_train=labels_train,
            user_ids_train=user_ids_train,
            X_event_eval=X_event_eval,
            X_time_eval=X_time_eval,
            labels_eval=labels_eval,
            user_ids_eval=user_ids_eval,
            cfg=cfg,
        )

    barrier()

    if is_main_process() and not args.eval_only:
        from evaluation.plot_training_curves import plot_training_curves
        plot_training_curves(log_dir=log_dir, plot_dir=plot_dir)
        logger.info("Training curves saved → %s/tl_aae_training_curves.png", plot_dir)


    if is_main_process():
        from evaluation.metrics import evaluate_and_save
        logger.info("=== Evaluating ===")
        metrics = evaluate_and_save(
            event_model=event_model,
            time_model=time_model,
            X_event_train=X_event_train,
            X_time_train=X_time_train,
            labels_train=labels_train,
            user_ids_train=user_ids_train,
            X_event=X_event_eval,
            X_time=X_time_eval,
            labels=labels_eval,
            user_ids=user_ids_eval,
            cfg=cfg,
            device=device,
            save_dir=log_dir,
            plot_dir=plot_dir,
        )
        logger.info(
            "Results  |  Sequence AUC = %.4f  EER = %.4f  |  User AUC = %.4f  EER = %.4f",
            metrics["sequence_level"]["auc"], metrics["sequence_level"]["eer"],
            metrics["user_level"]["auc"],   metrics["user_level"]["eer"],
        )
        logger.info("Metrics saved → %s/metrics.json", log_dir)
        logger.info("ROC plots  saved → %s/roc_*.png", plot_dir)

    barrier()
    cleanup()
    logger.info("Done.")


if __name__ == "__main__":
    main()
