

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.preprocessing import StandardScaler


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("preprocess")






def _build_event_index(split_email: bool) -> tuple[list[str], dict[str, int], int]:

    if split_email:
        types = [
            "Logon", "Logoff",
            "EmailSend", "EmailReceive",
            "HTTP", "File",
            "DeviceConnect", "DeviceDisconnect",
        ]
    else:
        types = [
            "Logon", "Logoff",
            "Email",
            "HTTP", "File",
            "DeviceConnect", "DeviceDisconnect",
        ]
    index = {e: i for i, e in enumerate(types)}
    return types, index, len(types)



N_TIME_FEATS = 3






def _parse_dates(df: pd.DataFrame, col: str = "date") -> pd.DataFrame:
    raw = df[col].copy()
    parsed = pd.to_datetime(raw, format="%m/%d/%Y %H:%M:%S", errors="coerce")
    nat_mask = parsed.isna()
    if nat_mask.any():
        parsed[nat_mask] = pd.to_datetime(raw[nat_mask], errors="coerce")
    df[col] = parsed
    return df


def load_logon(raw_dir: Path) -> pd.DataFrame:
    df = pd.read_csv(raw_dir / "logon.csv", dtype=str)
    df = _parse_dates(df)
    df = df[df["activity"].isin(["Logon", "Logoff"])].copy()
    df = df.dropna(subset=["date", "user", "activity"])
    df = df.sort_values(["user", "date"]).reset_index(drop=True)
    return df[["user", "date", "pc", "activity"]]


def load_email(raw_dir: Path, split_email: bool = False) -> pd.DataFrame:
    if split_email:
        usecols = ["date", "user", "from"]
    else:
        usecols = ["date", "user"]
    df = pd.read_csv(raw_dir / "email.csv", dtype=str, usecols=usecols)
    df = _parse_dates(df)
    df = df.dropna(subset=["date", "user"])
    if split_email:
        from_prefix = df["from"].fillna("").str.split("@").str[0].str.lower()
        user_lower  = df["user"].str.lower()
        df["event_type"] = np.where(from_prefix == user_lower, "EmailSend", "EmailReceive")
        df = df.drop(columns=["from"])
    else:
        df["event_type"] = "Email"
    return df[["user", "date", "event_type"]]


def load_http(raw_dir: Path, chunksize: int = 500_000) -> pd.DataFrame:
    chunks: list[pd.DataFrame] = []
    for chunk in pd.read_csv(
        raw_dir / "http.csv",
        dtype=str,
        usecols=["date", "user"],
        chunksize=chunksize,
    ):
        chunk = _parse_dates(chunk)
        chunk = chunk.dropna(subset=["date", "user"])
        chunk["event_type"] = "HTTP"
        chunks.append(chunk[["user", "date", "event_type"]])
    return pd.concat(chunks, ignore_index=True)


def load_file(raw_dir: Path) -> pd.DataFrame:
    df = pd.read_csv(raw_dir / "file.csv", dtype=str, usecols=["date", "user"])
    df = _parse_dates(df)
    df = df.dropna(subset=["date", "user"])
    df["event_type"] = "File"
    return df[["user", "date", "event_type"]]


def load_device(raw_dir: Path) -> pd.DataFrame:
    df = pd.read_csv(raw_dir / "device.csv", dtype=str)
    df = _parse_dates(df)
    df = df.dropna(subset=["date", "user", "activity"])
    df["event_type"] = df["activity"].map(
        {"Connect": "DeviceConnect", "Disconnect": "DeviceDisconnect"}
    )
    df = df.dropna(subset=["event_type"])
    return df[["user", "date", "event_type"]]






def build_sessions(
    logon_df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict]:

    sessions: list[dict] = []
    diagnostics = {
        "n_logon_rows": int((logon_df["activity"] == "Logon").sum()),
        "n_logoff_rows": int((logon_df["activity"] == "Logoff").sum()),
        "n_users": int(logon_df["user"].nunique()),
        "matched_sessions": 0,
        "unmatched_logoffs": 0,
        "open_logons_dropped_end_of_user": 0,
        "repeated_logons_refreshed_open_session": 0,
        "cross_pc_logoff_matches": 0,
        "logoff_closed_most_recent_open_session": 0,
    }
    per_user_stats: list[dict] = []

    for user, grp in logon_df.groupby("user", sort=False):
        grp = grp.sort_values("date").reset_index(drop=True)
        open_sessions: dict[str, dict] = {}
        user_matched = 0
        user_repeated = 0
        user_unmatched_logoffs = 0
        user_dropped_open = 0
        user_cross_pc_matches = 0
        user_recent_close = 0

        for _, row in grp.iterrows():
            pc = "" if pd.isna(row["pc"]) else str(row["pc"])
            if row["activity"] == "Logon":
                if pc in open_sessions:
                    diagnostics["repeated_logons_refreshed_open_session"] += 1
                    user_repeated += 1
                open_sessions[pc] = {
                    "user": user,
                    "pc": pc,
                    "session_start": row["date"],
                }
            elif row["activity"] == "Logoff":
                if pc in open_sessions:
                    pending_session = open_sessions.pop(pc)
                elif open_sessions:
                    latest_pc, pending_session = max(
                        open_sessions.items(),
                        key=lambda item: item[1]["session_start"],
                    )
                    open_sessions.pop(latest_pc)
                    diagnostics["logoff_closed_most_recent_open_session"] += 1
                    user_recent_close += 1
                    if pending_session["pc"] != pc:
                        diagnostics["cross_pc_logoff_matches"] += 1
                        user_cross_pc_matches += 1
                else:
                    diagnostics["unmatched_logoffs"] += 1
                    user_unmatched_logoffs += 1
                    continue

                pending_session["session_end"] = row["date"]
                sessions.append(pending_session)
                diagnostics["matched_sessions"] += 1
                user_matched += 1

        if open_sessions:
            dropped = len(open_sessions)
            diagnostics["open_logons_dropped_end_of_user"] += dropped
            user_dropped_open += dropped

        per_user_stats.append({
            "user": user,
            "matched_sessions": user_matched,
            "repeated_logons_refreshed_open_session": user_repeated,
            "unmatched_logoffs": user_unmatched_logoffs,
            "dropped_open_logons": user_dropped_open,
            "cross_pc_matches": user_cross_pc_matches,
            "logoff_closed_most_recent_open_session": user_recent_close,
        })

    per_user_df = pd.DataFrame(per_user_stats)
    diagnostics["avg_matched_sessions_per_user"] = float(per_user_df["matched_sessions"].mean())
    diagnostics["median_matched_sessions_per_user"] = float(per_user_df["matched_sessions"].median())
    diagnostics["max_matched_sessions_per_user"] = int(per_user_df["matched_sessions"].max())
    diagnostics["min_matched_sessions_per_user"] = int(per_user_df["matched_sessions"].min())
    diagnostics["users_with_repeated_logons_refreshed_open_session"] = int((per_user_df["repeated_logons_refreshed_open_session"] > 0).sum())
    diagnostics["users_with_unmatched_logoffs"] = int((per_user_df["unmatched_logoffs"] > 0).sum())
    diagnostics["users_with_dropped_open_logons"] = int((per_user_df["dropped_open_logons"] > 0).sum())
    diagnostics["users_with_logoff_closed_most_recent_open_session"] = int((per_user_df["logoff_closed_most_recent_open_session"] > 0).sum())

    top_users = per_user_df.sort_values("matched_sessions", ascending=False).head(10)
    diagnostics["top_10_users_by_sessions"] = [
        {
            "user": str(row["user"]),
            "matched_sessions": int(row["matched_sessions"]),
            "repeated_logons_refreshed_open_session": int(row["repeated_logons_refreshed_open_session"]),
            "unmatched_logoffs": int(row["unmatched_logoffs"]),
            "dropped_open_logons": int(row["dropped_open_logons"]),
            "logoff_closed_most_recent_open_session": int(row["logoff_closed_most_recent_open_session"]),
        }
        for _, row in top_users.iterrows()
    ]

    return pd.DataFrame(sessions), diagnostics






def extract_features(
    sessions: pd.DataFrame,
    activity_df: pd.DataFrame,
    event_index: dict[str, int],
    n_events: int,
) -> tuple[np.ndarray, np.ndarray]:

    S = len(sessions)
    event_feats = np.zeros((S, n_events),     dtype=np.float32)
    time_feats  = np.zeros((S, N_TIME_FEATS), dtype=np.float32)

    activity_by_user: dict[str, pd.DataFrame] = {
        u: g.sort_values("date")
        for u, g in activity_df.groupby("user", sort=False)
    }

    for idx, sess in enumerate(sessions.itertuples()):
        t0: pd.Timestamp = sess.session_start
        t1: pd.Timestamp = sess.session_end
        dur_min = (t1 - t0).total_seconds() / 60.0


        time_feats[idx, 0] = float(t0.hour * 60 + t0.minute)
        time_feats[idx, 1] = float(t1.hour * 60 + t1.minute)
        time_feats[idx, 2] = float(dur_min)


        event_feats[idx, event_index["Logon"]]  = 1.0
        event_feats[idx, event_index["Logoff"]] = 1.0


        user_acts = activity_by_user.get(sess.user)
        if user_acts is not None:
            mask = (user_acts["date"] >= t0) & (user_acts["date"] <= t1)
            for etype, cnt in (
                user_acts.loc[mask, "event_type"].value_counts().items()
            ):
                if etype in event_index:
                    event_feats[idx, event_index[etype]] += float(cnt)

    return event_feats, time_feats






def load_threat_users(answers_path: Path, dataset_id: str = "4.2") -> set[str]:

    if not answers_path.exists():
        log.warning(
            "Answers file not found at %s. No users labelled as threats.",
            answers_path,
        )
        return set()
    df = pd.read_csv(answers_path, dtype=str)
    df.columns = [c.strip().lower() for c in df.columns]
    if "dataset" not in df.columns or "user" not in df.columns:
        log.error("Expected 'dataset' and 'user' columns in %s.", answers_path)
        return set()
    r4_mask = df["dataset"].str.strip() == dataset_id
    threat_users = set(df.loc[r4_mask, "user"].dropna().str.strip().unique())
    log.info(
        "Loaded %d threat users for dataset=%s from %s",
        len(threat_users), dataset_id, answers_path,
    )
    return threat_users






def run_preprocessing(cfg: dict) -> None:

    raw_dir       = Path(cfg["paths"]["raw_data"])
    answers_path  = Path(cfg["paths"]["answers_csv"])
    processed_dir = Path(cfg["paths"]["processed_dir"])
    split_email   = bool(cfg["data"].get("split_email", False))
    seed          = int(cfg["project"]["seed"])
    processed_dir.mkdir(parents=True, exist_ok=True)

    EVENT_TYPES, EVENT_INDEX, N_EVENTS = _build_event_index(split_email)
    log.info(
        "Event coding: split_email=%s → %d types: %s",
        split_email, N_EVENTS, EVENT_TYPES,
    )
    log.info(
        "Time features: %d (login_hour, logout_hour, session_duration_minutes)",
        N_TIME_FEATS,
    )




    log.info("Loading CSVs from %s", raw_dir)
    logon_df  = load_logon(raw_dir)
    email_df  = load_email(raw_dir, split_email=split_email)
    http_df   = load_http(raw_dir)
    file_df   = load_file(raw_dir)
    device_df = load_device(raw_dir)
    activity_df = pd.concat(
        [email_df, http_df, file_df, device_df], ignore_index=True
    )




    log.info("Building sessions ...")
    sessions_df, session_diagnostics = build_sessions(logon_df)
    total_sessions = len(sessions_df)
    total_users    = sessions_df["user"].nunique()
    log.info(
        "Total sessions: %d  |  Total users: %d  |  Avg sessions/user: %.1f",
        total_sessions, total_users, total_sessions / max(total_users, 1),
    )
    log.info(
        "Session diagnostics | matched=%d | unmatched_logoffs=%d | repeated_logons_refreshed=%d | open_logons_dropped=%d | cross_pc_matches=%d | recent_open_closed=%d",
        session_diagnostics["matched_sessions"],
        session_diagnostics["unmatched_logoffs"],
        session_diagnostics["repeated_logons_refreshed_open_session"],
        session_diagnostics["open_logons_dropped_end_of_user"],
        session_diagnostics["cross_pc_logoff_matches"],
        session_diagnostics["logoff_closed_most_recent_open_session"],
    )




    threat_users = load_threat_users(answers_path)




    all_users_sorted = sorted(sessions_df["user"].unique())
    user_sessions: dict[str, pd.DataFrame] = {}
    for user in all_users_sorted:
        grp = sessions_df[sessions_df["user"] == user].copy()
        grp = grp.sort_values("session_start").reset_index(drop=True)
        user_sessions[user] = grp

    qualified_users = list(user_sessions.keys())
    n_qualified     = len(qualified_users)
    log.info("Users with at least one session (all included): %d", n_qualified)





    log.info("Extracting features per session ...")
    all_sessions_flat = pd.concat(
        [user_sessions[u] for u in qualified_users], ignore_index=True
    )

    event_feats_flat, time_feats_flat = extract_features(
        all_sessions_flat, activity_df, EVENT_INDEX, N_EVENTS
    )







    user_flat_start: dict[str, int] = {}
    cursor = 0
    for u in qualified_users:
        user_flat_start[u] = cursor
        cursor += len(user_sessions[u])






    normal_users            = [u for u in qualified_users if u not in threat_users]
    threat_users_qualified  = [u for u in qualified_users if u in threat_users]

    log.info(
        "Qualified users — normal: %d  |  threat: %d",
        len(normal_users), len(threat_users_qualified),
    )


    train_session_mask = np.zeros(len(all_sessions_flat), dtype=bool)


    num_train_sessions_normal = 0
    num_eval_sessions_normal = 0
    num_threat_sessions_discarded = 0
    num_eval_sessions_threat = 0


    for user in normal_users:
        user_sess_df = user_sessions[user]
        n_sess = len(user_sess_df)
        split_idx = n_sess // 2

        user_start = user_flat_start[user]

        for i in range(split_idx):
            train_session_mask[user_start + i] = True

        num_train_sessions_normal += split_idx
        num_eval_sessions_normal += (n_sess - split_idx)


    threat_users_eval = []
    for user in threat_users_qualified:
        user_sess_df = user_sessions[user]
        n_sess = len(user_sess_df)
        split_idx = n_sess // 2

        num_threat_sessions_discarded += split_idx
        remaining = n_sess - split_idx
        if remaining > 0:
            num_eval_sessions_threat += remaining
            threat_users_eval.append(user)


    train_users = normal_users
    n_threat_qualified = len(threat_users_qualified)

    train_user_set = set(train_users)

    log.info(
        "📊 TEMPORAL SESSION-LEVEL SPLIT (Paper Protocol - 50/50 per user):",
    )
    log.info(
        "  Normal users: %d users → %d first-half sessions (TRAIN) | %d last-half sessions (EVAL)",
        len(normal_users), num_train_sessions_normal, num_eval_sessions_normal,
    )
    log.info(
        "  Threat users: %d qualified users → %d first-half sessions (DISCARDED) | %d last-half sessions (EVAL, %d users)",
        n_threat_qualified, num_threat_sessions_discarded, num_eval_sessions_threat, len(threat_users_eval),
    )
    log.info(
        "  → Total training sessions: %d", int(train_session_mask.sum()),
    )





    train_flat_mask = train_session_mask
    n_train_sessions = int(train_flat_mask.sum())
    log.info(
        "Fitting StandardScaler on %d normal training-user sessions.",
        n_train_sessions,
    )

    scaler_time = StandardScaler()
    scaler_time.fit(time_feats_flat[train_flat_mask])
    time_feats_norm = scaler_time.transform(time_feats_flat).astype(np.float32)

    scaler_event = StandardScaler()
    scaler_event.fit(event_feats_flat[train_flat_mask])
    event_feats_norm = scaler_event.transform(event_feats_flat).astype(np.float32)










    session_specs: list[tuple[int, str, int, str]] = []


    for user in normal_users:
        n_sess = len(user_sessions[user])
        split_idx = n_sess // 2
        user_start = user_flat_start[user]


        for i in range(0, split_idx):
            flat_idx = user_start + i
            session_specs.append((flat_idx, user, 0, "train"))


        for i in range(split_idx, n_sess):
            flat_idx = user_start + i
            session_specs.append((flat_idx, user, 0, "eval"))


    for user in threat_users_eval:
        n_sess = len(user_sessions[user])
        split_idx = n_sess // 2
        user_start = user_flat_start[user]


        for i in range(split_idx, n_sess):
            flat_idx = user_start + i
            session_specs.append((flat_idx, user, 1, "eval"))

    N_sessions = len(session_specs)
    log.info("Total sessions (after temporal split): %d", N_sessions)




    X_event_out  = np.zeros((N_sessions, N_EVENTS),     dtype=np.float32)
    X_time_out   = np.zeros((N_sessions, N_TIME_FEATS), dtype=np.float32)
    labels_out   = np.zeros(N_sessions,                 dtype=np.int64)
    user_ids_out = np.empty(N_sessions,                 dtype=object)
    split_out    = np.empty(N_sessions,                 dtype=object)

    for i, (flat_idx, user, label, split) in enumerate(session_specs):
        X_event_out[i]  = event_feats_norm[flat_idx]
        X_time_out[i]   = time_feats_norm[flat_idx]
        labels_out[i]   = label
        user_ids_out[i] = user
        split_out[i]    = split




    train_mask = split_out == "train"
    eval_mask  = split_out == "eval"

    log.info("=" * 60)
    log.info("DATASET STATISTICS (session-level)")
    log.info("=" * 60)
    log.info("  total_sessions           : %d", N_sessions)
    log.info("  event_feature_dim (E)    : %d", N_EVENTS)
    log.info("  time_feature_dim         : %d", N_TIME_FEATS)
    log.info("  train sessions (normal)  : %d", int(train_mask.sum()))
    log.info("  eval  sessions (total)   : %d", int(eval_mask.sum()))
    log.info(
        "    └─ eval normal           : %d",
        int((labels_out[eval_mask] == 0).sum()),
    )
    log.info(
        "    └─ eval threat           : %d",
        int((labels_out[eval_mask] == 1).sum()),
    )
    log.info("  unique train users       : %d", len(set(user_ids_out[train_mask])))
    log.info("  unique eval users        : %d", len(set(user_ids_out[eval_mask])))
    log.info("=" * 60)




    np.save(processed_dir / "X_event.npy",  X_event_out)
    np.save(processed_dir / "X_time.npy",   X_time_out)
    np.save(processed_dir / "labels.npy",   labels_out)
    np.save(processed_dir / "user_ids.npy", user_ids_out)
    np.save(processed_dir / "split.npy",    split_out)
    np.save(processed_dir / "n_events.npy", np.array(N_EVENTS, dtype=np.int64))
    with open(processed_dir / "session_diagnostics.json", "w") as f:
        json.dump(session_diagnostics, f, indent=2)

    log.info("Saved 6 output arrays + diagnostics to %s", processed_dir)
    log.info("  X_event.npy   shape: %s  dtype: %s", X_event_out.shape,  X_event_out.dtype)
    log.info("  X_time.npy    shape: %s  dtype: %s", X_time_out.shape,   X_time_out.dtype)
    log.info("  labels.npy    shape: %s  dtype: %s", labels_out.shape,   labels_out.dtype)
    log.info("  user_ids.npy  shape: %s  dtype: %s", user_ids_out.shape, user_ids_out.dtype)
    log.info("  split.npy     shape: %s  dtype: %s", split_out.shape,    split_out.dtype)
    log.info("  n_events.npy  scalar: %d", N_EVENTS)
    log.info("  session_diagnostics.json written")






if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CERT r4.2 preprocessing — MP2")
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()
    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)
    run_preprocessing(cfg)
