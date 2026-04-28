

from typing import Literal
import numpy as np
import torch
from torch.utils.data import Dataset


class SessionSequenceDataset(Dataset):


    def __init__(
        self,
        X_event: np.ndarray,
        X_time: np.ndarray,
        labels: np.ndarray,
        user_ids: np.ndarray,
        split: np.ndarray,
        split_mode: Literal["train", "eval"],
        seq_len: int,
        stride: int | None = None,
    ):
        super().__init__()

        if stride is None:
            stride = max(1, seq_len // 2)

        self.seq_len = seq_len
        self.stride = stride
        self.split_mode = split_mode


        mask = split == split_mode
        X_event_split = X_event[mask]
        X_time_split = X_time[mask]
        labels_split = labels[mask]
        user_ids_split = user_ids[mask]


        unique_users = []
        seen = set()
        for uid in user_ids_split:
            if uid not in seen:
                unique_users.append(uid)
                seen.add(uid)


        self.sequences = []

        for user in unique_users:
            user_mask = user_ids_split == user
            user_indices = np.where(user_mask)[0]

            if len(user_indices) < seq_len:

                continue

            user_event = X_event_split[user_indices]
            user_time = X_time_split[user_indices]
            user_labels = labels_split[user_indices]


            n_sessions = len(user_indices)
            for start_idx in range(0, n_sessions - seq_len + 1, stride):
                end_idx = start_idx + seq_len

                seq_event = user_event[start_idx:end_idx]
                seq_time = user_time[start_idx:end_idx]
                seq_labels = user_labels[start_idx:end_idx]


                seq_label = int(seq_labels.max())

                self.sequences.append({
                    'event': seq_event,
                    'time': seq_time,
                    'label': seq_label,
                    'user_id': user,
                    'length': seq_len,
                })

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> dict:

        seq = self.sequences[idx]
        return {
            'event': torch.from_numpy(seq['event']).float(),
            'time': torch.from_numpy(seq['time']).float(),
            'label': seq['label'],
            'user_id': seq['user_id'],
            'length': seq['length'],
        }

    def get_statistics(self) -> dict:

        if len(self.sequences) == 0:
            return {
                'n_sequences': 0,
                'n_users': 0,
                'n_normal': 0,
                'n_threat': 0,
                'seq_len': self.seq_len,
                'stride': self.stride,
            }

        unique_users = set(seq['user_id'] for seq in self.sequences)
        labels = np.array([seq['label'] for seq in self.sequences])

        return {
            'n_sequences': len(self.sequences),
            'n_users': len(unique_users),
            'n_normal': int((labels == 0).sum()),
            'n_threat': int((labels == 1).sum()),
            'seq_len': self.seq_len,
            'stride': self.stride,
            'split_mode': self.split_mode,
        }


def collate_fn(batch: list[dict]) -> dict:

    event = torch.stack([item['event'] for item in batch])
    time = torch.stack([item['time'] for item in batch])
    label = torch.tensor([item['label'] for item in batch], dtype=torch.long)
    user_ids = [item['user_id'] for item in batch]
    length = torch.tensor([item['length'] for item in batch], dtype=torch.long)

    return {
        'event': event,
        'time': time,
        'label': label,
        'user_id': user_ids,
        'length': length,
    }
