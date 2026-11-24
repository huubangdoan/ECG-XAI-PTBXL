import os
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from typing import Optional, Tuple

class PTBXLDataset(Dataset):
    """
    PyTorch Dataset for PTB-XL 12-lead ECG signals.
    Input tensor shape: (12 leads, 1000 time steps)
    Label tensor shape: (5 superclasses: NORM, MI, STTC, CD, HYP)
    """
    def __init__(self, ecg_path: str, labels_path: str, ids_path: Optional[str] = None):
        self.ecgs = np.load(ecg_path, mmap_mode="r")
        self.labels = np.load(labels_path)
        self.ids = np.load(ids_path) if ids_path and os.path.exists(ids_path) else None

        assert len(self.ecgs) == len(self.labels), "ECG and Label count mismatch"

    def __len__(self) -> int:
        return len(self.ecgs)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        # Return ECG as float32 tensor (12, 1000) and Label as float32 tensor (5,)
        x = torch.from_numpy(np.array(self.ecgs[idx], dtype=np.float32))
        y = torch.from_numpy(np.array(self.labels[idx], dtype=np.float32))
        return x, y

def get_dataloaders(
    processed_dir: str = "data/processed",
    batch_size: int = 64,
    num_workers: int = 0
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Factory helper to obtain train, val, and test DataLoaders."""
    train_ds = PTBXLDataset(
        ecg_path=os.path.join(processed_dir, "train_ecg.npy"),
        labels_path=os.path.join(processed_dir, "train_labels.npy"),
        ids_path=os.path.join(processed_dir, "train_ecg_ids.npy")
    )
    val_ds = PTBXLDataset(
        ecg_path=os.path.join(processed_dir, "val_ecg.npy"),
        labels_path=os.path.join(processed_dir, "val_labels.npy"),
        ids_path=os.path.join(processed_dir, "val_ecg_ids.npy")
    )
    test_ds = PTBXLDataset(
        ecg_path=os.path.join(processed_dir, "test_ecg.npy"),
        labels_path=os.path.join(processed_dir, "test_labels.npy"),
        ids_path=os.path.join(processed_dir, "test_ecg_ids.npy")
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    return train_loader, val_loader, test_loader
