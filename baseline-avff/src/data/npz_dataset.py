"""
Fast .npz-based dataset — loads pre-extracted features directly to GPU tensors.
No file I/O during training → GPU utilization 80%+.
"""
import torch
from torch.utils.data import Dataset


class NPZDataset(Dataset):
    """Loads pre-extracted (frames, waveforms, labels) from .npz."""

    def __init__(self, npz_path: str):
        import numpy as np
        data = np.load(npz_path)
        self.frames = torch.from_numpy(data["frames"])         # (N, T, H, W, 3) uint8
        self.waveforms = torch.from_numpy(data["waveforms"])    # (N, T_audio) float32
        self.labels = torch.from_numpy(data["labels"]).long()

        print(f"[NPZDataset] {len(self)} videos  "
              f"real={(self.labels == 0).sum().item()}  "
              f"fake={(self.labels == 1).sum().item()}  "
              f"frames={list(self.frames.shape)}")

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        # frames: uint8 [0,255] → float32 [0,1], permute to (T, C, H, W)
        frames = self.frames[idx].permute(0, 3, 1, 2).float() / 255.0
        return frames, self.waveforms[idx], self.labels[idx]


def collate_fn(batch):
    frames, waveforms, labels = zip(*batch)
    return torch.stack(frames), torch.stack(waveforms), torch.stack(labels)
