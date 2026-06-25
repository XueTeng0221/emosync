import json
import os
import subprocess
import tempfile

import cv2
import soundfile as sf
import torch
from PIL import Image
from torch.utils.data import Dataset

from .transforms import extract_mel, video_transform

NUM_FRAMES = 8
TARGET_FPS = 25


def _sample_frames_at_fps(cap, n, fps):
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or fps
    duration_frames = min(total, int(n / fps * src_fps) + 1)
    indices = torch.linspace(0, max(duration_frames - 1, 0), n).long().tolist()
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            frame = __import__("numpy").zeros((224, 224, 3), dtype=__import__("numpy").uint8)
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(video_transform(Image.fromarray(frame)))
    return torch.stack(frames)


class LAVDFDataset(Dataset):
    """LAV-DF subset video-level binary dataset from metadata.min.json."""

    def __init__(self, root: str, metadata_path: str, split: str = "train"):
        self.root = root
        with open(metadata_path, encoding="utf-8") as f:
            metadata = json.load(f)
        samples = []
        for row in metadata:
            if split and row.get("split") != split:
                continue
            rel_path = row["file"]
            path = os.path.join(root, rel_path)
            if not os.path.exists(path):
                continue
            label = int(row.get("n_fakes", 0) > 0)
            samples.append((rel_path, label))
        if not samples:
            raise ValueError(f"No LAV-DF samples found for split={split!r} in {metadata_path}")
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        rel_path, label = self.samples[idx]
        path = os.path.join(self.root, rel_path)

        cap = cv2.VideoCapture(path)
        frames = _sample_frames_at_fps(cap, NUM_FRAMES, TARGET_FPS)
        cap.release()

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            subprocess.run(
                ["ffmpeg", "-i", path, "-ar", "16000", "-ac", "1", "-y", tmp_path],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
            )
            waveform, _ = sf.read(tmp_path)
            waveform = torch.from_numpy(waveform).float().unsqueeze(0)
        except Exception:
            waveform = torch.zeros(1, 16000)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

        mel = extract_mel(waveform)
        return frames, mel, torch.tensor(label, dtype=torch.long)
