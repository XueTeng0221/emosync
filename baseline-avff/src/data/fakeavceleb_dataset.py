"""
FakeAVCeleb Dataset + preprocessing for AVFF.

Preprocessing per AVFF Section 3.1:
  - 5 fps visual frames, 16 kHz audio
  - Face alignment → crop 96×96 mouth-centered region
  - Audio → 128-bin log-mel spectrogram
  - Clip duration: 3.2s → 16 frames visual, 768 audio frames
"""
import os
import random
import numpy as np
import torch
from torch.utils.data import Dataset


class FakeAVCelebDataset(Dataset):
    """
    FakeAVCeleb dataset for AVFF Stage 2 training.

    Each item: (frames, waveform, label)
      frames:    (T, 3, 96, 96)  face crops
      waveform:  (audio_len,)     raw audio at 16kHz
      label:     0=real, 1=fake
    """

    def __init__(self, root: str, csv_path: str,
                 clip_duration: float = 3.2,
                 fps: int = 5, audio_sr: int = 16000,
                 face_size: int = 96, mel_bins: int = 128,
                 mode: str = "train"):

        import pandas as pd
        self.root = root
        self.clip_duration = clip_duration
        self.fps = fps
        self.audio_sr = audio_sr
        self.target_visual = int(clip_duration * fps)   # 16
        self.target_audio = int(clip_duration * audio_sr)
        self.face_size = face_size
        self.mel_bins = mel_bins
        self.mode = mode

        # Load CSV
        df = pd.read_csv(csv_path)
        self.paths = df["video_path"].tolist()
        self.labels = df["label"].tolist()

        print(f"[FakeAVCeleb-{mode}] {len(self.paths)} videos")

    def __len__(self):
        return len(self.paths)

    def _load_video_frames(self, video_path: str) -> np.ndarray:
        """
        Extract face-aligned frames from video.
        Returns (T, C, H, W) uint8 or None.
        """
        import cv2
        cap = cv2.VideoCapture(video_path)
        frames = []

        # Video FPS for sampling
        vid_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # Pick self.target_visual frames evenly spaced
        target_indices = np.linspace(
            0, max(total_frames - 1, 0), self.target_visual,
            dtype=int)

        frame_idx = 0
        while cap.isOpened() and len(frames) < self.target_visual:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx in target_indices:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                face = self._crop_face(frame)
                if face is not None:
                    frames.append(face)
            frame_idx += 1
        cap.release()

        # Pad if needed
        while len(frames) < self.target_visual:
            frames.append(np.zeros((self.face_size, self.face_size, 3),
                                   dtype=np.uint8))

        return np.stack(frames, axis=0)  # (T, H, W, C)

    def _crop_face(self, frame: np.ndarray) -> np.ndarray | None:
        """
        Detect face → crop mouth-centered 96×96 region.
        Uses Haar cascade for simplicity (paper uses RetinaFace + FAN).
        """
        import cv2
        cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        faces = cascade.detectMultiScale(gray, 1.1, 5)

        if len(faces) == 0:
            return None

        x, y, w, h = faces[0]
        x, y = max(x, 0), max(y, 0)
        x2, y2 = min(x + w, frame.shape[1]), min(y + h, frame.shape[0])

        # Crop face region and resize
        face = frame[y:y2, x:x2]
        face = cv2.resize(face, (self.face_size, self.face_size))
        return face

    def _load_audio(self, video_path: str) -> np.ndarray:
        """
        Extract audio waveform from video at 16kHz.
        Returns (audio_len,) float32.
        """
        import librosa
        try:
            y, sr = librosa.load(video_path, sr=self.audio_sr, mono=True,
                                 duration=self.clip_duration)
            if len(y) < self.target_audio:
                y = np.pad(y, (0, self.target_audio - len(y)))
            else:
                y = y[:self.target_audio]
            return y.astype(np.float32)
        except Exception:
            return np.zeros(self.target_audio, dtype=np.float32)

    def __getitem__(self, idx):
        path = os.path.join(self.root, self.paths[idx])
        label = self.labels[idx]

        # Load frames + audio
        frames = self._load_video_frames(path)        # (16, 96, 96, 3)
        waveform = self._load_audio(path)             # (51200,)

        # Convert to tensors
        frames = torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 255.0
        waveform = torch.from_numpy(waveform)
        label = torch.tensor(label, dtype=torch.long)

        return frames, waveform, label


def collate_fn(batch):
    frames, waveforms, labels = zip(*batch)
    return (torch.stack(frames), torch.stack(waveforms), torch.stack(labels))
