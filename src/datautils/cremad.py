import os

import cv2
import librosa
import soundfile as sf
import torch
from PIL import Image
from torch.utils.data import Dataset

from .transforms import SAMPLE_RATE, extract_mel, video_transform

NUM_FRAMES = 8
TARGET_FPS = 25

CREMAD_EMOTIONS = ("ANG", "DIS", "FEA", "HAP", "NEU", "SAD")
CREMAD_CLASS_NAMES = ("Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad")
EMOTION_TO_LABEL = {emo: idx for idx, emo in enumerate(CREMAD_EMOTIONS)}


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


class CREMADDataset(Dataset):
    """CREMA-D audio-visual emotion dataset using paired VideoFlash and AudioWAV assets."""

    class_names = CREMAD_CLASS_NAMES

    def __init__(self, root: str):
        self.root = root
        video_dir = os.path.join(root, "VideoFlash")
        audio_dir = os.path.join(root, "AudioWAV")
        if not os.path.isdir(video_dir):
            raise FileNotFoundError(f"Missing CREMA-D VideoFlash directory: {video_dir}")
        if not os.path.isdir(audio_dir):
            raise FileNotFoundError(f"Missing CREMA-D AudioWAV directory: {audio_dir}")

        samples = []
        for name in sorted(os.listdir(video_dir)):
            if not name.endswith(".flv"):
                continue
            stem = os.path.splitext(name)[0]
            parts = stem.split("_")
            if len(parts) < 3 or parts[2] not in EMOTION_TO_LABEL:
                continue
            audio_name = f"{stem}.wav"
            audio_path = os.path.join(audio_dir, audio_name)
            if not os.path.exists(audio_path):
                continue
            samples.append((os.path.join("VideoFlash", name), os.path.join("AudioWAV", audio_name), EMOTION_TO_LABEL[parts[2]]))
        if not samples:
            raise ValueError(f"No paired CREMA-D video/audio samples found under {root}")
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        video_rel, audio_rel, label = self.samples[idx]
        video_path = os.path.join(self.root, video_rel)
        audio_path = os.path.join(self.root, audio_rel)

        cap = cv2.VideoCapture(video_path)
        frames = _sample_frames_at_fps(cap, NUM_FRAMES, TARGET_FPS)
        cap.release()

        try:
            waveform, sr = sf.read(audio_path)
            if waveform.ndim > 1:
                waveform = waveform.mean(axis=1)
            if sr != SAMPLE_RATE:
                waveform = librosa.resample(waveform, orig_sr=sr, target_sr=SAMPLE_RATE)
            waveform = torch.from_numpy(waveform).float().unsqueeze(0)
        except Exception:
            waveform = torch.zeros(1, SAMPLE_RATE)

        mel = extract_mel(waveform)
        return frames, mel, torch.tensor(label, dtype=torch.long)
