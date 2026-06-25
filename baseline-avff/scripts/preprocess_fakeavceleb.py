"""
Pre-extract FakeAVCeleb features → .npz for GPU-efficient training.

Saves:
  frames:    (N, T, 3, 224, 224) uint8    face crops
  waveforms: (N, T_audio)         float32  raw audio at 16kHz
  labels:    (N,)                 int64    0=real, 1=fake

Usage:
  python -m scripts.preprocess_fakeavceleb --num_videos 5000
"""
import os
import sys
import argparse
from pathlib import Path
import numpy as np
import cv2
import torchaudio
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def extract_face(frame: np.ndarray, face_size: int = 224) -> np.ndarray | None:
    """Detect face and crop to face_size×face_size."""
    cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    faces = cascade.detectMultiScale(gray, 1.1, 5)
    if len(faces) == 0:
        return None
    x, y, w, h = faces[0]
    x, y = max(x, 0), max(y, 0)
    x2, y2 = min(x + w, frame.shape[1]), min(y + h, frame.shape[0])
    face = frame[y:y2, x:x2]
    return cv2.resize(face, (face_size, face_size))


def process_video(video_path: str, num_frames: int = 8,
                  audio_sr: int = 16000, duration: float = 1.6,
                  face_size: int = 224) -> tuple[np.ndarray, np.ndarray]:
    """Extract face frames + audio from one video."""
    # --- Visual ---
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        total_frames = int(duration * 25)
    target_indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)

    frames = []
    frame_idx = 0
    while cap.isOpened() and len(frames) < num_frames:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx in target_indices:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            face = extract_face(frame, face_size)
            if face is not None:
                frames.append(face)
        frame_idx += 1
    cap.release()

    # Pad with zeros if needed
    while len(frames) < num_frames:
        frames.append(np.zeros((face_size, face_size, 3), dtype=np.uint8))
    frames = np.stack(frames, axis=0)  # (T, H, W, 3)

    # --- Audio (torchaudio handles mp4 natively) ---
    try:
        y, sr = torchaudio.load(video_path)
        y = y.mean(dim=0)                                    # stereo → mono
        if sr != audio_sr:
            resampler = torchaudio.transforms.Resample(sr, audio_sr)
            y = resampler(y)
        target_len = int(audio_sr * duration)
        if y.shape[0] < target_len:
            y = torch.nn.functional.pad(y, (0, target_len - y.shape[0]))
        else:
            y = y[:target_len]
        y = y.numpy().astype(np.float32)
    except Exception:
        y = np.zeros(int(audio_sr * duration), dtype=np.float32)

    return frames, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/FakeAVCeleb_v1.2/FakeAVCeleb_v1.2")
    ap.add_argument("--csv", default="data/FakeAVCeleb_v1.2/train.csv")
    ap.add_argument("--output", default="data/fakeavceleb_train.npz")
    ap.add_argument("--num_videos", type=int, default=5000)
    ap.add_argument("--face_size", type=int, default=224)
    ap.add_argument("--num_frames", type=int, default=8)
    ap.add_argument("--duration", type=float, default=1.6)
    ap.add_argument("--audio_sr", type=int, default=16000)
    args = ap.parse_args()

    import pandas as pd
    df = pd.read_csv(args.csv)

    if args.num_videos > 0 and args.num_videos < len(df):
        # Stratified subsample
        real_idx = df[df["label"] == 0].index.tolist()
        fake_idx = df[df["label"] == 1].index.tolist()
        np.random.seed(42)
        n_real = min(len(real_idx), max(50, int(args.num_videos * 0.1)))
        n_fake = args.num_videos - n_real
        selected = (np.random.choice(real_idx, n_real, replace=False).tolist() +
                    np.random.choice(fake_idx, n_fake, replace=False).tolist())
        df = df.iloc[selected]
        print(f"Subsampled {len(df)} videos (real={n_real}, fake={n_fake})")

    all_frames, all_waveforms, all_labels = [], [], []
    audio_len = int(args.audio_sr * args.duration)

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Extracting"):
        video_path = os.path.join(args.root, row["video_path"])
        try:
            frames, waveform = process_video(
                video_path, args.num_frames, args.audio_sr,
                args.duration, args.face_size)
            all_frames.append(frames)
            all_waveforms.append(waveform)
            all_labels.append(row["label"])
        except Exception as e:
            print(f"  skip {row['video_path']}: {e}")
            continue

    # Stack into arrays
    frames_arr = np.stack(all_frames, axis=0)            # (N, T, H, W, 3) uint8
    waveforms_arr = np.stack(all_waveforms, axis=0)       # (N, audio_len) float32
    labels_arr = np.array(all_labels, dtype=np.int64)

    print(f"\nSaving → {args.output}")
    print(f"  frames:    {frames_arr.shape}  {frames_arr.dtype}")
    print(f"  waveforms: {waveforms_arr.shape}  {waveforms_arr.dtype}")
    print(f"  labels:    {labels_arr.shape}  (real={int((labels_arr==0).sum())}, fake={int((labels_arr==1).sum())})")
    print(f"  file size: {frames_arr.nbytes / 1e9 + waveforms_arr.nbytes / 1e9:.1f} GB")

    np.savez_compressed(args.output,
                        frames=frames_arr,
                        waveforms=waveforms_arr,
                        labels=labels_arr)
    print("Done.")


if __name__ == "__main__":
    main()
