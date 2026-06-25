import torch
import torchvision.transforms as T
import numpy as np

SAMPLE_RATE = 16000
N_MELS = 80
HOP_LENGTH = 160  # 10ms at 16kHz
N_FFT = 400

video_transform = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

_mel_filters = None


def _hz_to_mel(freq: torch.Tensor) -> torch.Tensor:
    return 2595.0 * torch.log10(1.0 + freq / 700.0)


def _mel_to_hz(mel: torch.Tensor) -> torch.Tensor:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def _build_mel_filters(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    global _mel_filters
    if _mel_filters is not None and _mel_filters.device == device and _mel_filters.dtype == dtype:
        return _mel_filters

    min_mel = _hz_to_mel(torch.tensor(0.0, device=device, dtype=dtype))
    max_mel = _hz_to_mel(torch.tensor(SAMPLE_RATE / 2, device=device, dtype=dtype))
    mels = torch.linspace(min_mel, max_mel, N_MELS + 2, device=device, dtype=dtype)
    hz = _mel_to_hz(mels)
    fft_freqs = torch.linspace(0, SAMPLE_RATE / 2, N_FFT // 2 + 1, device=device, dtype=dtype)

    lower = hz[:-2].unsqueeze(1)
    center = hz[1:-1].unsqueeze(1)
    upper = hz[2:].unsqueeze(1)
    freqs = fft_freqs.unsqueeze(0)

    left = (freqs - lower) / (center - lower).clamp_min(1e-12)
    right = (upper - freqs) / (upper - center).clamp_min(1e-12)
    _mel_filters = torch.minimum(left, right).clamp_min(0.0)
    return _mel_filters

def extract_mel(waveform: torch.Tensor) -> torch.Tensor:
    """waveform: (1, T) -> mel: (1, N_MELS, time_frames)"""
    if waveform.shape[0] > 1:
        waveform = waveform.mean(0, keepdim=True)
    window = torch.hann_window(N_FFT, device=waveform.device, dtype=waveform.dtype)
    spec = torch.stft(
        waveform.squeeze(0),
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        win_length=N_FFT,
        window=window,
        return_complex=True,
    ).abs().pow(2)
    mel = _build_mel_filters(waveform.device, waveform.dtype).matmul(spec).unsqueeze(0)
    mel = torch.log(mel + 1e-6)
    return mel
