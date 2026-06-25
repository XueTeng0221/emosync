"""
Pre-trained Backbone Encoders (Stage 1 substitute).

Loads locally available pre-trained visual encoder (torchvision ViT, no HF needed)
and a trainable CNN audio encoder (since HF is blocked).
Outputs token sequences (a, v) for AVFF Stage 2.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio


# ======================================================================
# Visual Backbone (torchvision ViT, works offline)
# ======================================================================

class VisualBackbone(nn.Module):
    """Frozen torchvision ViT-B/16.  Each frame → [CLS] token."""

    def __init__(self, embed_dim: int = 768, freeze: bool = True):
        super().__init__()
        from torchvision.models import vit_b_16, ViT_B_16_Weights
        vit = vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1)
        self.conv_proj = vit.conv_proj
        self.class_token = vit.class_token
        self.pos_embed = vit.encoder.pos_embedding
        self.layers = vit.encoder.layers       # Sequential of 12 transformer blocks
        self.ln_post = vit.encoder.ln           # final LayerNorm
        self.embed_dim = embed_dim

        if freeze:
            for p in self.parameters():
                p.requires_grad_(False)

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        B, T, C, H, W = frames.shape
        frames = frames.view(B * T, C, H, W)
        # Resize to 224 if needed
        if H != 224 or W != 224:
            frames = F.interpolate(frames, size=(224, 224), mode='bilinear',
                                   align_corners=False)

        x = self.conv_proj(frames)                      # (BT, 768, 14, 14)
        x = x.flatten(2).transpose(1, 2)                # (BT, 196, 768)
        cls = self.class_token.expand(B * T, -1, -1)    # (BT, 1, 768)
        x = torch.cat([cls, x], dim=1)                  # (BT, 197, 768)
        x = x + self.pos_embed

        x = self.layers(x)                               # (BT, 197, 768)
        x = self.ln_post(x)
        out = x[:, 0]                                    # [CLS] → (BT, 768)
        return out.view(B, T, -1)                        # (B, T, 768)


# ======================================================================
# Audio Backbone (CNN-based, trainable — no HF needed)
# ======================================================================

class AudioBackbone(nn.Module):
    """
    CNN audio encoder for Mel-spectrograms → temporal token sequence.

    Since HuggingFace is blocked, this is trained from scratch as part of
    the overall AVFF pipeline.  Architecture: Conv1d stack + Transformer.
    """

    def __init__(self, n_mels: int = 128, embed_dim: int = 768,
                 target_frames: int = 8, freeze: bool = False):
        super().__init__()
        # Mel → feature map
        self.conv = nn.Sequential(
            nn.Conv1d(n_mels, 256, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(256), nn.GELU(),
            nn.Conv1d(256, 512, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(512), nn.GELU(),
        )
        # Temporal pooling to target_frames
        self.temporal_pool = nn.AdaptiveAvgPool1d(target_frames)
        # Project to embed_dim
        self.proj = nn.Linear(512, embed_dim)
        # Lightweight transformer for temporal context
        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=embed_dim, nhead=8,
                dim_feedforward=embed_dim * 2,
                batch_first=True, activation="gelu",
            ), num_layers=2
        )
        self.embed_dim = embed_dim
        self.target_frames = target_frames

        if freeze:
            for p in self.parameters():
                p.requires_grad_(False)

    def forward(self, waveforms: torch.Tensor) -> torch.Tensor:
        """
        Args:
            waveforms: (B, T_audio) raw audio at 16kHz
        Returns:
            (B, target_frames, embed_dim)
        """
        # Convert to Mel spectrogram on the fly
        mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=16000, n_mels=128,
            n_fft=400, hop_length=160,
        ).to(waveforms.device)(waveforms)               # (B, 128, T_mel)

        mel = torch.log(mel + 1e-6)

        # If T_mel is too short, pad
        min_len = self.target_frames * 2
        if mel.shape[-1] < min_len:
            mel = F.pad(mel, (0, min_len - mel.shape[-1]))

        x = self.conv(mel)                               # (B, 512, T')
        x = self.temporal_pool(x)                        # (B, 512, target_frames)
        x = x.transpose(1, 2)                            # (B, target_frames, 512)
        x = self.proj(x)                                 # (B, target_frames, embed_dim)

        if self.transformer is not None:
            x = self.transformer(x)                      # (B, target_frames, embed_dim)

        return x


# ======================================================================
# Combined Backbone
# ======================================================================

class AVFFBackbone(nn.Module):
    """Combined Visual (frozen ViT) + Audio (trainable CNN) backbone."""

    def __init__(self, cfg: dict):
        super().__init__()
        b_cfg = cfg["backbone"]
        a_cfg = cfg["avff"]

        self.visual = VisualBackbone(
            embed_dim=b_cfg["visual"]["visual_dim"],
            freeze=b_cfg["visual"]["freeze"],
        )

        self.audio = AudioBackbone(
            n_mels=cfg["data"]["mel_bins"],
            embed_dim=b_cfg["audio"]["audio_dim"],
            target_frames=a_cfg["num_slices"],
            freeze=b_cfg["audio"]["freeze"],
        )

    def forward(self, frames: torch.Tensor,
                waveforms: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        v = self.visual(frames)
        a = self.audio(waveforms)
        return v, a
