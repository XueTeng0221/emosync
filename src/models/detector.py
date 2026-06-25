import torch
import torch.nn as nn
import torch.nn.functional as F
from .visual_encoder import VisualEncoder
from .audio_encoder import AudioEncoder
from .cross_attention import CrossModalAttention


class AVDeepfakeDetector(nn.Module):
    def __init__(self, embed_dim: int = 256, freeze_visual: bool = True,
                 num_classes: int = 2, infonce_temp: float = 0.07,
                 pretrained_visual: bool = True):
        super().__init__()
        self.visual_enc = VisualEncoder(
            embed_dim=embed_dim,
            freeze_backbone=freeze_visual,
            pretrained=pretrained_visual,
        )
        self.audio_enc = AudioEncoder(embed_dim=embed_dim)
        self.av_cross_attn = CrossModalAttention(embed_dim=embed_dim)
        self.va_cross_attn = CrossModalAttention(embed_dim=embed_dim)
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim * 2, 64),
            nn.GELU(),
            nn.Linear(64, num_classes),
        )
        self.temp = infonce_temp

    def _infonce(self, v: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        """Symmetric InfoNCE on mean-pooled visual/audio embeddings."""
        v = F.normalize(v, dim=-1)
        a = F.normalize(a, dim=-1)
        logits = v @ a.T / self.temp
        labels = torch.arange(v.size(0), device=v.device)
        return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2

    def forward(self, frames: torch.Tensor, mel: torch.Tensor):
        """
        frames: (B, T, 3, 224, 224)
        mel:    (B, 1, 80, T_mel)
        returns: (logits (B, num_classes), align_loss scalar)
        """
        v = self.visual_enc(frames)
        a = self.audio_enc(mel)
        av = self.av_cross_attn(v, a)
        va = self.va_cross_attn(a, v)
        v_pool = v.mean(dim=1)
        a_pool = a.mean(dim=1)
        align_loss = self._infonce(v_pool, a_pool)
        pooled = torch.cat([av.mean(dim=1), va.mean(dim=1)], dim=-1)
        return self.classifier(pooled), align_loss
