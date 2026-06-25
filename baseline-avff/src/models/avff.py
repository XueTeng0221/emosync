"""
AVFF Stage 2: Cross-Modal Fusion + Classification Head

Based on Oorloff et al., CVPR 2024, Section 3.3 + Fig. 3.

Architecture:
  1. Frozen pre-trained encoders → (a, v) feature tokens
  2. A2V / V2A cross-modal networks → (av, va) cross-modal tokens
  3. Concatenate: fa = a⊕av, fv = v⊕va
  4. Patch reduction MLPs: Ψa(fa), Ψv(fv)
  5. Classifier MLP: Γ(Ψa(fa) ⊕ Ψv(fv)) → real/fake
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


# ======================================================================
# A2V / V2A Cross-Modal Networks
# ======================================================================

class CrossModalBridge(nn.Module):
    """
    A2V or V2A network.
    Single transformer block + linear projection to match target modality
    token dimension AND token count.
    """

    def __init__(self, in_dim: int, out_dim: int, in_tokens: int,
                 out_tokens: int, num_heads: int = 8,
                 dropout: float = 0.1):
        super().__init__()
        self.token_match = nn.Linear(in_dim, out_dim)
        # Adapt token count if modalities have different temporal lengths
        self.token_adapt = None
        if in_tokens != out_tokens:
            self.token_adapt = nn.Linear(in_tokens, out_tokens)

        self.transformer = nn.TransformerEncoderLayer(
            d_model=out_dim, nhead=num_heads,
            dim_feedforward=out_dim * 4, dropout=dropout,
            batch_first=True, activation="gelu",
        )
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, N_src, in_dim)  — source modality tokens
        Returns:
            (B, N_tgt, out_dim)     — cross-modal tokens (matches target modality)
        """
        x = self.token_match(x)                      # (B, N_src, out_dim)
        if self.token_adapt is not None:
            x = x.transpose(1, 2)                    # (B, out_dim, N_src)
            x = self.token_adapt(x)                  # (B, out_dim, N_tgt)
            x = x.transpose(1, 2)                    # (B, N_tgt, out_dim)
        x = self.transformer(x)
        return self.norm(x)


# ======================================================================
# Patch Reduction Networks (Ψa, Ψv)
# ======================================================================

class PatchReduction(nn.Module):
    """
    Distills token sequence into a single feature vector.
    3-layer MLP over the token dimension.
    """

    def __init__(self, token_dim: int, hidden_dim: int = 512,
                 num_layers: int = 3, dropout: float = 0.1):
        super().__init__()
        layers = []
        in_d = token_dim
        for i in range(num_layers - 1):
            layers.extend([
                nn.Linear(in_d, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            ])
            in_d = hidden_dim
        layers.append(nn.Linear(in_d, hidden_dim))
        self.mlp = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, N_tokens, token_dim)
        Returns:
            (B, hidden_dim)
        """
        return self.mlp(x.mean(dim=1))   # mean pool → MLP


# ======================================================================
# Full AVFF Stage 2 Model
# ======================================================================

class AVFFStage2(nn.Module):
    """
    AVFF Stage 2: takes pre-trained audio & visual features,
    applies cross-modal fusion and classification.
    """

    def __init__(self, visual_dim: int = 768, audio_dim: int = 768,
                 embed_dim: int = 512, num_heads: int = 8,
                 visual_tokens: int = 16, audio_tokens: int = 8,
                 patch_reduction_layers: int = 3,
                 classifier_layers: int = 4, dropout: float = 0.1):
        super().__init__()

        # Project both modalities to common dimension
        self.vis_proj = nn.Linear(visual_dim, embed_dim)
        self.aud_proj = nn.Linear(audio_dim, embed_dim)

        # Cross-modal bridges (match target modality token counts)
        # A2V: audio tokens → visual token space (visual_tokens output)
        # V2A: visual tokens → audio token space (audio_tokens output)
        self.a2v = CrossModalBridge(embed_dim, embed_dim,
                                    audio_tokens, visual_tokens,
                                    num_heads, dropout)
        self.v2a = CrossModalBridge(embed_dim, embed_dim,
                                    visual_tokens, audio_tokens,
                                    num_heads, dropout)

        # Patch reduction (Ψa, Ψv)
        self.psi_a = PatchReduction(embed_dim * 2, embed_dim,
                                    patch_reduction_layers, dropout)
        self.psi_v = PatchReduction(embed_dim * 2, embed_dim,
                                    patch_reduction_layers, dropout)

        # Classifier head (Γ)
        clf_layers = []
        in_d = embed_dim * 2
        for i in range(classifier_layers - 1):
            clf_layers.extend([
                nn.Linear(in_d, in_d // 2),
                nn.GELU(),
                nn.Dropout(dropout),
            ])
            in_d //= 2
        clf_layers.append(nn.Linear(in_d, 2))
        self.classifier = nn.Sequential(*clf_layers)

    def forward(self, v_tokens: torch.Tensor,
                a_tokens: torch.Tensor) -> dict[str, torch.Tensor]:
        """
        Args:
            v_tokens: (B, Nv, visual_dim) — visual backbone output
            a_tokens: (B, Na, audio_dim)  — audio backbone output
        Returns:
            dict with "logits" (B, 2), "fa", "fv", etc.
        """
        # Project to common dim
        v = self.vis_proj(v_tokens)   # (B, Nv, D)
        a = self.aud_proj(a_tokens)   # (B, Na, D)

        # Cross-modal
        av = self.v2a(v)              # visual → audio space
        va = self.a2v(a)              # audio → visual space

        # Concatenate per-modality features
        fa = torch.cat([a, av], dim=-1)   # (B, Na, 2D)
        fv = torch.cat([v, va], dim=-1)   # (B, Nv, 2D)

        # Patch reduction
        fa_vec = self.psi_a(fa)           # (B, D)
        fv_vec = self.psi_v(fv)           # (B, D)

        # Classifier
        concat = torch.cat([fa_vec, fv_vec], dim=-1)  # (B, 2D)
        logits = self.classifier(concat)              # (B, 2)

        return {"logits": logits, "fa": fa_vec, "fv": fv_vec}
