"""
AVFF Stage 2 Training — FakeAVCeleb Classification.

Two modes:
  - npz:  loads pre-extracted features (fast, GPU 80%+)
  - live: loads raw videos (slow, GPU 1%)
"""
import os, sys, random, json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from torch.amp import GradScaler
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.models.backbone import AVFFBackbone
from src.models.avff import AVFFStage2
from src.utils import load_yaml, compute_metrics, plot_curves


def set_seed(seed): random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def build_loaders(cfg):
    data, t_cfg = cfg["data"], cfg["train"]
    npz_path = data.get("npz_path", "")

    if npz_path and os.path.exists(npz_path):
        # ===== FAST MODE: .npz =====
        from src.data.npz_dataset import NPZDataset, collate_fn
        full = NPZDataset(npz_path)
        n = len(full)
        n_train = int(n * cfg["train"]["train_ratio"])
        indices = torch.randperm(n, generator=torch.Generator().manual_seed(cfg["train"]["seed"]))
        train_idx = indices[:n_train].tolist()
        val_idx = indices[n_train:].tolist()

        from torch.utils.data import Subset
        train_set = Subset(full, train_idx)
        val_set = Subset(full, val_idx)

        train_labels = full.labels[train_idx]
        counts = torch.bincount(train_labels)
        weights = (1.0 / counts)[train_labels]
        sampler = WeightedRandomSampler(weights, len(weights), replacement=True)

        print(f"[Data] .npz mode: {n_train} train / {len(val_idx)} val")
    else:
        # ===== SLOW MODE: raw videos =====
        from src.data.fakeavceleb_dataset import FakeAVCelebDataset, collate_fn
        kw = dict(root=data["fakeavceleb_root"], clip_duration=data["clip_duration"],
                  fps=data["fps"], audio_sr=data["audio_sr"], face_size=data["face_size"])
        train_csv = data["fakeavceleb_csv"].replace("{split}", "train")
        val_csv = data["fakeavceleb_csv"].replace("{split}", "val")
        train_set = FakeAVCelebDataset(csv_path=train_csv, mode="train", **kw)
        subset = t_cfg.get("train_subset", 0)
        if subset > 0 and subset < len(train_set):
            idx = random.sample(range(len(train_set)), subset)
            train_set = torch.utils.data.Subset(train_set, idx)
            train_set.labels = [train_set.dataset.labels[i] for i in idx]
        val_set = FakeAVCelebDataset(csv_path=val_csv, mode="val", **kw)
        labels = torch.tensor(train_set.labels)
        counts = torch.bincount(labels)
        weights = (1.0 / counts)[labels]
        sampler = WeightedRandomSampler(weights, len(weights), replacement=True)

    train_loader = DataLoader(train_set, batch_size=t_cfg["batch_size"],
                              sampler=sampler, collate_fn=collate_fn, num_workers=0)
    val_loader = DataLoader(val_set, batch_size=t_cfg["batch_size"] * 2,
                            shuffle=False, collate_fn=collate_fn, num_workers=0)
    return train_loader, val_loader


def train(cfg_path="config_avff.yaml"):
    cfg = load_yaml(cfg_path)
    set_seed(cfg["train"]["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    train_loader, val_loader = build_loaders(cfg)

    print("Loading backbone (frozen ViT + trainable CNN audio)...")
    backbone = AVFFBackbone(cfg).to(device)
    avff_cfg = cfg["avff"]
    stage2 = AVFFStage2(
        visual_dim=cfg["backbone"]["visual"]["visual_dim"],
        audio_dim=cfg["backbone"]["audio"]["audio_dim"],
        embed_dim=avff_cfg["embed_dim"], num_heads=avff_cfg["a2v_heads"],
        visual_tokens=int(cfg["data"]["clip_duration"] * cfg["data"]["fps"]),
        audio_tokens=avff_cfg["num_slices"],
        patch_reduction_layers=avff_cfg["patch_reduction_layers"],
        classifier_layers=avff_cfg["classifier_layers"],
        dropout=avff_cfg["dropout"],
    ).to(device)
    print(f"Stage 2 params: {sum(p.numel() for p in stage2.parameters() if p.requires_grad)/1e6:.2f}M")

    t_cfg = cfg["train"]
    optimizer = torch.optim.AdamW(stage2.parameters(), lr=t_cfg["lr"],
                                  weight_decay=t_cfg["weight_decay"])
    criterion = nn.CrossEntropyLoss()
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=2)
    scaler = GradScaler(device.type) if t_cfg["use_amp"] else None

    os.makedirs(cfg["output"]["model_dir"], exist_ok=True)
    os.makedirs(cfg["output"]["log_dir"], exist_ok=True)

    train_losses, val_history, best_auc = [], {}, 0.0

    for epoch in range(t_cfg["epochs"]):
        stage2.train()
        total_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{t_cfg['epochs']}")
        for frames, waveforms, labels in pbar:
            frames, waveforms, labels = frames.to(device), waveforms.to(device), labels.to(device)
            optimizer.zero_grad()
            if scaler:
                with torch.amp.autocast(device.type):
                    v_tokens, a_tokens = backbone(frames, waveforms)
                    loss = criterion(stage2(v_tokens, a_tokens)["logits"], labels)
                scaler.scale(loss).backward(); scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(stage2.parameters(), 1.0)
                scaler.step(optimizer); scaler.update()
            else:
                v_tokens, a_tokens = backbone(frames, waveforms)
                loss = criterion(stage2(v_tokens, a_tokens)["logits"], labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(stage2.parameters(), 1.0)
                optimizer.step()
            total_loss += loss.item()
            pbar.set_postfix(loss=total_loss/(pbar.n+1))

        scheduler.step()
        avg_loss = total_loss / len(train_loader)
        train_losses.append(avg_loss)

        # Validate
        stage2.eval()
        all_labels, all_scores = [], []
        with torch.no_grad():
            for frames, waveforms, labels in val_loader:
                frames, waveforms = frames.to(device), waveforms.to(device)
                v_tokens, a_tokens = backbone(frames, waveforms)
                probs = torch.softmax(stage2(v_tokens, a_tokens)["logits"], dim=1)
                all_scores.extend(probs[:, 1].cpu().tolist())
                all_labels.extend(labels.tolist())

        m = compute_metrics(np.array(all_labels), np.array(all_scores))
        val_history[epoch + 1] = m
        print(f"Epoch {epoch+1:3d} | loss={avg_loss:.4f}  AUC={m['auc']:.4f}  AP={m['ap']:.4f}  ACC={m['acc']:.4f}")

        if m["auc"] > best_auc:
            best_auc = m["auc"]
            torch.save({"stage2": stage2.state_dict(), "epoch": epoch+1, "metrics": m},
                       os.path.join(cfg["output"]["model_dir"], "best_model.pt"))

        # Save checkpoint every epoch (resume-safe)
        torch.save({"stage2": stage2.state_dict(), "epoch": epoch+1,
                    "optimizer": optimizer.state_dict()},
                   os.path.join(cfg["output"]["model_dir"], "last_checkpoint.pt"))

    torch.save({"stage2": stage2.state_dict(), "epoch": t_cfg["epochs"]},
               os.path.join(cfg["output"]["model_dir"], "last_model.pt"))
    plot_curves(train_losses, val_history, os.path.join(cfg["output"]["log_dir"], "training.png"))
    print(f"\nBest AUC: {best_auc:.4f}")

    with open(cfg["output"]["results"], "w") as f:
        json.dump({"best_auc": best_auc,
                   "final": val_history[t_cfg["epochs"]],
                   "history": {str(k): v for k, v in val_history.items()}}, f, indent=2)
    return best_auc, val_history


if __name__ == "__main__":
    train()
