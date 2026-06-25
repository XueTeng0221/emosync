import csv
import os
import random
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm
from torch.amp import GradScaler
from torch.utils.data import DataLoader, WeightedRandomSampler, random_split
from src.datautils import CREMADDataset, FakeAVCelebDataset, FFPlusPlusDataset, LAVDFDataset
from src.datautils.cremad import CREMAD_CLASS_NAMES
from src.models import AVDeepfakeDetector
from src.models.ablation_models import VisualOnlyDetector
from src.utils import (
    evaluate_metrics, evaluate_metrics_multiclass,
    plot_roc, plot_pr, plot_confusion, plot_loss_curve,
)
from src.utils.config import load_config

_DEFAULTS = dict(
    dataset="fakeavceleb",
    data_root="data/FakeAVCeleb_v1.2/FakeAVCeleb_v1.2",
    csv_path="",
    out_dir="outputs",
    pretrain_ckpt="",
    model_variant="av_cross_attention",
    epochs=20, batch_size=8, lr=1e-4, embed_dim=256,
    freeze_visual=True, num_workers=4, num_classes=2,
    align_weight=0.1, seed=42, val_ratio=0.1,
    train_split="train", val_split="dev",
)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def collate_fn(batch):
    frames, mels, labels = zip(*batch)
    max_t = max(m.shape[-1] for m in mels)
    mels_padded = torch.stack([nn.functional.pad(m, (0, max_t - m.shape[-1])) for m in mels])
    return torch.stack(frames), mels_padded, torch.stack(labels)


def _balanced_sampler(dataset):
    if hasattr(dataset, "indices") and hasattr(dataset, "dataset"):
        labels = torch.tensor([dataset.dataset.samples[i][-1] for i in dataset.indices])
    else:
        labels = torch.tensor([sample[-1] for sample in dataset.samples])
    counts = torch.bincount(labels)
    weights = (1.0 / counts)[labels]
    return WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)


def _split_dataset(dataset, cfg):
    val_size = max(1, int(len(dataset) * cfg.val_ratio))
    train_size = len(dataset) - val_size
    if train_size <= 0:
        raise ValueError(f"Dataset is too small to split: {len(dataset)} samples")
    generator = torch.Generator().manual_seed(cfg.seed)
    return random_split(dataset, [train_size, val_size], generator=generator)


def _csv_for_split(csv_path, split):
    if "{split}" not in csv_path:
        return csv_path
    split_path = csv_path.replace("{split}", split)
    if os.path.exists(split_path):
        return split_path
    return None


def build_loaders(cfg):
    kw = dict(batch_size=cfg.batch_size, num_workers=cfg.num_workers, collate_fn=collate_fn)
    if cfg.dataset == "fakeavceleb":
        train_csv = _csv_for_split(cfg.csv_path, "train")
        val_csv = _csv_for_split(cfg.csv_path, "val")
        if train_csv and val_csv and train_csv != val_csv:
            train_set = FakeAVCelebDataset(cfg.data_root, train_csv)
            val_set = FakeAVCelebDataset(cfg.data_root, val_csv)
        else:
            dataset = FakeAVCelebDataset(cfg.data_root, train_csv or cfg.csv_path)
            train_set, val_set = _split_dataset(dataset, cfg)
        sampler = _balanced_sampler(train_set)
        return DataLoader(train_set, sampler=sampler, **kw), DataLoader(val_set, shuffle=False, **kw)
    elif cfg.dataset == "ffplusplus":
        train_csv = _csv_for_split(cfg.csv_path, "train")
        val_csv = _csv_for_split(cfg.csv_path, "val")
        if train_csv and val_csv and train_csv != val_csv:
            train_set = FFPlusPlusDataset(cfg.data_root, train_csv)
            val_set = FFPlusPlusDataset(cfg.data_root, val_csv)
        else:
            dataset = FFPlusPlusDataset(cfg.data_root, train_csv or cfg.csv_path)
            train_set, val_set = _split_dataset(dataset, cfg)
        return DataLoader(train_set, shuffle=True, **kw), DataLoader(val_set, shuffle=False, **kw)
    elif cfg.dataset == "cremad":
        dataset = CREMADDataset(cfg.data_root)
        train_set, val_set = _split_dataset(dataset, cfg)
        sampler = _balanced_sampler(train_set)
        return DataLoader(train_set, sampler=sampler, **kw), DataLoader(val_set, shuffle=False, **kw)
    elif cfg.dataset == "lavdf":
        train_set = LAVDFDataset(cfg.data_root, cfg.csv_path, split=cfg.train_split)
        val_set = LAVDFDataset(cfg.data_root, cfg.csv_path, split=cfg.val_split)
        sampler = _balanced_sampler(train_set)
        return DataLoader(train_set, sampler=sampler, **kw), DataLoader(val_set, shuffle=False, **kw)
    else:
        raise ValueError(f"Unsupported dataset: {cfg.dataset}. Use fakeavceleb, ffplusplus, cremad, or lavdf.")


def _load_pretrained_encoders(model, ckpt_path):
    """Load visual_enc and audio_enc weights from a pretrained checkpoint."""
    state = torch.load(ckpt_path, map_location="cpu")
    enc_state = {k: v for k, v in state.items()
                 if k.startswith("visual_enc.") or k.startswith("audio_enc.")}
    missing, unexpected = model.load_state_dict(enc_state, strict=False)
    print(f"Loaded pretrained encoders from {ckpt_path} "
          f"(missing={len(missing)}, unexpected={len(unexpected)})")


def build_model(cfg):
    if cfg.dataset == "ffplusplus" and cfg.model_variant != "visual_only":
        raise ValueError("FF++ finetuning is visual-only; set model_variant=visual_only.")
    if cfg.dataset == "fakeavceleb" and cfg.model_variant != "av_cross_attention":
        raise ValueError("FakeAVCeleb main finetuning uses model_variant=av_cross_attention.")
    if cfg.dataset == "lavdf" and cfg.model_variant != "av_cross_attention":
        raise ValueError("LAV-DF finetuning uses model_variant=av_cross_attention.")
    if cfg.dataset == "cremad" and cfg.model_variant != "av_cross_attention":
        raise ValueError("CREMA-D pretraining uses model_variant=av_cross_attention.")
    if cfg.model_variant == "visual_only":
        return VisualOnlyDetector(
            embed_dim=cfg.embed_dim,
            freeze_visual=cfg.freeze_visual,
            num_classes=cfg.num_classes,
        )
    if cfg.model_variant == "av_cross_attention":
        return AVDeepfakeDetector(
            embed_dim=cfg.embed_dim,
            freeze_visual=cfg.freeze_visual,
            num_classes=cfg.num_classes,
        )
    raise ValueError(f"Unsupported model_variant: {cfg.model_variant}")


def _forward_model(model, frames, mel):
    out = model(frames, mel)
    if isinstance(out, tuple):
        return out
    return out, torch.tensor(0.0, device=frames.device)


def _append_metrics_csv(csv_path, row, fieldnames):
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    write_header = not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def _run_epoch(model, loader, optimizer, criterion, scaler, device, cfg, train=True):
    model.train() if train else model.eval()
    total_loss = 0.0
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for frames, mel, labels in tqdm(loader, desc=f"[{'Training' if train else 'Validation'}]"):
            frames, mel, labels = frames.to(device), mel.to(device), labels.to(device)
            if train:
                optimizer.zero_grad()
            with torch.amp.autocast("cuda"):
                logits, align_loss = _forward_model(model, frames, mel)
                loss = criterion(logits.float(), labels) + cfg.align_weight * align_loss
            if train:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            total_loss += loss.item()
    return total_loss / len(loader)


def evaluate(model, loader, criterion, device, out_dir, num_classes, align_weight=0.1, class_names=None):
    model.eval()
    total_loss, all_labels, all_preds, all_scores = 0.0, [], [], []
    with torch.no_grad():
        for frames, mel, labels in tqdm(loader, desc=f"[Validation]"):
            frames, mel, labels = frames.to(device), mel.to(device), labels.to(device)
            with torch.amp.autocast("cuda"):
                logits, align_loss = _forward_model(model, frames, mel)
            total_loss += (criterion(logits.float(), labels) + align_weight * align_loss).item()
            probs = torch.softmax(logits, dim=1)
            all_preds.extend(probs.argmax(dim=1).cpu().tolist())
            all_labels.extend(labels.cpu().tolist())
            if num_classes == 2:
                all_scores.extend(probs[:, 1].cpu().tolist())

    if num_classes == 2:
        metrics = evaluate_metrics(all_labels, all_scores)
        plot_roc(all_labels, all_scores, save_path=os.path.join(out_dir, "roc.png"))
        plot_pr(all_labels, all_scores,  save_path=os.path.join(out_dir, "pr.png"))
        plot_confusion(all_labels, all_preds, save_path=os.path.join(out_dir, "confusion.png"))
    else:
        metrics = evaluate_metrics_multiclass(all_labels, all_preds)
        names = class_names or tuple(str(i) for i in range(num_classes))
        plot_confusion(all_labels, all_preds, save_path=os.path.join(out_dir, "confusion.png"), class_names=names)
    return total_loss / len(loader), metrics


def _train_loop(model, train_loader, val_loader, criterion, device, cfg):
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=cfg.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    scaler = GradScaler("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(cfg.out_dir, exist_ok=True)
    train_losses, val_losses = [], []
    best_val_loss = float("inf")

    for epoch in tqdm(range(cfg.epochs), desc="Training"):
        train_loss = _run_epoch(model, train_loader, optimizer, criterion, scaler, device, cfg, train=True)
        scheduler.step()
        class_names = CREMAD_CLASS_NAMES if cfg.dataset == "cremad" else None
        val_loss, metrics = evaluate(
            model, val_loader, criterion, device, cfg.out_dir,
            cfg.num_classes, cfg.align_weight, class_names=class_names,
        )
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        metrics_row = {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_loss": val_loss,
            **metrics,
        }
        _append_metrics_csv(
            os.path.join(cfg.out_dir, "metrics.csv"),
            metrics_row,
            ["epoch", "train_loss", "val_loss", "auc", "ap", "eer", "accuracy", "macro_f1"],
        )
        metrics_str = " ".join(f"{k}={v:.4f}" for k, v in metrics.items())
        print(f"Epoch {epoch+1}/{cfg.epochs} | train={train_loss:.4f} val={val_loss:.4f} {metrics_str}")
        torch.save(model.state_dict(), os.path.join(cfg.out_dir, "ckpt_last.pt"))
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), os.path.join(cfg.out_dir, "ckpt_best.pt"))

    plot_loss_curve(train_losses, val_losses, save_path=os.path.join(cfg.out_dir, "loss.png"))


def finetune(cfg):
    """Binary Real/Fake finetuning on FakeAVCeleb/FF++ or CREMA-D emotion pretraining."""
    assert cfg.dataset in ("fakeavceleb", "ffplusplus", "cremad", "lavdf"), \
        "train stage requires dataset=fakeavceleb, ffplusplus, cremad, or lavdf"
    if cfg.dataset in ("fakeavceleb", "ffplusplus", "lavdf"):
        assert cfg.num_classes == 2, "finetuning expects binary labels (num_classes=2)"
    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader = build_loaders(cfg)

    model = build_model(cfg).to(device)

    if cfg.pretrain_ckpt:
        _load_pretrained_encoders(model, cfg.pretrain_ckpt)

    stage = "pretrain" if cfg.dataset == "cremad" else "finetune"
    print(f"[{stage}/{cfg.dataset}/{cfg.model_variant}] device={device}  params={sum(p.numel() for p in model.parameters() if p.requires_grad)}")
    criterion = nn.CrossEntropyLoss()
    _train_loop(model, train_loader, val_loader, criterion, device, cfg)


def train(cfg):
    finetune(cfg)


if __name__ == "__main__":
    train(load_config(_DEFAULTS))
