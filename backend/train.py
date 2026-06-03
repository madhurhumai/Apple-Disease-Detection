"""
train.py  –  Apple Leaf Disease Classifier
==========================================
EfficientNet-B0 transfer learning for 4 apple disease classes.

Usage
-----
    cd "/Users/madhurahuja/Documents/apple project/backend"
    source new_venv/bin/activate
    python train.py --data /path/to/dataset

Dataset folder structure expected (exactly 4 folders):
    dataset/
        Apple Scab/          (or Apple___Apple_scab)
        Black Rot/           (or Apple___Black_rot)
        Cedar Apple Rust/    (or Apple___Cedar_apple_rust)
        Healthy/             (or Apple___healthy)

Outputs (saved to Models/):
    efficientnet_apple.pth     – best checkpoint weights
    class_names.json           – ordered class labels
    training_history.png       – loss/accuracy curves
    confusion_matrix.png       – per-class heatmap
    classification_report.txt  – precision/recall/F1

Final class mapping (ImageFolder alphabetical order):
    0 = Apple Scab
    1 = Black Rot
    2 = Cedar Apple Rust
    3 = Healthy
"""

import os
import sys
import json
import time
import copy
import shutil
import argparse
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import transforms, datasets
import timm
from sklearn.metrics import confusion_matrix, classification_report


# ─────────────────────────────────────────────────────────────────────────────
# 1.  CONFIG
# ─────────────────────────────────────────────────────────────────────────────
MODELS_DIR = os.path.join(os.path.dirname(__file__), "Models")
os.makedirs(MODELS_DIR, exist_ok=True)

EXPECTED_CLASSES = {"Apple Scab", "Black Rot", "Cedar Apple Rust", "Healthy"}

# Map PlantVillage folder names → clean display names
FOLDER_RENAME = {
    "Apple___Apple_scab":       "Apple Scab",
    "Apple___Black_rot":        "Black Rot",
    "Apple___Cedar_apple_rust": "Cedar Apple Rust",
    "Apple___healthy":          "Healthy",
}

IMG_SIZE = 224


# ─────────────────────────────────────────────────────────────────────────────
# 2.  DATA AUGMENTATION
# ─────────────────────────────────────────────────────────────────────────────
train_transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomCrop(IMG_SIZE),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(20),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05),
    transforms.RandomGrayscale(p=0.05),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

val_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


# ─────────────────────────────────────────────────────────────────────────────
# 3.  DATASET PREPARATION
# ─────────────────────────────────────────────────────────────────────────────
def prepare_dataset(data_dir: str) -> str:
    """
    Validate and prepare the dataset directory.
    - Renames PlantVillage-style folders to clean names
    - Removes any class folders not in our 4 target classes
    - Checks for and removes corrupt images
    - Reports class balance

    Returns path to the cleaned dataset directory.
    """
    print("\n" + "═" * 60)
    print("  DATASET PREPARATION")
    print("═" * 60)

    if not os.path.isdir(data_dir):
        print(f"  ❌ Directory not found: {data_dir}")
        sys.exit(1)

    # ── Step 1: Rename PlantVillage folders if present ───────────────────
    for old_name, new_name in FOLDER_RENAME.items():
        old_path = os.path.join(data_dir, old_name)
        new_path = os.path.join(data_dir, new_name)
        if os.path.isdir(old_path) and not os.path.isdir(new_path):
            os.rename(old_path, new_path)
            print(f"  📁 Renamed: {old_name} → {new_name}")

    # ── Step 2: Remove unwanted class folders ────────────────────────────
    all_folders = [
        d for d in os.listdir(data_dir)
        if os.path.isdir(os.path.join(data_dir, d)) and not d.startswith(".")
    ]

    for folder in all_folders:
        if folder not in EXPECTED_CLASSES:
            removed_path = os.path.join(data_dir, folder)
            shutil.rmtree(removed_path)
            print(f"  🗑️  Removed unwanted class: {folder}")

    # ── Step 3: Verify we have exactly 4 classes ─────────────────────────
    remaining = sorted([
        d for d in os.listdir(data_dir)
        if os.path.isdir(os.path.join(data_dir, d)) and not d.startswith(".")
    ])

    if set(remaining) != EXPECTED_CLASSES:
        missing = EXPECTED_CLASSES - set(remaining)
        print(f"\n  ❌ Missing required class folders: {missing}")
        print(f"     Found: {remaining}")
        print(f"     Expected: {sorted(EXPECTED_CLASSES)}")
        sys.exit(1)

    print(f"\n  ✅ Found all 4 required classes: {remaining}")

    # ── Step 4: Check for corrupt images and count ───────────────────────
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}
    total_ok = 0
    total_removed = 0

    for cls in remaining:
        cls_dir = os.path.join(data_dir, cls)
        files = [f for f in os.listdir(cls_dir)
                 if os.path.splitext(f)[1].lower() in exts]

        ok = 0
        for fname in files:
            fpath = os.path.join(cls_dir, fname)
            try:
                with Image.open(fpath) as im:
                    im.verify()
                ok += 1
            except Exception:
                os.remove(fpath)
                total_removed += 1

        total_ok += ok
        print(f"  {cls:<25} {ok:>5} valid images")

    print(f"\n  Total valid images  : {total_ok}")
    if total_removed:
        print(f"  Corrupt removed     : {total_removed}")

    # ── Step 5: Report class balance ─────────────────────────────────────
    counts = []
    for cls in remaining:
        cls_dir = os.path.join(data_dir, cls)
        n = len([f for f in os.listdir(cls_dir) if os.path.splitext(f)[1].lower() in exts])
        counts.append(n)

    if counts:
        ratio = max(counts) / max(min(counts), 1)
        if ratio > 2:
            print(f"\n  ⚠️  Class imbalance (max/min = {ratio:.1f}x) — class weights will be used.")
        else:
            print(f"\n  ✅ Classes are balanced (ratio = {ratio:.1f}x).")

    print("═" * 60 + "\n")
    return data_dir


# ─────────────────────────────────────────────────────────────────────────────
# 4.  MODEL
# ─────────────────────────────────────────────────────────────────────────────
class AppleDiseaseClassifier(nn.Module):
    def __init__(self, num_classes: int = 4, freeze_backbone: bool = False):
        super().__init__()
        self.backbone = timm.create_model(
            "efficientnet_b0", pretrained=True, num_classes=0
        )
        feat_dim = self.backbone.num_features  # 1280

        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

        self.classifier = nn.Sequential(
            nn.Dropout(p=0.4),
            nn.Linear(feat_dim, 512),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(512),
            nn.Dropout(p=0.3),
            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.backbone(x))

    def unfreeze_backbone(self):
        for p in self.backbone.parameters():
            p.requires_grad = True


# ─────────────────────────────────────────────────────────────────────────────
# 5.  TRAINING LOOP
# ─────────────────────────────────────────────────────────────────────────────
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * images.size(0)
        correct += (outputs.argmax(1) == labels).sum().item()
        total += images.size(0)
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)
        preds = outputs.argmax(1)
        total_loss += loss.item() * images.size(0)
        correct += (preds == labels).sum().item()
        total += images.size(0)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
    return total_loss / total, correct / total, all_preds, all_labels


# ─────────────────────────────────────────────────────────────────────────────
# 6.  EVALUATION PLOTS
# ─────────────────────────────────────────────────────────────────────────────
def save_training_curves(history, out_path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    epochs = range(1, len(history["train_loss"]) + 1)

    ax1.plot(epochs, history["train_loss"], "b-o", label="Train", markersize=4)
    ax1.plot(epochs, history["val_loss"],   "r-o", label="Val", markersize=4)
    ax1.set_title("Loss"); ax1.set_xlabel("Epoch"); ax1.legend(); ax1.grid(True)

    ax2.plot(epochs, [x*100 for x in history["train_acc"]], "b-o", label="Train", markersize=4)
    ax2.plot(epochs, [x*100 for x in history["val_acc"]],   "r-o", label="Val", markersize=4)
    ax2.set_title("Accuracy (%)"); ax2.set_xlabel("Epoch"); ax2.legend(); ax2.grid(True)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  📊 Training curves → {out_path}")


def save_confusion_matrix(preds, labels, class_names, out_path):
    cm = confusion_matrix(labels, preds)
    cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm_pct, annot=True, fmt=".1f", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title("Confusion Matrix (%)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  📊 Confusion matrix → {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
# 7.  MAIN TRAINING PIPELINE
# ─────────────────────────────────────────────────────────────────────────────
def main(args):
    # ── Prepare dataset (rename, clean, validate) ────────────────────────
    data_dir = prepare_dataset(args.data)

    # ── Load dataset ─────────────────────────────────────────────────────
    full_dataset = datasets.ImageFolder(data_dir, transform=train_transform)
    class_names = full_dataset.classes  # Alphabetical: Apple Scab, Black Rot, Cedar Apple Rust, Healthy

    print("Final class mapping:")
    for i, name in enumerate(class_names):
        print(f"  [{i}] → {name}")
    print()

    # ── Train / val / test split (70 / 15 / 15) ─────────────────────────
    n = len(full_dataset)
    n_val  = int(n * 0.15)
    n_test = int(n * 0.15)
    n_train = n - n_val - n_test

    generator = torch.Generator().manual_seed(42)
    train_ds, val_ds, test_ds = random_split(
        full_dataset, [n_train, n_val, n_test], generator=generator
    )

    # Apply val/test transform (no augmentation)
    val_ds.dataset = copy.deepcopy(full_dataset)
    test_ds.dataset = copy.deepcopy(full_dataset)
    val_ds.dataset.transform = val_transform
    test_ds.dataset.transform = val_transform

    print(f"Split: Train={n_train}  Val={n_val}  Test={n_test}")

    # ── Class weights ────────────────────────────────────────────────────
    train_labels = [full_dataset.targets[i] for i in train_ds.indices]
    class_counts = np.bincount(train_labels, minlength=len(class_names)).astype(float)
    class_weights = torch.tensor(
        class_counts.sum() / (len(class_names) * class_counts),
        dtype=torch.float
    )
    print(f"Class weights: {dict(zip(class_names, class_weights.numpy().round(3)))}\n")

    # ── DataLoaders ──────────────────────────────────────────────────────
    num_workers = min(4, os.cpu_count() or 1)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True, num_workers=num_workers, pin_memory=True)
    val_loader   = DataLoader(val_ds, batch_size=args.batch_size,
                              shuffle=False, num_workers=num_workers, pin_memory=True)
    test_loader  = DataLoader(test_ds, batch_size=args.batch_size,
                              shuffle=False, num_workers=num_workers, pin_memory=True)

    # ── Device ───────────────────────────────────────────────────────────
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Training on: {device}\n")

    # ── Model ────────────────────────────────────────────────────────────
    model = AppleDiseaseClassifier(
        num_classes=len(class_names),
        freeze_backbone=True,
    ).to(device)

    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))

    # ── Phase 1: Warm-up (train head only) ───────────────────────────────
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr * 5, weight_decay=1e-4
    )
    warmup_epochs = min(5, args.epochs // 4)
    print(f"Phase 1: Warm-up ({warmup_epochs} epochs, backbone frozen)")
    for ep in range(warmup_epochs):
        tl, ta = train_one_epoch(model, train_loader, criterion, optimizer, device)
        vl, va, _, _ = evaluate(model, val_loader, criterion, device)
        print(f"  [{ep+1}/{warmup_epochs}]  loss={tl:.4f}  acc={ta*100:.1f}%  "
              f"| val_loss={vl:.4f}  val_acc={va*100:.1f}%")

    # ── Phase 2: Full fine-tuning ────────────────────────────────────────
    model.unfreeze_backbone()
    optimizer = optim.Adam([
        {"params": model.backbone.parameters(), "lr": args.lr * 0.1},
        {"params": model.classifier.parameters(), "lr": args.lr},
    ], weight_decay=1e-4)

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3, verbose=True
    )

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_acc = 0.0
    best_weights = None
    patience_cnt = 0

    print(f"\nPhase 2: Fine-tuning ({args.epochs} epochs, patience={args.patience})")
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tl, ta = train_one_epoch(model, train_loader, criterion, optimizer, device)
        vl, va, _, _ = evaluate(model, val_loader, criterion, device)
        scheduler.step(vl)

        history["train_loss"].append(tl)
        history["train_acc"].append(ta)
        history["val_loss"].append(vl)
        history["val_acc"].append(va)

        elapsed = time.time() - t0
        print(f"  [{epoch:>3}/{args.epochs}]  loss={tl:.4f}  acc={ta*100:.1f}%  "
              f"| val_loss={vl:.4f}  val_acc={va*100:.1f}%  ({elapsed:.1f}s)")

        if va > best_val_acc:
            best_val_acc = va
            best_weights = copy.deepcopy(model.state_dict())
            patience_cnt = 0
            print(f"    ✅ New best val_acc = {va*100:.2f}%")
        else:
            patience_cnt += 1
            if patience_cnt >= args.patience:
                print(f"\n  ⏹ Early stopping (no improvement for {args.patience} epochs)")
                break

    # ── Restore best weights ─────────────────────────────────────────────
    if best_weights is not None:
        model.load_state_dict(best_weights)

    # ── Test evaluation ──────────────────────────────────────────────────
    print("\n" + "═" * 60)
    print("  TEST SET EVALUATION")
    print("═" * 60)
    test_loss, test_acc, test_preds, test_labels = evaluate(
        model, test_loader, criterion, device
    )
    print(f"  Test Loss : {test_loss:.4f}")
    print(f"  Test Acc  : {test_acc*100:.2f}%")

    report = classification_report(test_labels, test_preds,
                                   target_names=class_names, digits=4)
    print(f"\n{report}")

    # ── Save artefacts ───────────────────────────────────────────────────
    # Weights
    weights_path = os.path.join(MODELS_DIR, "efficientnet_apple.pth")
    torch.save(model.state_dict(), weights_path)
    print(f"\n✅ Model weights  → {weights_path}")

    # Class names
    names_path = os.path.join(MODELS_DIR, "class_names.json")
    with open(names_path, "w") as f:
        json.dump(list(class_names), f, indent=2)
    print(f"✅ Class names    → {names_path}")

    # Classification report
    report_path = os.path.join(MODELS_DIR, "classification_report.txt")
    with open(report_path, "w") as f:
        f.write(f"Test Accuracy: {test_acc*100:.2f}%\n\n")
        f.write(report)
    print(f"✅ Report         → {report_path}")

    # Training curves
    curves_path = os.path.join(MODELS_DIR, "training_history.png")
    save_training_curves(history, curves_path)

    # Confusion matrix
    cm_path = os.path.join(MODELS_DIR, "confusion_matrix.png")
    save_confusion_matrix(test_preds, test_labels, class_names, cm_path)

    print(f"\n🏁 Training complete!  Best val_acc = {best_val_acc*100:.2f}%")
    print(f"   Restart the backend to load the new model.\n")
    print("═" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Apple Disease Classifier (4 classes)")
    parser.add_argument("--data", required=True,
                        help="Path to dataset root (must contain 4 class folders)")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32, dest="batch_size")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=7,
                        help="Early stopping patience")
    args = parser.parse_args()
    main(args)
