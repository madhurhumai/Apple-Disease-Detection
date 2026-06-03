"""
train_unet.py — Train U-Net for Apple Leaf Disease Segmentation
================================================================
Trains a U-Net segmentation model to identify infected regions on apple leaves.

Usage:
    python training/train_unet.py --images /path/to/leaf_images --masks /path/to/masks

Dataset structure:
    images/
        img_001.jpg
        img_002.jpg
        ...
    masks/
        img_001.png   (binary: 0=healthy, 255=infected)
        img_002.png
        ...

Output:
    Models/segmentation_unet.pth
"""

import os
import sys
import time
import copy
import argparse
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms


# ─────────────────────────────────────────────────────────────────────────────
# 1. U-Net Architecture
# ─────────────────────────────────────────────────────────────────────────────
class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv(x)


class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        # Encoder
        self.e1 = DoubleConv(3, 64)
        self.pool1 = nn.MaxPool2d(2)
        self.e2 = DoubleConv(64, 128)
        self.pool2 = nn.MaxPool2d(2)
        self.e3 = DoubleConv(128, 256)
        self.pool3 = nn.MaxPool2d(2)

        # Bottleneck
        self.b = DoubleConv(256, 512)

        # Decoder (bilinear upsample + skip concat)
        self.d1 = DoubleConv(512 + 256, 256)
        self.d2 = DoubleConv(256 + 128, 128)
        self.d3 = DoubleConv(128 + 64, 64)

        # Output
        self.out = nn.Conv2d(64, 1, kernel_size=1)

    def forward(self, x):
        e1 = self.e1(x)
        p1 = self.pool1(e1)
        e2 = self.e2(p1)
        p2 = self.pool2(e2)
        e3 = self.e3(p2)
        p3 = self.pool3(e3)

        b = self.b(p3)

        u1 = F.interpolate(b, size=e3.shape[2:], mode="bilinear", align_corners=True)
        u1 = torch.cat([u1, e3], dim=1)
        d1 = self.d1(u1)

        u2 = F.interpolate(d1, size=e2.shape[2:], mode="bilinear", align_corners=True)
        u2 = torch.cat([u2, e2], dim=1)
        d2 = self.d2(u2)

        u3 = F.interpolate(d2, size=e1.shape[2:], mode="bilinear", align_corners=True)
        u3 = torch.cat([u3, e1], dim=1)
        d3 = self.d3(u3)

        return torch.sigmoid(self.out(d3))


# ─────────────────────────────────────────────────────────────────────────────
# 2. Dataset
# ─────────────────────────────────────────────────────────────────────────────
class SegmentationDataset(Dataset):
    def __init__(self, image_dir, mask_dir, img_size=256, augment=False):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.img_size = img_size
        self.augment = augment

        exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        self.images = sorted([
            f for f in os.listdir(image_dir)
            if os.path.splitext(f)[1].lower() in exts
        ])

        # Verify masks exist
        valid = []
        for img_name in self.images:
            base = os.path.splitext(img_name)[0]
            for ext in [".png", ".jpg", ".jpeg", ".bmp"]:
                mask_path = os.path.join(mask_dir, base + ext)
                if os.path.exists(mask_path):
                    valid.append((img_name, base + ext))
                    break
        self.pairs = valid
        print(f"  Found {len(self.pairs)} image-mask pairs")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        img_name, mask_name = self.pairs[idx]

        img = Image.open(os.path.join(self.image_dir, img_name)).convert("RGB")
        mask = Image.open(os.path.join(self.mask_dir, mask_name)).convert("L")

        img = img.resize((self.img_size, self.img_size), Image.LANCZOS)
        mask = mask.resize((self.img_size, self.img_size), Image.NEAREST)

        # Random augmentation
        if self.augment:
            if np.random.rand() > 0.5:
                img = img.transpose(Image.FLIP_LEFT_RIGHT)
                mask = mask.transpose(Image.FLIP_LEFT_RIGHT)
            if np.random.rand() > 0.5:
                img = img.transpose(Image.FLIP_TOP_BOTTOM)
                mask = mask.transpose(Image.FLIP_TOP_BOTTOM)

        img_tensor = transforms.ToTensor()(img)
        mask_array = np.array(mask, dtype=np.float32) / 255.0
        mask_tensor = torch.from_numpy(mask_array).unsqueeze(0)

        return img_tensor, mask_tensor


# ─────────────────────────────────────────────────────────────────────────────
# 3. Loss function (Dice + BCE)
# ─────────────────────────────────────────────────────────────────────────────
class DiceBCELoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.bce = nn.BCELoss()

    def forward(self, pred, target):
        bce_loss = self.bce(pred, target)

        smooth = 1e-6
        pred_flat = pred.view(-1)
        target_flat = target.view(-1)
        intersection = (pred_flat * target_flat).sum()
        dice_loss = 1 - (2.0 * intersection + smooth) / (pred_flat.sum() + target_flat.sum() + smooth)

        return bce_loss + dice_loss


# ─────────────────────────────────────────────────────────────────────────────
# 4. Training
# ─────────────────────────────────────────────────────────────────────────────
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    for images, masks in loader:
        images, masks = images.to(device), masks.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, masks)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * images.size(0)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    total_iou = 0
    count = 0
    for images, masks in loader:
        images, masks = images.to(device), masks.to(device)
        outputs = model(images)
        loss = criterion(outputs, masks)
        total_loss += loss.item() * images.size(0)

        # IoU metric
        preds = (outputs > 0.5).float()
        intersection = (preds * masks).sum(dim=(1, 2, 3))
        union = ((preds + masks) > 0).float().sum(dim=(1, 2, 3))
        iou = (intersection + 1e-6) / (union + 1e-6)
        total_iou += iou.sum().item()
        count += images.size(0)

    return total_loss / len(loader.dataset), total_iou / count


def main(args):
    print("\n" + "═" * 60)
    print("  U-Net Segmentation Training")
    print("═" * 60)

    MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "Models")
    os.makedirs(MODELS_DIR, exist_ok=True)

    # Dataset
    dataset = SegmentationDataset(args.images, args.masks, img_size=256, augment=True)
    if len(dataset) == 0:
        print("❌ No image-mask pairs found!")
        sys.exit(1)

    # Split
    n = len(dataset)
    n_val = max(1, int(n * 0.15))
    n_train = n - n_val

    generator = torch.Generator().manual_seed(42)
    train_ds, val_ds = random_split(dataset, [n_train, n_val], generator=generator)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

    print(f"  Train: {n_train}  Val: {n_val}")

    # Device
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"  Device: {device}\n")

    # Model
    model = UNet().to(device)
    criterion = DiceBCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

    best_val_loss = float("inf")
    best_weights = None
    patience_cnt = 0

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_iou = evaluate(model, val_loader, criterion, device)
        scheduler.step(val_loss)

        elapsed = time.time() - t0
        print(f"  [{epoch:>3}/{args.epochs}]  train_loss={train_loss:.4f}  "
              f"val_loss={val_loss:.4f}  val_IoU={val_iou:.4f}  ({elapsed:.1f}s)")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_weights = copy.deepcopy(model.state_dict())
            patience_cnt = 0
            print(f"    ✅ New best val_loss = {val_loss:.4f}")
        else:
            patience_cnt += 1
            if patience_cnt >= args.patience:
                print(f"\n  ⏹ Early stopping (patience={args.patience})")
                break

    # Save
    if best_weights is not None:
        model.load_state_dict(best_weights)

    weights_path = os.path.join(MODELS_DIR, "segmentation_unet.pth")
    torch.save(model.state_dict(), weights_path)
    print(f"\n✅ U-Net weights saved → {weights_path}")
    print("═" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train U-Net segmentation model")
    parser.add_argument("--images", required=True, help="Path to leaf images directory")
    parser.add_argument("--masks", required=True, help="Path to mask images directory")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=8, dest="batch_size")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=10)
    args = parser.parse_args()
    main(args)
