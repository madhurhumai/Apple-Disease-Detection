"""
validate_dataset.py  –  Apple Disease Dataset Auditor
======================================================
Run BEFORE training to catch every data-quality problem.

Usage:
    cd "/Users/madhurahuja/Documents/apple project/backend"
    source venv/bin/activate
    python validate_dataset.py --data /path/to/PlantVillage/apple_only
"""

import os
import sys
import json
import hashlib
import argparse
import collections
from pathlib import Path
from PIL import Image

# ─────────────────────────────────────────────────────────────────────────────
VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}
MIN_DIM    = 32    # pixels – anything smaller is probably a thumbnail artefact
MAX_MB     = 20    # flag images larger than this

PLANTVILLAGE_MAP = {
    "Apple___Apple_scab":       "Apple Scab",
    "Apple___Black_rot":        "Black Rot",
    "Apple___Cedar_apple_rust": "Cedar Apple Rust",
    "Apple___healthy":          "Healthy",
}


# ─────────────────────────────────────────────────────────────────────────────
def md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def audit(data_dir: str) -> dict:
    data_dir = os.path.abspath(data_dir)
    print("\n" + "═" * 65)
    print("  APPLE DISEASE DATASET AUDIT")
    print(f"  Path: {data_dir}")
    print("═" * 65)

    if not os.path.isdir(data_dir):
        print(f"\n❌  Directory not found: {data_dir}")
        sys.exit(1)

    classes = sorted([
        d for d in os.listdir(data_dir)
        if os.path.isdir(os.path.join(data_dir, d)) and not d.startswith(".")
    ])

    if not classes:
        print("❌  No class subdirectories found.")
        sys.exit(1)

    # ── 1. FOLDER / CLASS LABELS ─────────────────────────────────────────────
    print(f"\n{'─'*65}")
    print("  1. FOLDER STRUCTURE & CLASS LABELS")
    print(f"{'─'*65}")
    unknown = []
    for cls in classes:
        display = PLANTVILLAGE_MAP.get(cls, None)
        if display:
            print(f"  ✅  {cls:<35} → {display}")
        else:
            unknown.append(cls)
            print(f"  ⚠️   {cls:<35} → (custom / unknown name)")
    if unknown:
        print(f"\n  ℹ️   {len(unknown)} custom class(es) detected.")
        print("      They will be used as-is. Add them to PLANTVILLAGE_MAP if needed.")

    # ── 2. PER-CLASS IMAGE COUNTS & IMBALANCE ────────────────────────────────
    print(f"\n{'─'*65}")
    print("  2. IMAGE COUNTS & CLASS IMBALANCE")
    print(f"{'─'*65}")

    counts       = {}
    all_files    = {}   # cls → list of abs paths
    corrupt      = {}   # cls → list of filenames
    too_small    = {}   # cls → list of filenames
    too_large    = {}   # cls → list of filenames
    hash_seen    = {}   # md5 → (cls, fname)  for duplicate detection
    duplicates   = []   # list of (path1, path2)

    for cls in classes:
        cls_dir   = os.path.join(data_dir, cls)
        files     = [
            f for f in os.listdir(cls_dir)
            if os.path.splitext(f)[1].lower() in VALID_EXTS
        ]
        abs_paths = [os.path.join(cls_dir, f) for f in files]
        all_files[cls]  = abs_paths
        corrupt[cls]    = []
        too_small[cls]  = []
        too_large[cls]  = []

        for fpath in abs_paths:
            fname = os.path.basename(fpath)
            # Corruption check
            try:
                with Image.open(fpath) as im:
                    im.verify()
                with Image.open(fpath) as im:
                    w, h = im.size
                    if w < MIN_DIM or h < MIN_DIM:
                        too_small[cls].append(fname)
            except Exception:
                corrupt[cls].append(fname)
                continue

            # Size check
            mb = os.path.getsize(fpath) / 1e6
            if mb > MAX_MB:
                too_large[cls].append(fname)

            # Duplicate check (md5)
            h_val = md5(fpath)
            if h_val in hash_seen:
                duplicates.append((fpath, hash_seen[h_val]))
            else:
                hash_seen[h_val] = fpath

        ok_count     = len(files) - len(corrupt[cls])
        counts[cls]  = ok_count

    # Print table
    max_cnt = max(counts.values()) if counts else 1
    for cls in classes:
        ok  = counts[cls]
        bar = "█" * int(ok / max_cnt * 30) if max_cnt else ""
        display = PLANTVILLAGE_MAP.get(cls, cls)
        print(f"  {display:<28} {ok:>5}  {bar}")

    total = sum(counts.values())
    print(f"\n  Total valid images: {total}")

    if counts:
        mx, mn = max(counts.values()), min(counts.values())
        ratio  = mx / max(mn, 1)
        if ratio > 3:
            print(f"  ⚠️   HIGH imbalance: max/min = {ratio:.1f}x — use --use-class-weights in train.py")
        elif ratio > 1.5:
            print(f"  ⚠️   Moderate imbalance: max/min = {ratio:.1f}x — class weights recommended")
        else:
            print(f"  ✅  Balanced dataset (max/min = {ratio:.1f}x)")

    # ── 3. CORRUPT / TINY / OVERSIZED IMAGES ─────────────────────────────────
    print(f"\n{'─'*65}")
    print("  3. CORRUPT / TINY / OVERSIZED IMAGES")
    print(f"{'─'*65}")
    any_issue = False
    for cls in classes:
        display = PLANTVILLAGE_MAP.get(cls, cls)
        if corrupt[cls]:
            any_issue = True
            print(f"  ❌  {display} — {len(corrupt[cls])} corrupt:")
            for f in corrupt[cls][:5]:
                print(f"        {f}")
            if len(corrupt[cls]) > 5:
                print(f"        ... and {len(corrupt[cls])-5} more")
        if too_small[cls]:
            any_issue = True
            print(f"  ⚠️   {display} — {len(too_small[cls])} images < {MIN_DIM}px")
        if too_large[cls]:
            print(f"  ℹ️   {display} — {len(too_large[cls])} images > {MAX_MB}MB (slow I/O)")
    if not any_issue:
        print("  ✅  No corrupt or undersized images found.")

    # ── 4. DUPLICATES ────────────────────────────────────────────────────────
    print(f"\n{'─'*65}")
    print("  4. DUPLICATE DETECTION (md5 hash)")
    print(f"{'─'*65}")
    if duplicates:
        print(f"  ⚠️   {len(duplicates)} duplicate pair(s) found:")
        for a, b in duplicates[:10]:
            print(f"       {os.path.relpath(a, data_dir)}")
            print(f"     = {os.path.relpath(b, data_dir)}")
        if len(duplicates) > 10:
            print(f"     ... and {len(duplicates)-10} more")
        print("  → Consider removing duplicates; they can cause data leakage.")
    else:
        print("  ✅  No duplicates detected.")

    # ── 5. SUMMARY ────────────────────────────────────────────────────────────
    total_corrupt = sum(len(v) for v in corrupt.values())
    total_dupes   = len(duplicates)
    print(f"\n{'═'*65}")
    print("  SUMMARY")
    print(f"{'═'*65}")
    print(f"  Classes        : {len(classes)}")
    print(f"  Valid images   : {total}")
    print(f"  Corrupt files  : {total_corrupt}")
    print(f"  Duplicates     : {total_dupes}")

    if total_corrupt == 0 and total_dupes == 0:
        print("\n  ✅  Dataset looks clean. Ready to train!")
    else:
        print("\n  ⚠️   Fix the issues above, then run train.py")

    print("═" * 65 + "\n")

    return {
        "classes":        classes,
        "counts":         counts,
        "total":          total,
        "corrupt":        {k: v for k, v in corrupt.items() if v},
        "too_small":      {k: v for k, v in too_small.items() if v},
        "duplicates":     duplicates,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Validate Apple Disease Dataset")
    parser.add_argument("--data", required=True,
                        help="Path to dataset root folder (class subdirectories inside)")
    args = parser.parse_args()
    audit(args.data)
