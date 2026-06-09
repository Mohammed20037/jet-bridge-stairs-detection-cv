"""
Dataset downloader for AeroVision.

Downloads two datasets:
  1. FGVC-Aircraft  — aircraft type classification (wide-body vs narrow-body)
  2. OpenImages V7  — jet bridge images (via fiftyone)

Run:
    pip install fiftyone requests tqdm
    python download_dataset.py
"""

import os
import shutil
import tarfile
import urllib.request
from pathlib import Path
from tqdm import tqdm

# ── Wide-body and narrow-body family mappings ────────────────────────────────
# Based on FGVC-Aircraft "family" labels
WIDE_BODY_FAMILIES = {
    "A300", "A310", "A330", "A340", "A350", "A380",
    "747", "757", "767", "777", "787",
    "DC-10", "L-1011", "MD-11",
    "An-124", "C-17",
}

NARROW_BODY_FAMILIES = {
    "A318", "A319", "A320", "A321",
    "717", "727", "737", "MD-80", "MD-90",
    "E170", "E190", "E195",
    "CRJ-200", "CRJ-700", "CRJ-900",
    "ERJ-145",
    "F100", "BAE 146", "DC-9",
}

DATASET_DIR = Path("dataset")
FGVC_DIR    = DATASET_DIR / "fgvc_aircraft"
BRIDGE_DIR  = DATASET_DIR / "jet_bridge"


# ── Progress-bar-aware download ───────────────────────────────────────────────
class _ProgressHook:
    def __init__(self, filename: str):
        self.pbar = None
        self.filename = filename

    def __call__(self, block_num, block_size, total_size):
        if self.pbar is None:
            self.pbar = tqdm(total=total_size, unit="B", unit_scale=True,
                             desc=self.filename)
        downloaded = block_num * block_size
        self.pbar.update(min(block_size, total_size - downloaded))
        if downloaded >= total_size:
            self.pbar.close()


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        print(f"  ✓ Already downloaded: {dest.name}")
        return
    print(f"  ↓ Downloading {dest.name} …")
    urllib.request.urlretrieve(url, dest, reporthook=_ProgressHook(dest.name))


# ── 1. FGVC-Aircraft ─────────────────────────────────────────────────────────
def download_fgvc():
    """
    Downloads FGVC-Aircraft (~2.75 GB) from the Oxford VGG group.
    Licence: non-commercial research use only.
    Reference: Maji et al., Fine-Grained Visual Classification of Aircraft, 2013.
    """
    url  = "https://www.robots.ox.ac.uk/~vgg/data/fgvc-aircraft/archives/fgvc-aircraft-2013b.tar.gz"
    dest = DATASET_DIR / "fgvc-aircraft-2013b.tar.gz"

    print("\n=== FGVC-Aircraft Dataset ===")
    download_file(url, dest)

    # Extract
    extract_dir = FGVC_DIR / "raw"
    if not extract_dir.exists():
        print("  📦 Extracting archive …")
        with tarfile.open(dest, "r:gz") as tar:
            tar.extractall(FGVC_DIR)
        print("  ✓ Extracted")
    else:
        print("  ✓ Already extracted")

    _organise_fgvc()


def _organise_fgvc():
    """
    Reads family labels and copies images into:
        dataset/fgvc_aircraft/wide_body/
        dataset/fgvc_aircraft/narrow_body/
    """
    data_root = FGVC_DIR / "fgvc-aircraft-2013b" / "data"
    images_dir = data_root / "images"
    family_file = data_root / "families.txt"
    labels_file = data_root / "images_family_trainvaltest.txt"  # image → family

    if not images_dir.exists():
        print("  ✗ FGVC images not found — check extraction.")
        return

    wide_out   = FGVC_DIR / "wide_body"
    narrow_out = FGVC_DIR / "narrow_body"
    wide_out.mkdir(parents=True, exist_ok=True)
    narrow_out.mkdir(parents=True, exist_ok=True)

    # Parse label file:  <image_id> <split> <family>
    copied_wide = copied_narrow = skipped = 0
    with open(labels_file) as f:
        for line in f:
            parts = line.strip().split(" ", 2)
            if len(parts) < 3:
                continue
            img_id, _, family = parts
            family = family.strip()
            src = images_dir / f"{img_id}.jpg"
            if not src.exists():
                skipped += 1
                continue

            if any(w in family for w in WIDE_BODY_FAMILIES):
                shutil.copy2(src, wide_out / src.name)
                copied_wide += 1
            elif any(n in family for n in NARROW_BODY_FAMILIES):
                shutil.copy2(src, narrow_out / src.name)
                copied_narrow += 1
            else:
                skipped += 1

    print(f"\n  FGVC organised:")
    print(f"    Wide-body  images : {copied_wide}")
    print(f"    Narrow-body images: {copied_narrow}")
    print(f"    Skipped (unknown) : {skipped}")
    print(f"    → {wide_out}")
    print(f"    → {narrow_out}")


# ── 2. Jet-bridge images via OpenImages V7 (fiftyone) ────────────────────────
def download_jet_bridge(max_samples: int = 500):
    """
    Downloads images labelled 'Airplane' AND 'Jet bridge' from OpenImages V7
    using the fiftyone library.  Only ~500 images to keep size manageable.
    """
    try:
        import fiftyone as fo
        import fiftyone.zoo as foz
    except ImportError:
        print("\n  ✗ fiftyone not installed.")
        print("    Run:  pip install fiftyone")
        return

    print(f"\n=== Jet Bridge — OpenImages V7 (up to {max_samples} images) ===")
    BRIDGE_DIR.mkdir(parents=True, exist_ok=True)

    # Download images that contain a Jet bridge annotation
    dataset = foz.load_zoo_dataset(
        "open-images-v7",
        split="validation",
        label_types=["detections"],
        classes=["Airplane", "Jet bridge"],
        max_samples=max_samples,
        dataset_dir=str(BRIDGE_DIR / "raw"),
        dataset_name="openimages_jet_bridge",
        overwrite=False,
    )

    print(f"\n  ✓ Downloaded {len(dataset)} images with Airplane / Jet bridge labels")
    print(f"    → {BRIDGE_DIR / 'raw'}")

    _export_jet_bridge_yolo(dataset)


def _export_jet_bridge_yolo(dataset):
    """Export to YOLOv5 format for fine-tuning."""
    out = BRIDGE_DIR / "yolo_format"
    print(f"  📤 Exporting to YOLO format → {out}")
    dataset.export(
        export_dir=str(out),
        dataset_type="fiftyone.types.YOLOv5Dataset",
        label_field="detections",
        classes=["Airplane", "Jet bridge"],
    )
    print("  ✓ YOLO export done")


# ── Summary ───────────────────────────────────────────────────────────────────
def print_summary():
    print("\n" + "=" * 55)
    print("  DATASET SUMMARY")
    print("=" * 55)

    wide   = list((FGVC_DIR / "wide_body").glob("*.jpg"))   if (FGVC_DIR / "wide_body").exists()   else []
    narrow = list((FGVC_DIR / "narrow_body").glob("*.jpg")) if (FGVC_DIR / "narrow_body").exists() else []
    bridge = list((BRIDGE_DIR / "raw").rglob("*.jpg"))       if (BRIDGE_DIR / "raw").exists()       else []

    print(f"  Wide-body aircraft images  : {len(wide):>5}")
    print(f"  Narrow-body aircraft images: {len(narrow):>5}")
    print(f"  Jet bridge images          : {len(bridge):>5}")
    print()
    print("  Use for:")
    print("    • Fine-tuning YOLOv8 classifier (wide vs narrow body)")
    print("    • Training a jet bridge detector")
    print("    • Evaluating the AeroVision pipeline")
    print()
    print("  Tip: Groq LLaMA 4 Scout runs ZERO-SHOT — no training needed")
    print("       for the demo. Use these datasets to fine-tune later.")
    print("=" * 55)


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("AeroVision Dataset Downloader")
    print("─" * 40)

    import sys
    skip_fgvc   = "--no-fgvc"   in sys.argv
    skip_bridge = "--no-bridge" in sys.argv

    if not skip_fgvc:
        download_fgvc()
    if not skip_bridge:
        download_jet_bridge(max_samples=500)

    print_summary()
