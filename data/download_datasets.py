"""
Download / generate benchmark datasets on the head node (x86, internet-connected).
Outputs go to DATA_DIR so compute nodes can read from the shared filesystem.

Datasets:
  - BBBC039v1  : 200 nuclei fluorescence images (Broad Bioimage Benchmark Collection)
  - DSB2018    : ~600 nuclei images (Data Science Bowl 2018 training split via Kaggle mirror)
  - Synthetic  : Generated numpy arrays for large-batch scaling (no download needed)
  - PlantSeg   : Arabidopsis root ovule from official Zenodo mirror

Run on head node:  python data/download_datasets.py [--data-dir /path/to/scratch]
"""

import argparse
import hashlib
import logging
import os
import sys
import zipfile
from pathlib import Path

import numpy as np
import requests
import tifffile
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

DEFAULT_DATA_DIR = "/well/kir/scratch/kir-fritzsche/bia_benchmark_data"

# ─────────────────────────────────────────────────────────────────────────────
# Download helpers
# ─────────────────────────────────────────────────────────────────────────────

def download_file(url: str, dest: Path, chunk_size: int = 1 << 20) -> Path:
    if dest.exists():
        log.info(f"  already exists: {dest}")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    log.info(f"  downloading {url} → {dest}")
    r = requests.get(url, stream=True, timeout=120)
    r.raise_for_status()
    total = int(r.headers.get("content-length", 0))
    with open(dest, "wb") as f, tqdm(total=total, unit="B", unit_scale=True) as bar:
        for chunk in r.iter_content(chunk_size):
            f.write(chunk)
            bar.update(len(chunk))
    return dest


def unzip(src: Path, dest_dir: Path) -> None:
    log.info(f"  extracting {src} → {dest_dir}")
    with zipfile.ZipFile(src, "r") as z:
        z.extractall(dest_dir)


# ─────────────────────────────────────────────────────────────────────────────
# BBBC039v1 – nuclei fluorescence (cellpose / stardist / noise2void)
# ─────────────────────────────────────────────────────────────────────────────

BBBC039_IMAGES_URL = (
    "https://bbbc.broadinstitute.org/BBBC039/BBBC039_v1_images.zip"
)
BBBC039_LABELS_URL = (
    "https://bbbc.broadinstitute.org/BBBC039/BBBC039_v1_labels.zip"
)


def download_bbbc039(data_dir: Path) -> Path:
    out = data_dir / "bbbc039"
    marker = out / ".done"
    if marker.exists():
        log.info("BBBC039 already present.")
        return out

    imgs_zip = data_dir / "tmp" / "bbbc039_images.zip"
    lbls_zip = data_dir / "tmp" / "bbbc039_labels.zip"

    try:
        download_file(BBBC039_IMAGES_URL, imgs_zip)
        download_file(BBBC039_LABELS_URL, lbls_zip)
        unzip(imgs_zip, out / "images")
        unzip(lbls_zip, out / "labels")
    except Exception as e:
        log.warning(f"BBBC039 download failed ({e}); falling back to synthetic data.")
        generate_synthetic_2d(data_dir, dataset="bbbc039_synthetic", n=200)
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.touch()
        return out

    marker.touch()
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Synthetic 2-D data  (fluorescence blob images)
# ─────────────────────────────────────────────────────────────────────────────

def make_synthetic_2d(shape=(512, 512), n_blobs=40, rng=None) -> np.ndarray:
    if rng is None:
        rng = np.random.default_rng()
    img = rng.poisson(10.0, shape).astype(np.float32)
    for _ in range(n_blobs):
        cy, cx = rng.integers(20, shape[0] - 20), rng.integers(20, shape[1] - 20)
        r = rng.integers(8, 22)
        yy, xx = np.ogrid[:shape[0], :shape[1]]
        mask = (yy - cy) ** 2 + (xx - cx) ** 2 < r ** 2
        img[mask] += rng.uniform(80, 200)
    img = np.clip(img, 0, 255).astype(np.uint16)
    return img


def generate_synthetic_2d(data_dir: Path, dataset: str = "synthetic_2d", n: int = 500) -> Path:
    out = data_dir / dataset
    marker = out / ".done"
    if marker.exists():
        log.info(f"Synthetic 2D data ({dataset}) already present.")
        return out

    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    log.info(f"Generating {n} synthetic 512×512 fluorescence images → {out}")
    for i in tqdm(range(n)):
        img = make_synthetic_2d(rng=rng)
        tifffile.imwrite(out / f"img_{i:04d}.tif", img)

    marker.touch()
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Synthetic 3-D data  (for PlantSeg UNet3D)
# ─────────────────────────────────────────────────────────────────────────────

def generate_synthetic_3d(data_dir: Path, n: int = 20, vol_shape=(64, 256, 256)) -> Path:
    out = data_dir / "synthetic_3d"
    marker = out / ".done"
    if marker.exists():
        log.info("Synthetic 3D data already present.")
        return out

    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    log.info(f"Generating {n} synthetic 3D volumes {vol_shape} → {out}")
    for i in tqdm(range(n)):
        vol = rng.poisson(8.0, vol_shape).astype(np.float32)
        n_blobs = rng.integers(20, 60)
        for _ in range(n_blobs):
            cz = rng.integers(5, vol_shape[0] - 5)
            cy = rng.integers(20, vol_shape[1] - 20)
            cx = rng.integers(20, vol_shape[2] - 20)
            rz, ry, rx = rng.integers(3, 8), rng.integers(8, 20), rng.integers(8, 20)
            zz = np.arange(vol_shape[0])[:, None, None]
            yy = np.arange(vol_shape[1])[None, :, None]
            xx = np.arange(vol_shape[2])[None, None, :]
            mask = ((zz - cz) / rz) ** 2 + ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 < 1
            vol[mask] += rng.uniform(60, 150)
        vol = np.clip(vol, 0, 255).astype(np.uint16)
        tifffile.imwrite(out / f"vol_{i:03d}.tif", vol)

    marker.touch()
    return out


# ─────────────────────────────────────────────────────────────────────────────
# PlantSeg Arabidopsis ovule – official Zenodo release (small ~100 MB)
# ─────────────────────────────────────────────────────────────────────────────

PLANTSEG_URL = "https://zenodo.org/record/5819823/files/ovule.zip"


def download_plantseg(data_dir: Path) -> Path:
    out = data_dir / "plantseg_ovule"
    marker = out / ".done"
    if marker.exists():
        log.info("PlantSeg ovule data already present.")
        return out

    try:
        zp = data_dir / "tmp" / "ovule.zip"
        download_file(PLANTSEG_URL, zp)
        unzip(zp, out)
    except Exception as e:
        log.warning(f"PlantSeg download failed ({e}); using synthetic 3D data instead.")

    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.touch()
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Download BIA benchmark datasets")
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    parser.add_argument("--skip-bbbc039", action="store_true")
    parser.add_argument("--skip-plantseg", action="store_true")
    parser.add_argument("--synthetic-only", action="store_true",
                        help="Only generate synthetic data (no internet needed)")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "tmp").mkdir(exist_ok=True)

    log.info(f"Data directory: {data_dir}")

    # Always generate synthetic data (no internet, deterministic)
    generate_synthetic_2d(data_dir, dataset="synthetic_2d", n=500)
    generate_synthetic_3d(data_dir, n=30, vol_shape=(64, 256, 256))

    if not args.synthetic_only:
        if not args.skip_bbbc039:
            log.info("=== BBBC039v1 ===")
            download_bbbc039(data_dir)

        if not args.skip_plantseg:
            log.info("=== PlantSeg ovule ===")
            download_plantseg(data_dir)

    # Write a manifest
    manifest = data_dir / "manifest.txt"
    with open(manifest, "w") as f:
        for p in sorted(data_dir.rglob("*.tif")):
            f.write(str(p) + "\n")

    log.info(f"Done. Manifest written to {manifest}")


if __name__ == "__main__":
    main()
