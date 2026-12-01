"""
mpii_keyframes.py — convert MPII annotations into per-image keypoint files.

Usage:
    python mpii_keyframes.py --base-dir /path/to/mpii_human_pose_v1

Expects ``<base>/mpii_human_pose_v1.json`` (the common JSON export of the
MPII annotations with ``image``, ``joints``, ``joints_vis``, ``scale`` and
``center``) and writes ``<base>/keypoints/<image>.npy`` containing
``[16×2 joints, 16 visibility flags, scale, centre x, centre y]`` — the
format read by ``src/models.py: MPIIBlazePoseDataset``.

Fixes vs. the previous script:
  * The base directory was hard-coded to a Windows user folder.
  * Its MPII→BlazePose table used COCO joint names and ids 0–16, but MPII has
    16 joints with a different order (0 = right ankle …), so the table was
    wrong and index 16 overflowed.  The dataset class now lives in
    src/models.py with the correct mapping; this module re-exports it.
  * The local dataset class subclassed TensorDataset without initialising it
    and divided by the MPII scale without the 200 px factor.
  * Only images that already had a .npy file in ``processed_images`` were
    processed; this filter is now opt-in (``--only-existing``).
  * "Chunked" archiving read whole large files into memory.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import zipfile
from functools import partial
from multiprocessing import Pool, cpu_count
from pathlib import Path
from typing import Optional

import numpy as np
from tqdm import tqdm

SRC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "src")
NUM_MPII_JOINTS = 16


def MPIIBlazePoseDataset(images_dir, keypoints_dir):  # noqa: N802 - kept for backwards compatibility
    """Alias for ``models.MPIIBlazePoseDataset`` (correct MPII → BlazePose mapping)."""
    if SRC_DIR not in sys.path:
        sys.path.insert(0, SRC_DIR)
    from models import MPIIBlazePoseDataset as _Dataset

    return _Dataset(images_dir, keypoints_dir)


def load_json(json_path):
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def process_keypoints(item) -> Optional[np.ndarray]:
    """[joints (16×2), visibility (16), scale (1), centre (2)] as one flat array."""
    keypoints = item.get("joints", [])
    visibility = item.get("joints_vis", [])
    if not keypoints or not visibility:
        return None
    keypoints = np.asarray(keypoints, dtype=np.float32).reshape(-1, 2)
    visibility = np.asarray(visibility, dtype=np.float32).reshape(-1)
    if keypoints.shape[0] != NUM_MPII_JOINTS or visibility.shape[0] != NUM_MPII_JOINTS:
        return None
    scale = np.asarray([item.get("scale", 0.0)], dtype=np.float32)
    center = np.asarray(item.get("center", [0, 0]), dtype=np.float32).reshape(2)
    return np.concatenate([keypoints.flatten(), visibility, scale, center])


def process_item(item, keypoints_dir, existing_npy_files=None):
    """Save one image's keypoints; returns True when a file was written."""
    output_filename = os.path.splitext(item["image"])[0] + ".npy"
    if existing_npy_files is not None and output_filename not in existing_npy_files:
        return False
    keypoint_data = process_keypoints(item)
    if keypoint_data is None:
        return False
    np.save(os.path.join(keypoints_dir, output_filename), keypoint_data)
    return True


def create_archive(source_dir, output_path, max_retries=3, retry_delay=5):
    """Zip ``source_dir``; zipfile streams each file, so memory use stays flat."""
    source_dir, output_path = Path(source_dir), Path(output_path)
    files = [f for f in source_dir.rglob("*") if f.is_file()]
    print(f"Found {len(files)} files to archive")
    failed = []
    with zipfile.ZipFile(output_path, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as zipf:
        for file_path in tqdm(files, desc="Archiving"):
            for attempt in range(max_retries):
                try:
                    zipf.write(file_path, str(file_path.relative_to(source_dir)))
                    break
                except OSError as e:
                    if attempt < max_retries - 1:
                        time.sleep(retry_delay)
                    else:
                        print(f"\nError archiving {file_path}: {e}")
                        failed.append(str(file_path))
    if failed:
        with open(output_path.with_suffix(".failed.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(failed))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-dir", default=os.environ.get("MPII_DIR"), required=os.environ.get("MPII_DIR") is None,
                        help="MPII root folder (or set MPII_DIR)")
    parser.add_argument("--json", help="annotation JSON (default: <base>/mpii_human_pose_v1.json)")
    parser.add_argument("--only-existing", action="store_true",
                        help="only process images that already have a .npy in <base>/processed_images")
    parser.add_argument("--archive", action="store_true", help="zip the keypoints folder when done")
    args = parser.parse_args()

    base_dir = args.base_dir
    json_path = args.json or os.path.join(base_dir, "mpii_human_pose_v1.json")
    keypoints_dir = os.path.join(base_dir, "keypoints")
    os.makedirs(keypoints_dir, exist_ok=True)

    print(f"Loading {json_path}…")
    data = load_json(json_path)
    existing = None
    if args.only_existing:
        processed_dir = os.path.join(base_dir, "processed_images")
        existing = set(os.listdir(processed_dir)) if os.path.isdir(processed_dir) else set()
        print(f"Restricting to {len(existing)} files in {processed_dir}")

    worker = partial(process_item, keypoints_dir=keypoints_dir, existing_npy_files=existing)
    with Pool(max(1, cpu_count() - 1)) as pool:
        results = list(tqdm(pool.imap(worker, data, chunksize=64), total=len(data), desc="Processing keypoints"))

    processed = sum(results)
    print(f"\nSaved keypoints for {processed} images ({len(data) - processed} skipped) in {keypoints_dir}")
    if args.archive:
        archive_path = os.path.join(base_dir, "processed_data.zip")
        create_archive(keypoints_dir, archive_path)
        print(f"Archive created at: {archive_path}")


if __name__ == "__main__":
    main()
