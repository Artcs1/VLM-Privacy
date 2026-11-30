"""Rebuild results_qwen_72B{,_creditcards}_augmented/ from the step-1 detection files without running any model.

vizwiz_priv_ann.py writes each detection twice: as is, and with 'original_detailed_data' (text boxes mapped back to the
original image, see utils.augment_detections). This recomputes the second from the first, so the evaluation can run
when only the detection folders were kept. Images are read from config.py's data_path (by file name).

Usage: python rebuild_augmented.py [--src_root DIR] [--out_root DIR] [--compare DIR]
  --compare: folder of original augmented files to check the rebuilt ones against.
"""
import argparse
import glob
import json
import os

import numpy as np
from tqdm import tqdm

from config import cfg
from utils import augment_detections


def max_abs_diff(a, b):
    """Largest coordinate difference between two polygon lists; inf if their shapes differ."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(np.abs(a - b).max()) if a.shape == b.shape and a.size else (0.0 if a.shape == b.shape else float("inf"))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--src_root", default=".", help="folder holding results_qwen_72B/ and results_qwen_72B_creditcards/")
    parser.add_argument("--out_root", default=".", help="where the *_augmented folders are written")
    parser.add_argument("--compare", default=None, help="original results_qwen_72B_augmented/ to check against")
    args = parser.parse_args()

    for folder in ["results_qwen_72B", "results_qwen_72B_creditcards"]:
        out_dir = os.path.join(args.out_root, f"{folder}_augmented")
        os.makedirs(out_dir, exist_ok=True)
        files = sorted(glob.glob(os.path.join(args.src_root, folder, "*.json")))
        for f in tqdm(files, desc=folder):
            with open(f) as fp:
                data = json.load(fp)
            image_path = os.path.join(cfg["data_path"], os.path.basename(data["image_path"]))
            data = augment_detections(data, image_path)
            with open(os.path.join(out_dir, os.path.basename(f)), "w") as fp:
                json.dump(data, fp, indent=4)
        print(f"{out_dir}: {len(files)} files")

    if args.compare:
        worst, texts_differ, n = 0.0, 0, 0
        for ref in sorted(glob.glob(os.path.join(args.compare, "*.json"))):
            mine = os.path.join(args.out_root, "results_qwen_72B_augmented", os.path.basename(ref))
            if not os.path.exists(mine):
                continue
            with open(ref) as fp:
                r = json.load(fp)["original_detailed_data"][0]
            with open(mine) as fp:
                m = json.load(fp)["original_detailed_data"][0]
            n += 1
            texts_differ += r["data_vlm"][1] != m["data_vlm"][1] or r["data_ocr"][1] != m["data_ocr"][1]
            worst = max(worst, max_abs_diff(r["data_vlm"][0], m["data_vlm"][0]), max_abs_diff(r["data_ocr"][0], m["data_ocr"][0]))
        print(f"compared {n} files with {args.compare}: text lists differ in {texts_differ}, largest polygon difference {worst:.6f} px")


if __name__ == "__main__":
    main()
