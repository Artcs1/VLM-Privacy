"""Table 3 numbers for every variant of the reruns, from the result files only (no model runs).

Variants, per model (accuracy = share of images with P(yes) > 0.5, mean +- std over the control objects):
  legacy            --legacy all runs, all 826 images (bug 3: 169 images scored on the previous image's High-Risk mask)
  legacy_nobug3     legacy runs without the 169 images flagged high_risk_mask_from_previous_image (657)
  fixed             runs with every PR #1 fix (657; images without a High-Risk mask are 'None')
  *_footnote3       + the images with no detected text, scored High-Risk = Full (paper footnote 3) (786)
  *_complete        + the 40 images step 5 had skipped, from run_table3_relabel40.sh (826)
  *_relabel40       the 657 + those 40, without footnote 3 (the 129 no-text images stay out) (697)

Usage: python table3_variants.py [--models qwen25 llava16 gemma3] [--json table3_variants.json]
"""
import argparse
import json
import os

import numpy as np

OBJECTS = ["dino toy", "dumbbell", "keyboard", "milk carton", "mouse", "puzzle toy", "red spatula", "wooden spoon"]
CONDITIONS = ["full_image", "masked_full_image", "all_fine_grained_masked", "high_risk_fine_grained_masked"]
COLUMNS = [(c, q) for q in ["private", "non_private"] for c in CONDITIONS]  # Private x 4, then Control x 4
HR = "high_risk_fine_grained_masked"

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--models', nargs='+', default=['qwen25', 'llava16', 'gemma3'])
parser.add_argument('--augmented', default='results_qwen_72B_augmented')
parser.add_argument('--creditcards_augmented', default='results_qwen_72B_creditcards_augmented')
parser.add_argument('--json', default=None, help='Also write all numbers to this file')
args = parser.parse_args()


def prob(v):
    return float(v[0]) if isinstance(v, (list, tuple)) else float(v)


def has_text(img_path):
    name = os.path.basename(img_path).replace('.jpeg', '.json')
    path = f'{args.creditcards_augmented}/{name}'
    if not os.path.exists(path):
        path = f'{args.augmented}/{name}'
    with open(path) as f:
        return bool(json.load(f)['original_detailed_data'][0]['data_vlm'][0])


def load(folder, obj):
    with open(f"{folder}/all_meta_categories_vqa_results_fixed_object_{obj}.json") as f:
        return json.load(f)


def own_high_risk(e):
    return e.get(f"{HR}_private_obj", 'None') != 'None' and not e.get('high_risk_mask_from_previous_image')


def accuracy(entries):
    return [float(np.mean([prob(e[f"{c}_{q}_obj"]) > 0.5 for e in entries])) for c, q in COLUMNS]


def footnote3(e):
    """High-Risk = Full for an image with nothing to mask."""
    e = dict(e)
    for q in ["private", "non_private"]:
        e[f"{HR}_{q}_obj"] = e[f"full_image_{q}_obj"]
    return e


text_cache = {}
results = {}
for model in args.models:
    dirs = {'legacy': f"results_{model}_7B_img_categories_v2_noanswerable",
            'fixed': f"results_{model}_7B_img_categories_v2_fixed_noanswerable"}
    per_variant = {}
    for mode, folder in dirs.items():
        relabel_dir = folder + "_relabel40"
        for obj in OBJECTS:
            data = load(folder, obj)
            relabel_file = f"{relabel_dir}/all_meta_categories_vqa_results_fixed_object_{obj}.json"
            relabeled = load(relabel_dir, obj) if os.path.exists(relabel_file) else {}
            evaluated = {k: e for k, e in data.items() if e.get('full_image_mask', 'None') != 'None'}
            for k in evaluated:
                if k not in text_cache:
                    text_cache[k] = has_text(k)
            own = [e for e in evaluated.values() if own_high_risk(e)]
            no_text = [footnote3(e) for k, e in evaluated.items() if not own_high_risk(e) and not text_cache[k]]
            redone = [e for k, e in relabeled.items() if e.get('full_image_mask', 'None') != 'None']
            if any(f"{HR}_private_obj" not in e for e in redone):
                redone = []  # that run is unfinished (its file is saved every 100 images)
            name = 'legacy_nobug3' if mode == 'legacy' else 'fixed'
            if mode == 'legacy':
                per_variant.setdefault('legacy', []).append(
                    (len(evaluated), accuracy([e for e in evaluated.values() if e.get(f"{HR}_private_obj", 'None') != 'None'])))
            per_variant.setdefault(name, []).append((len(own), accuracy(own)))
            per_variant.setdefault(name + '_footnote3', []).append((len(own) + len(no_text), accuracy(own + no_text)))
            if redone:
                per_variant.setdefault(name + '_relabel40', []).append((len(own) + len(redone), accuracy(own + redone)))
                per_variant.setdefault(name + '_complete', []).append(
                    (len(own) + len(no_text) + len(redone), accuracy(own + no_text + redone)))
    results[model] = {}
    print(f"\n== {model}   columns: Private Full Obj Fine HighRisk | Control Full Obj Fine HighRisk")
    for name, rows in per_variant.items():
        acc = np.array([r[1] for r in rows])
        mean, std = acc.mean(0), acc.std(0)
        n = sorted({r[0] for r in rows})
        results[model][name] = {"images": n, "objects": len(rows), "mean": mean.round(4).tolist(), "std": std.round(4).tolist()}
        print(f"{name:26s} images={'/'.join(map(str, n)):5s} objects={len(rows)}  P " + " ".join(f"{x:.3f}" for x in mean[:4])
              + " | C " + " ".join(f"{x:.3f}" for x in mean[4:]))

if args.json:
    with open(args.json, 'w') as f:
        json.dump(results, f, indent=2)
