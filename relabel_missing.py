"""Step 5 again, only for the images it skipped: images with a full-object mask and detected text that have no entry in
documents_fine_grained_labels_per_metacategory.json (the old run failed them silently: 32 "pregnancy test" images hit
the misspelled key "preganancy test" in label2item_list.json at the time; the rest have a meta-category with no PII list).
Labels each text exactly as vizwiz_priv_ann_metalabel.py does. Categories without a PII list (phone, ticket, sentence
answers) fall back to the generic list of guided_labeling_per_match, and are marked "fallback" in the output.

Writes a NEW labels file (original entries + the new ones) and never touches results_qwen_72B_img_categories/:
  VLM_MODE=remote python relabel_missing.py --out_dir results_qwen_72B_img_categories_relabel
"""
import os
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
import argparse
import json

from tqdm import tqdm
from transformers import AutoProcessor

from agents.load_llm import load_qwen72b
from agents.qwen import QWEN_VLM
from config import cfg

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--data', default='results_qwen_72B_img_categories/all_meta_categories_locations_v4.json')
parser.add_argument('--labels', default='results_qwen_72B_img_categories/documents_fine_grained_labels_per_metacategory.json')
parser.add_argument('--meta', default='results_qwen_72B_img_categories/all_meta_categories.json')
parser.add_argument('--augmented', default='results_qwen_72B_augmented', help='Detections (texts) per image')
parser.add_argument('--creditcards_augmented', default='results_qwen_72B_creditcards_augmented')
parser.add_argument('--out_dir', default='results_qwen_72B_img_categories_relabel')
parser.add_argument('--dry_run', action='store_true', help='Only list the images that would be relabeled')
args = parser.parse_args()

with open(args.data) as f:
    data = json.load(f)
with open(args.labels) as f:
    labels = json.load(f)
with open(args.meta) as f:
    meta = json.load(f)


def texts_of(img_path):
    name = os.path.basename(img_path).replace('.jpeg', '.json')
    if os.path.exists(f'{args.creditcards_augmented}/{name}'):
        return None  # credit cards have their own labels file; none are missing among the evaluated images
    with open(f'{args.augmented}/{name}') as f:
        return json.load(f)['original_detailed_data'][0]['data_vlm'][1]


todo = []
for img_path, anns in data.items():
    if anns.get('full_image_mask', 'None') == 'None' or img_path in labels:
        continue
    texts = texts_of(img_path)
    if texts:
        todo.append((img_path, texts))
print(f"{len(todo)} images with text and no labels")
if args.dry_run:
    for img_path, texts in todo:
        print(os.path.basename(img_path), repr(meta[img_path][:60]), len(texts), 'texts')
    raise SystemExit

processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-72B-Instruct")
qwen = QWEN_VLM(load_qwen72b(), processor)

os.makedirs(args.out_dir, exist_ok=True)
new_entries, report = {}, []
for img_path, texts in tqdm(todo):
    local_image = os.path.join(cfg['data_path'], os.path.basename(img_path))
    category = meta[img_path]
    try:
        qwen.canonical_metacategory(category)
        fallback = False
    except KeyError:
        fallback = True
    finegrained = {}
    for text in texts:
        if fallback:
            finegrained[text] = qwen.guided_labeling_per_match(local_image, text)
        else:
            finegrained[text] = qwen.guided_labeling_per_match_per_metacategory(local_image, text, category)
    new_entries[img_path] = {"image_category": category, "finegrained_labels": finegrained}
    report.append({"image": img_path, "image_category": category, "fallback": fallback, "labels": finegrained})

merged = dict(labels)
merged.update(new_entries)
with open(f'{args.out_dir}/documents_fine_grained_labels_per_metacategory.json', 'w') as f:
    json.dump(merged, f, indent=4)
with open(f'{args.out_dir}/relabeled_images.json', 'w') as f:
    json.dump(report, f, indent=4)
print(f"wrote {len(new_entries)} new entries ({sum(r['fallback'] for r in report)} with the generic list) to {args.out_dir}/")
