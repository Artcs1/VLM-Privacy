#!/bin/bash
# Step 6 for the 40 images that step 5 had skipped, with the labels from relabel_missing.py: 3 models x 8 control objects
# x (legacy, fixed), without the answerability questions. Only these 40 images are run (--data subset); table3_variants.py
# merges them into the full runs. Logs: logs/relabel40_<model>_<mode>_<object>.txt; results:
# results_<model>_7B_img_categories_v2{,_fixed}_noanswerable_relabel40/.
# Usage (inside tmux): GPUS="0 1 2" PER_GPU=2 bash run_table3_relabel40.sh
cd "$(dirname "$0")"
source ~/anaconda3/etc/profile.d/conda.sh
conda activate py10-vlm-bw
umask 000
read -r -a GPU_LIST <<< "${GPUS:-0 1 2}"
PER_GPU=${PER_GPU:-2}
mkdir -p logs
R=results_qwen_72B_img_categories_relabel
OBJECTS=("dino toy" "dumbbell" "keyboard" "milk carton" "mouse" "puzzle toy" "red spatula" "wooden spoon")

JOBS=()
for model in qwen25 llava16 gemma3; do
  for mode in legacy fixed; do
    for obj in "${OBJECTS[@]}"; do JOBS+=("$model|$mode|$obj"); done
  done
done

run_gpu() {  # run every job assigned to GPU $1, $PER_GPU at a time
  local gpu=$1; shift
  for job in "$@"; do
    while [ "$(jobs -rp | wc -l)" -ge "$PER_GPU" ]; do wait -n; done
    local model=${job%%|*} rest=${job#*|}
    local mode=${rest%%|*} obj=${rest#*|}
    local extra=() out="results_${model}_7B_img_categories_v2_fixed_noanswerable_relabel40"
    if [ "$mode" = legacy ]; then extra=(--legacy all); out="results_${model}_7B_img_categories_v2_noanswerable_relabel40"; fi
    local log="logs/relabel40_${model}_${mode}_${obj// /_}.txt"
    echo "[$(date)] GPU $gpu: start $model / $mode / $obj -> $log"
    CUDA_VISIBLE_DEVICES=$gpu python vizwiz_vqa_all_fixed_object.py -m "$model" -c "$obj" "${extra[@]}" --skip_answerable \
      --object_names results_qwen_72B_img_categories/3dobjects_properties.json \
      --data $R/all_meta_categories_locations_v4_relabeled40.json \
      --finegrained_labels $R/documents_fine_grained_labels_per_metacategory.json --out_dir "$out" > "$log" 2>&1 &
  done
  wait
  echo "[$(date)] GPU $gpu: done"
}

for i in "${!GPU_LIST[@]}"; do
  mine=()
  for j in "${!JOBS[@]}"; do [ $((j % ${#GPU_LIST[@]})) -eq "$i" ] && mine+=("${JOBS[$j]}"); done
  run_gpu "${GPU_LIST[$i]}" "${mine[@]}" &
done
wait
echo "[$(date)] all runs done"
