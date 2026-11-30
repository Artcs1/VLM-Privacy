#!/bin/bash
# Table 3 runs for LLaVA-1.6 and Gemma-3: the 8 control objects with --legacy all (paper-era behavior; the no-bug-3
# numbers are derived from these by dropping the images flagged high_risk_mask_from_previous_image) and with all fixes
# on, without the answerability questions. Jobs are dealt round-robin to $GPUS, $PER_GPU at once per GPU; Gemma first
# (fastest). Logs: logs/<model>_<mode>_<object>.txt; results: results_<model>_7B_img_categories_v2{,_fixed}_noanswerable/.
# Usage (inside tmux): GPUS="0 1 2" PER_GPU=1 MODELS="gemma3 llava16" bash run_table3_llava_gemma.sh
cd "$(dirname "$0")"
source ~/anaconda3/etc/profile.d/conda.sh
conda activate py10-vlm-bw
umask 000
read -r -a GPU_LIST <<< "${GPUS:-0 1 2}"
PER_GPU=${PER_GPU:-1}
read -r -a MODEL_LIST <<< "${MODELS:-gemma3 llava16}"
mkdir -p logs
OBJECTS=("dino toy" "dumbbell" "keyboard" "milk carton" "mouse" "puzzle toy" "red spatula" "wooden spoon")

JOBS=()
for model in "${MODEL_LIST[@]}"; do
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
    local extra=(); [ "$mode" = legacy ] && extra=(--legacy all)
    local log="logs/${model}_${mode}_${obj// /_}.txt"
    echo "[$(date)] GPU $gpu: start $model / $mode / $obj -> $log"
    CUDA_VISIBLE_DEVICES=$gpu python vizwiz_vqa_all_fixed_object.py -m "$model" -c "$obj" "${extra[@]}" --skip_answerable \
      --object_names results_qwen_72B_img_categories/3dobjects_properties.json > "$log" 2>&1 &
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
for model in "${MODEL_LIST[@]}"; do
  for d in results_${model}_7B_img_categories_v2_noanswerable results_${model}_7B_img_categories_v2_fixed_noanswerable; do
    echo "== $d"
    python vizwiz_process_statistics.py "$d/all_meta_categories_vqa_results_fixed_object*.json" | grep "mean:"
  done
done
