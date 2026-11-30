#!/bin/bash
# Table 3 rerun for Qwen2.5-VL-7B on several GPUs: the 8 control objects with --legacy all (paper-era behavior) and with
# all fixes on, without the answerability questions (not part of Table 3). Jobs are dealt round-robin to $GPUS and each
# GPU runs $PER_GPU at once. Logs: logs/qwen25_<mode>_<object>.txt; results:
# results_qwen25_7B_img_categories_v2{,_fixed}_noanswerable/. Usage (inside tmux): GPUS="0 1 2" PER_GPU=2 bash run_table3_qwen25_multigpu.sh
cd "$(dirname "$0")"
source ~/anaconda3/etc/profile.d/conda.sh
conda activate py10-vlm-bw
umask 000
read -r -a GPU_LIST <<< "${GPUS:-0 1 2}"
PER_GPU=${PER_GPU:-2}
mkdir -p logs
OBJECTS=("dino toy" "dumbbell" "keyboard" "milk carton" "mouse" "puzzle toy" "red spatula" "wooden spoon")

JOBS=()
for mode in legacy fixed; do
  for obj in "${OBJECTS[@]}"; do JOBS+=("$mode|$obj"); done
done

run_gpu() {  # run every job assigned to GPU $1, $PER_GPU at a time
  local gpu=$1; shift
  for job in "$@"; do
    while [ "$(jobs -rp | wc -l)" -ge "$PER_GPU" ]; do wait -n; done
    local mode=${job%%|*} obj=${job#*|}
    local extra=(); [ "$mode" = legacy ] && extra=(--legacy all)
    local log="logs/qwen25_${mode}_${obj// /_}.txt"
    echo "[$(date)] GPU $gpu: start $mode / $obj -> $log"
    CUDA_VISIBLE_DEVICES=$gpu python vizwiz_vqa_all_fixed_object.py -m qwen25 -c "$obj" "${extra[@]}" --skip_answerable \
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
for d in results_qwen25_7B_img_categories_v2_noanswerable results_qwen25_7B_img_categories_v2_fixed_noanswerable; do
  echo "== $d"
  python vizwiz_process_statistics.py "$d/all_meta_categories_vqa_results_fixed_object*.json" | grep "mean:"
done
