#!/bin/bash
# Not needed for a fresh run (use run_table3_qwen25_multigpu.sh): this restarted the jobs that run had not finished.
# Restart of the Qwen2.5-VL-7B Table 3 runs on the faster code (generation cache on; same scores): the 2 legacy and 8
# fixed runs that had not finished under run_table3_qwen25_multigpu.sh, plus a rerun of the finished legacy mouse run
# into its own folder to check the fast code against the slow one on all images. Jobs are dealt round-robin to $GPUS,
# $PER_GPU at once per GPU. Logs: logs/qwen25_<mode>_<object>.txt (check: logs/qwen25_fastcheck_mouse.txt).
# Usage (inside tmux): GPUS="0 1 2" PER_GPU=2 bash run_table3_qwen25_resume.sh
cd "$(dirname "$0")"
source ~/anaconda3/etc/profile.d/conda.sh
conda activate py10-vlm-bw
umask 000
read -r -a GPU_LIST <<< "${GPUS:-0 1 2}"
PER_GPU=${PER_GPU:-2}
mkdir -p logs
LEGACY_DIR=results_qwen25_7B_img_categories_v2_noanswerable
FIXED_DIR=results_qwen25_7B_img_categories_v2_fixed_noanswerable
CHECK_DIR=results_qwen25_7B_img_categories_v2_noanswerable_fastcheck

JOBS=("fastcheck|mouse" "legacy|red spatula" "legacy|wooden spoon")  # mode|object
for obj in "dino toy" "dumbbell" "keyboard" "milk carton" "mouse" "puzzle toy" "red spatula" "wooden spoon"; do
  JOBS+=("fixed|$obj")
done

run_gpu() {  # run every job assigned to GPU $1, $PER_GPU at a time
  local gpu=$1; shift
  for job in "$@"; do
    while [ "$(jobs -rp | wc -l)" -ge "$PER_GPU" ]; do wait -n; done
    local mode=${job%%|*} obj=${job#*|}
    local extra=()
    case $mode in
      legacy) extra=(--legacy all) ;;
      fastcheck) extra=(--legacy all --out_dir "$CHECK_DIR") ;;
    esac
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
for d in $LEGACY_DIR $FIXED_DIR; do
  echo "== $d"
  python vizwiz_process_statistics.py "$d/all_meta_categories_vqa_results_fixed_object*.json" | grep "mean:"
done
