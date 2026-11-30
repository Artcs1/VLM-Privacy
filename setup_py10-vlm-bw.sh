#!/bin/bash
# Environment + downloads for VLM-Privacy on Blackwell GPUs (RTX PRO 6000, CUDA 12.8+), where the README's
# torch 2.5.1 / vllm 0.7.3 / flash-attn 2.7.4 pins have no kernels. Same stack as py10-dspy (vllm 0.19, torch 2.10+cu128,
# transformers 4.57.6). flash-attn is skipped (the code keeps attn_implementation="flash_attention_2" commented out).
# Usage (from the repo root, inside tmux): bash setup_py10-vlm-bw.sh
set -o pipefail
umask 000
cd "$(dirname "$0")"
note() { echo "[$(date)] $*"; }
source ~/anaconda3/etc/profile.d/conda.sh

# ---- downloads that need no Python env (in the background) ----
(
  if [ ! -d BIV-Priv_Image/all_images ] || [ -z "$(ls -A BIV-Priv_Image/all_images 2>/dev/null)" ]; then
    note "downloading BIV-Priv images"; bash download_bivprig.sh > logs_setup_bivpriv.txt 2>&1 && note "BIV-Priv done: $(ls BIV-Priv_Image/all_images | wc -l) images"
  fi
  if [ ! -d e2e_server_pgnetA_infer ]; then
    note "downloading PaddleOCR PGNet"; wget -q https://paddleocr.bj.bcebos.com/dygraph_v2.0/pgnet/e2e_server_pgnetA_infer.tar \
      && tar xf e2e_server_pgnetA_infer.tar && rm e2e_server_pgnetA_infer.tar && note "PGNet done"
  fi
) &
DL=$!

# ---- environment ----
if ! conda env list | grep -q "^py10-vlm-bw "; then
  note "creating py10-vlm-bw"; conda create -y -n py10-vlm-bw python=3.10 || { note "conda create failed"; exit 1; }
fi
conda activate py10-vlm-bw
pip install vllm==0.19.0 || { note "vllm install failed"; exit 1; }
pip install transformers==4.57.6 accelerate "qwen-vl-utils[decord]" huggingface_hub
pip install paddlepaddle==3.0.0 -i https://www.paddlepaddle.org.cn/packages/stable/cpu/
# requirements.txt without its vllm==0.7.3 pin (it would pull torch 2.5.1)
grep -v "^vllm" requirements.txt | pip install -r /dev/stdin shapely opencv-python-headless sentencepiece protobuf
# paddleocr / paddlex pull huggingface_hub 2.x, which transformers 4.57 rejects; pin it back and drop the stale 2.x metadata
pip install "huggingface_hub>=0.34,<1.0"
rm -rf "$CONDA_PREFIX"/lib/python3.10/site-packages/huggingface_hub-[1-9]*.dist-info
python - <<'PY'
import torch, transformers, vllm
print("torch", torch.__version__, "cuda", torch.version.cuda, "gpus", torch.cuda.device_count(), torch.cuda.get_device_name(0))
print("transformers", transformers.__version__, "vllm", vllm.__version__)
x = torch.randn(4, 4, device="cuda"); print("cuda matmul ok", (x @ x).shape)
import paddle; print("paddle", paddle.__version__)
import segment_anything, qwen_vl_utils, shapely, cv2; print("imports ok")
PY

# ---- model / dataset downloads (HF cache = $HF_HOME; Qwen2.5-VL-72B / 7B are already cached) ----
note "downloading EVF-SAM, LLaVA-1.6, Qwen2.5-VL (no-op if cached)"
python - <<'PY'
from huggingface_hub import snapshot_download
for r in ["YxZhang/evf-sam", "llava-hf/llava-v1.6-mistral-7b-hf", "Qwen/Qwen2.5-VL-7B-Instruct", "Qwen/Qwen2.5-VL-72B-Instruct"]:
    print(r, snapshot_download(r), flush=True)
PY
note "downloading HOT3D object models"; python download_hot3d.py && note "HOT3D done: $(ls hot3d_dataset/object_models | wc -l) files"
wait $DL
note "setup done (google/gemma-3-4b-it is gated: needs an HF token with the Gemma license accepted)"
