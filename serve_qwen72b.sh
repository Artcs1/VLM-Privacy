#!/bin/bash
# Serve Qwen2.5-VL-72B (bf16) with vLLM on 2 GPUs (OpenAI-compatible API); the pipeline scripts use it when
# VLM_MODE=remote (see agents/load_llm.py, agents/remote_llm.py). Logprobs come back keyed by token id, as in the offline LLM.
# Usage: GPUS=0,1 PORT=8072 bash serve_qwen72b.sh   (inside tmux)
source ~/anaconda3/etc/profile.d/conda.sh
conda activate py10-vlm-bw
export HF_HOME=${HF_HOME:-/data/.cache}
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${GPUS:-0,1}
vllm serve Qwen/Qwen2.5-VL-72B-Instruct --host 127.0.0.1 --port ${PORT:-8072} \
  --tensor-parallel-size 2 --dtype bfloat16 --max-model-len 32768 --gpu-memory-utilization 0.90 \
  --max-logprobs 20 --return-tokens-as-token-ids
