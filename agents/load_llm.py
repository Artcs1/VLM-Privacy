"""Load Qwen2.5-VL-72B for the pipeline scripts, in-process or through a vLLM server, chosen by environment variables:

  VLM_MODE=local   (default) vllm.LLM in this process, on the GPUs in CUDA_VISIBLE_DEVICES
      QWEN72B_TP       tensor-parallel GPUs (default 4, as in the paper runs; 2 fits on 2x RTX PRO 6000)
      QWEN72B_MAX_LEN  max_model_len (default: the model's own; set e.g. 32768 when QWEN72B_TP=2)
  VLM_MODE=remote  requests to a server started with serve_qwen72b.sh
      VLM_SERVER_URL   default http://127.0.0.1:8072

Both return an object with the same .generate(...) used by agents/qwen.py.
"""
import os

MODEL = "Qwen/Qwen2.5-VL-72B-Instruct"


def load_qwen72b():
    mode = os.environ.get("VLM_MODE", "local")
    if mode == "remote":
        from agents.remote_llm import RemoteLLM
        url = os.environ.get("VLM_SERVER_URL", "http://127.0.0.1:8072")
        print(f"[load_qwen72b] remote: {url}", flush=True)
        return RemoteLLM(url)
    if mode != "local":
        raise ValueError(f"VLM_MODE must be 'local' or 'remote', got {mode!r}")
    import torch
    from vllm import LLM
    kwargs = {"tensor_parallel_size": int(os.environ.get("QWEN72B_TP", 4)), "dtype": torch.bfloat16}
    if os.environ.get("QWEN72B_MAX_LEN"):
        kwargs["max_model_len"] = int(os.environ["QWEN72B_MAX_LEN"])
    print(f"[load_qwen72b] local: {kwargs}", flush=True)
    return LLM(model=MODEL, **kwargs)
