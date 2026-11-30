"""Drop-in replacement for vllm.LLM that sends requests to a running `vllm serve` (see serve_qwen72b.sh).

Only what the pipeline uses is implemented: llm.generate([{"prompt": ..., "multi_modal_data": {"image": [...]}}], sampling_params)
returning objects with .outputs[0].text and .outputs[0].logprobs[i][token_id].logprob.

The prompt built locally with processor.apply_chat_template is turned back into chat messages (Qwen <|im_start|> format,
one image part per <|vision_start|><|image_pad|><|vision_end|>), and the server applies the same chat template again,
so it sees the same prompt. Images are sent as PNG after process_vision_info resized them (sizes are already multiples
of 28 inside the min/max pixel range, so the server does not resize them again).
"""
import base64
import io
import re
from concurrent.futures import ThreadPoolExecutor

import requests

IMAGE_TOKEN = "<|vision_start|><|image_pad|><|vision_end|>"
VIDEO_TOKEN = "<|vision_start|><|video_pad|><|vision_end|>"
TURN = re.compile(r"<\|im_start\|>(\w+)\n(.*?)<\|im_end\|>\n?", re.S)


class Logprob:
    def __init__(self, logprob, rank=None, decoded_token=None):
        self.logprob, self.rank, self.decoded_token = logprob, rank, decoded_token

    def __repr__(self):
        return f"Logprob(logprob={self.logprob}, rank={self.rank}, decoded_token={self.decoded_token!r})"


class CompletionOutput:
    def __init__(self, text, token_ids, logprobs, finish_reason):
        self.index, self.text, self.token_ids, self.logprobs, self.finish_reason = 0, text, token_ids, logprobs, finish_reason


class RequestOutput:
    def __init__(self, prompt, output):
        self.prompt, self.outputs = prompt, [output]


def image_to_data_url(image):
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def prompt_to_messages(prompt, images):
    """Invert Qwen2.5-VL's chat template: '<|im_start|>role\\ncontent<|im_end|>\\n' turns ending with '<|im_start|>assistant\\n'."""
    if VIDEO_TOKEN in prompt:
        raise NotImplementedError("RemoteLLM: video inputs are not supported")
    if not prompt.endswith("<|im_start|>assistant\n"):
        raise ValueError("RemoteLLM: expected a prompt built with add_generation_prompt=True")
    body = prompt[: -len("<|im_start|>assistant\n")]
    turns = TURN.findall(body)
    if "".join(f"<|im_start|>{r}\n{c}<|im_end|>\n" for r, c in turns) != body:
        raise ValueError("RemoteLLM: prompt is not in the Qwen chat format")
    images, messages = list(images or []), []
    for role, content in turns:
        if IMAGE_TOKEN not in content:
            messages.append({"role": role, "content": content})
            continue
        parts = []
        for i, text in enumerate(content.split(IMAGE_TOKEN)):
            if i:
                if not images:
                    raise ValueError("RemoteLLM: more image placeholders than images")
                parts.append({"type": "image_url", "image_url": {"url": image_to_data_url(images.pop(0))}})
            if text:
                parts.append({"type": "text", "text": text})
        messages.append({"role": role, "content": parts})
    if images:
        raise ValueError("RemoteLLM: more images than image placeholders")
    return messages


class RemoteLLM:
    def __init__(self, url="http://127.0.0.1:8072", timeout=3600, workers=8):
        self.url, self.timeout, self.workers = url.rstrip("/"), timeout, workers
        self.model = requests.get(self.url + "/v1/models", timeout=30).json()["data"][0]["id"]

    def request_body(self, inp, sp):
        mm = inp.get("multi_modal_data") or {}
        if mm.get("video") is not None:
            raise NotImplementedError("RemoteLLM: video inputs are not supported")
        images = mm.get("image")
        if images is not None and not isinstance(images, (list, tuple)):
            images = [images]
        body = {
            "model": self.model,
            "messages": prompt_to_messages(inp["prompt"], images),
            "temperature": sp.temperature,
            "top_p": sp.top_p,
            "top_k": sp.top_k,
            "min_p": sp.min_p,
            "repetition_penalty": sp.repetition_penalty,
            "presence_penalty": sp.presence_penalty,
            "frequency_penalty": sp.frequency_penalty,
            "max_tokens": sp.max_tokens,
            "seed": sp.seed,
            "stop": sp.stop or None,
            "stop_token_ids": sp.stop_token_ids or None,
            "skip_special_tokens": sp.skip_special_tokens,
        }
        if sp.logprobs is not None:
            body["logprobs"], body["top_logprobs"] = True, sp.logprobs
        return {k: v for k, v in body.items() if v is not None}

    def one(self, inp, sp):
        r = requests.post(self.url + "/v1/chat/completions", json=self.request_body(inp, sp), timeout=self.timeout)
        if r.status_code != 200:
            raise RuntimeError(f"RemoteLLM: server returned {r.status_code}: {r.text[:1000]}")
        choice = r.json()["choices"][0]
        logprobs = token_ids = None
        if choice.get("logprobs") and choice["logprobs"].get("content") is not None:
            logprobs, token_ids = [], []
            for pos in choice["logprobs"]["content"]:
                d = {}
                for rank, alt in enumerate(pos.get("top_logprobs") or [], 1):
                    d[int(alt["token"].split(":", 1)[1])] = Logprob(alt["logprob"], rank)
                tid = int(pos["token"].split(":", 1)[1])  # sampled token, always included as in vllm.LLM
                d.setdefault(tid, Logprob(pos["logprob"]))
                logprobs.append(d)
                token_ids.append(tid)
        out = CompletionOutput(choice["message"]["content"] or "", token_ids, logprobs, choice.get("finish_reason"))
        return RequestOutput(inp["prompt"], out)

    def generate(self, inputs, sampling_params=None, use_tqdm=True, **kwargs):
        from vllm import SamplingParams
        if isinstance(inputs, dict):
            inputs = [inputs]
        sp = sampling_params or SamplingParams()
        if len(inputs) == 1:
            return [self.one(inputs[0], sp)]
        with ThreadPoolExecutor(min(self.workers, len(inputs))) as ex:
            return list(ex.map(lambda i: self.one(i, sp), inputs))
