"""
Prompt Enhancer for ComfyUI — supports LM Studio (Bionic) and Ollama.

Design goals (RTX 3090 24 GB + 42 GB RAM):
  * fast:   one persistent HTTP session, small context window (num_ctx), capped output (num_predict),
            thinking bypass option, streaming so we can stop on ComfyUI "Cancel", LRU cache of results;
  * light:  by default the LLM is unloaded from VRAM right after the answer (keep_alive=0) so the
            diffusion model gets the whole card back (the "VRAM handoff" idea from Strata's
            elastic-VRAM mode); the GGUF stays in the OS file cache, so the next load takes ~1 s.
  * hybrid: auto-detects LM Studio (ports 1234, 1235) and Ollama (port 11434). Works seamlessly
            even if Ollama is removed and replaced by LM Studio / Bionic.
  * cloud:  optional Claude backend - either through the logged-in Claude Code CLI (`claude -p`,
            uses the Claude Pro/Max subscription) or the Anthropic API (ANTHROPIC_API_KEY).
"""

import base64
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import tempfile
from collections import OrderedDict

import requests

from .presets import PRESETS, PRESET_NAMES

DEFAULT_URL = "http://127.0.0.1:1234"
KEEP_ALIVE_OPTIONS = ["0 (unload after run)", "30s", "2m", "5m", "30m", "-1 (keep loaded)"]
THINK_OPTIONS = ["off", "on", "model default"]

_session = requests.Session()  # keep-alive TCP connection
_cache: "OrderedDict[str, str]" = OrderedDict()
_CACHE_MAX = 64
_needs_prefill: set = set()  # models detected as "thinking-only"
_sizes: dict = {}
VRAM_MODES = ["auto (free only what LLM needs)", "always unload ComfyUI models", "never touch ComfyUI"]

_IMG_TOKENS = 1100  # rough context cost of one <=768px image for VLMs (gemma3 ~260, qwen3-vl ~1024)
_CTX_MAX = 32768
_CTX_ERR_RE = re.compile(r"request \((\d+) tokens\) exceeds the available context", re.I)

# Short reasoning block placed as assistant turn: model sees a completed <think> block and outputs directly
_NO_THINK_PREFILL = {"role": "assistant", "content": "<think>\nI will write the prompt directly without thinking.\n</think>\n\n"}


PROVIDERS = ["local (LM Studio / Ollama)", "Claude account (CLI)", "Anthropic API (key)"]
CLOUD_MODELS = {  # CLI alias -> API model id
    "sonnet": "claude-sonnet-5-5",
    "opus": "claude-opus-5-5",
    "haiku": "claude-haiku-5-5",
    "fable": "claude-fable-5-1",
}
CLOUD_EFFORTS = ["low", "medium", "high", "xhigh", "max"]


def _ctx_round(n: int) -> int:
    return min(_CTX_MAX, -(-int(n) // 256) * 256)


# ----------------------------------------------------------------------------- server auto-detection
def _base(url: str) -> str:
    return (url or DEFAULT_URL).strip().rstrip("/")


def _detect(url: str = None) -> tuple[str, str]:
    """
    Returns (resolved_base_url, backend_type) where backend_type is 'lmstudio' or 'ollama'.
    Tries provided url first; falls back to checking common local ports (1234, 1235, 11434).
    """
    candidates = []
    if url:
        cand = url.strip().rstrip("/")
        if cand:
            # strip /v1 suffix if user passed http://.../v1
            if cand.endswith("/v1"):
                cand = cand[:-3].rstrip("/")
            candidates.append(cand)

    for port in [1234, 1235, 11434]:
        u = f"http://127.0.0.1:{port}"
        if u not in candidates:
            candidates.append(u)

    for base in candidates:
        # Check LM Studio native v1 API
        try:
            r = _session.get(f"{base}/api/v1/models", timeout=0.8)
            if r.status_code == 200:
                return base, "lmstudio"
        except Exception:
            pass

        # Check LM Studio OpenAI standard /v1/models
        try:
            r = _session.get(f"{base}/v1/models", timeout=0.8)
            if r.status_code == 200:
                return base, "lmstudio"
        except Exception:
            pass

        # Check Ollama tags
        try:
            r = _session.get(f"{base}/api/tags", timeout=0.8)
            if r.status_code == 200:
                return base, "ollama"
        except Exception:
            pass

    return _base(url), "lmstudio"


def _list_models(url: str = DEFAULT_URL):
    base, backend = _detect(url)
    try:
        if backend == "lmstudio":
            # Prefer /api/v1/models for rich metadata
            try:
                r = _session.get(f"{base}/api/v1/models", timeout=3)
                if r.status_code == 200:
                    models_meta = r.json().get("models", [])
                    # filter out embedding models, keep llm
                    llm_models = [
                        m for m in models_meta
                        if m.get("type") in ("llm", None) or "embed" not in m.get("key", "").lower()
                    ]
                    # loaded models first
                    loaded = {m["key"] for m in llm_models if m.get("loaded_instances")}
                    keys = [m["key"] for m in llm_models]
                    keys.sort(key=lambda x: (0 if x in loaded else 1, x))
                    if keys:
                        return keys
            except Exception:
                pass

            # Fallback to standard OpenAI /v1/models
            r2 = _session.get(f"{base}/v1/models", timeout=3)
            if r2.status_code == 200:
                items = [
                    m["id"] for m in r2.json().get("data", [])
                    if "embed" not in m.get("id", "").lower()
                ]
                if items:
                    return items
            return ["<no models found in LM Studio>"]

        elif backend == "ollama":
            r = _session.get(f"{base}/api/tags", timeout=3)
            r.raise_for_status()
            data = r.json().get("models", [])
            models = [m["name"] for m in sorted(data, key=lambda m: (m.get("size", 0), m["name"]))]
            return models or ["<no models: run `ollama pull qwen3:4b`>"]
    except Exception:
        pass
    return ["<server offline - start LM Studio or Ollama and press R>"]


def _keep_alive_value(choice: str):
    v = choice.split(" ")[0]
    return int(v) if v.lstrip("-").isdigit() else v


_THINK_RE = re.compile(r"<think>.*?</think>", re.S | re.I)
_FENCE_RE = re.compile(r"^\s*```(?:json|text|markdown)?\s*(.*?)\s*```\s*$", re.S | re.I)
_PREFIX_RE = re.compile(
    r"^\s*(here(?:'s| is)[^:\n]*:|enhanced prompt:|prompt:|final prompt:|output:)\s*", re.I
)


def _clean(text: str) -> str:
    text = _THINK_RE.sub("", text)
    if "</think>" in text.lower():
        text = re.split(r"</think>", text, flags=re.I)[-1]
    text = text.strip()
    m = _FENCE_RE.match(text)
    if m:
        text = m.group(1).strip()
    text = _PREFIX_RE.sub("", text)
    text = text.strip().strip("`").strip()
    if len(text) > 1 and text[0] == text[-1] and text[0] in "\"'«“":
        text = text[1:-1].strip()
    if text.endswith("”") and text.startswith("“"):
        text = text[1:-1].strip()
    return text


def _images_to_b64(image, max_side: int, max_images: int = 4):
    """ComfyUI IMAGE tensor [B,H,W,C] float 0..1 -> list of base64 JPEGs (downscaled for speed)."""
    import numpy as np
    from PIL import Image

    b = int(image.shape[0])
    k = max(1, min(max_images, b))
    idx = [0] if k == 1 else sorted({round(i * (b - 1) / (k - 1)) for i in range(k)})
    if b > k:
        print(f"[OllamaPromptEnhancer] image batch {b} -> sending {len(idx)} frames {idx}")

    out = []
    for i in idx:
        arr = (image[i].cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
        img = Image.fromarray(arr).convert("RGB")
        if max(img.size) > max_side:
            img.thumbnail((max_side, max_side), Image.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=90)
        out.append(base64.b64encode(buf.getvalue()).decode("ascii"))
    return out


def _model_size(base: str, backend: str, model: str) -> int:
    """Bytes of the model file, cached."""
    key = (base, model)
    if key not in _sizes:
        try:
            if backend == "lmstudio":
                r = _session.get(f"{base}/api/v1/models", timeout=3)
                if r.status_code == 200:
                    for m in r.json().get("models", []):
                        _sizes[(base, m["key"])] = int(m.get("size_bytes", 0))
            else:
                r = _session.get(f"{base}/api/tags", timeout=3)
                for m in r.json().get("models", []):
                    _sizes[(base, m["name"])] = int(m.get("size", 0))
        except Exception:
            pass
    return _sizes.get(key, 0)


def _is_loaded(base: str, backend: str, model: str) -> bool:
    try:
        if backend == "lmstudio":
            r = _session.get(f"{base}/api/v1/models", timeout=3)
            if r.status_code == 200:
                for m in r.json().get("models", []):
                    if m.get("key") == model:
                        return bool(m.get("loaded_instances"))
            return False
        else:
            r = _session.get(f"{base}/api/ps", timeout=3)
            return any(m["name"] == model for m in r.json().get("models", []))
    except Exception:
        return False


def _prepare_vram(mode: str, base: str, backend: str, model: str, num_ctx: int, gpu_layers: int):
    """VRAM handoff ComfyUI -> LLM."""
    if mode.startswith("never") or gpu_layers == 0:
        return
    try:
        import comfy.model_management as mm
        mm.get_torch_device
    except Exception:
        return
    if mode.startswith("always"):
        mm.unload_all_models()
        mm.soft_empty_cache()
        return
    if _is_loaded(base, backend, model):
        return
    size = _model_size(base, backend, model)
    if not size:
        return
    need = int(size * 1.1 + num_ctx * 0.4 * 1024 * 1024 + 768 * 1024 * 1024)
    dev = mm.get_torch_device()
    free = mm.get_free_memory(dev)
    if free < need:
        print(f"[OllamaPromptEnhancer] VRAM free {free / 2**30:.1f} GB < needed {need / 2**30:.1f} GB -> offloading ComfyUI models")
        mm.free_memory(need, dev)
        mm.soft_empty_cache()


def _interrupted():
    try:
        import comfy.model_management as mm
        mm.throw_exception_if_processing_interrupted()
    except ImportError:
        pass


def _unload(base: str, backend: str, model: str = None):
    try:
        if backend == "lmstudio":
            if model:
                _session.post(f"{base}/api/v1/models/unload", json={"instance_id": model}, timeout=5)
            else:
                # unload all loaded models
                r = _session.get(f"{base}/api/v1/models", timeout=3)
                if r.status_code == 200:
                    for m in r.json().get("models", []):
                        if m.get("loaded_instances"):
                            _session.post(f"{base}/api/v1/models/unload", json={"instance_id": m["key"]}, timeout=5)
        else:
            if model:
                _session.post(f"{base}/api/generate", json={"model": model, "keep_alive": 0}, timeout=5)
    except Exception as e:
        print(f"[OllamaPromptEnhancer] unload failed: {e}")


class _ThinkingLeak(Exception):
    """Model streams reasoning although think=off."""


# ----------------------------------------------------------------------------- chat streaming
def _chat_lmstudio(base: str, model: str, messages: list, eff_max_tokens: int, temperature: float, top_p: float, seed: int, no_think: bool, abort_on_thinking: bool):
    try:
        from comfy.utils import ProgressBar
        pbar = ProgressBar(max(1, eff_max_tokens))
    except Exception:
        pbar = None

    payload = {
        "model": model,
        "messages": messages,
        "stream": True,
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": eff_max_tokens,
        "seed": seed,
    }

    content, thinking, n = [], [], 0
    with _session.post(f"{base}/v1/chat/completions", json=payload, stream=True, timeout=(5, 600)) as r:
        if r.status_code != 200:
            try:
                err = r.json().get("error", {}).get("message", r.text)
            except Exception:
                err = r.text
            raise RuntimeError(f"LM Studio HTTP {r.status_code}: {err}")

        for line in r.iter_lines():
            _interrupted()
            if not line:
                continue
            text = line.decode("utf-8") if isinstance(line, bytes) else line
            if not text.startswith("data: "):
                continue
            raw = text[6:].strip()
            if raw == "[DONE]":
                break
            try:
                chunk = json.loads(raw)
            except Exception:
                continue
            choices = chunk.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            c = delta.get("content")
            th = delta.get("reasoning_content")

            if c:
                if no_think and ("<think>" in c or "</think>" in c):
                    pass
                else:
                    content.append(c)
                    n += 1
            if th:
                if abort_on_thinking:
                    raise _ThinkingLeak()
                thinking.append(th)

            if pbar is not None and n:
                pbar.update_absolute(min(n, eff_max_tokens), eff_max_tokens)

    return "".join(content), "".join(thinking)


def _chat_ollama(base: str, payload: dict, num_predict: int, abort_on_thinking: bool):
    try:
        from comfy.utils import ProgressBar
        pbar = ProgressBar(max(1, num_predict))
    except Exception:
        pbar = None

    content, thinking, n = [], [], 0
    with _session.post(f"{base}/api/chat", json=payload, stream=True, timeout=(5, 600)) as r:
        if r.status_code != 200:
            try:
                err = r.json().get("error", r.text)
            except Exception:
                err = r.text
            raise RuntimeError(f"Ollama HTTP {r.status_code}: {err}")
        for line in r.iter_lines():
            _interrupted()
            if not line:
                continue
            chunk = json.loads(line)
            if "error" in chunk:
                raise RuntimeError(f"Ollama: {chunk['error']}")
            msg = chunk.get("message") or {}
            if msg.get("content"):
                content.append(msg["content"])
                n += 1
            if msg.get("thinking"):
                if abort_on_thinking:
                    raise _ThinkingLeak()
                thinking.append(msg["thinking"])
            if pbar is not None and n:
                pbar.update_absolute(min(n, num_predict), num_predict)
            if chunk.get("done"):
                break
    return "".join(content), "".join(thinking)


# ----------------------------------------------------------------------------- cloud (Claude)
def _find_claude_cli() -> str:
    exe = shutil.which("claude")
    if exe:
        return exe
    fallback = os.path.join(os.path.expanduser("~"), ".local", "bin", "claude.exe")
    if os.path.isfile(fallback):
        return fallback
    raise RuntimeError("Claude CLI not found. Install Claude Code and run `claude` once to log in.")


def _chat_claude_cli(model: str, effort: str, system: str, prompt: str, images_b64: list, timeout: int) -> str:
    """Headless `claude -p` call: billed to the Claude account the CLI is logged in with."""
    with tempfile.TemporaryDirectory(prefix="ope_claude_") as tmp:
        lines = []
        for i, b64 in enumerate(images_b64, start=1):
            path = os.path.join(tmp, f"picture_{i}.jpg")
            with open(path, "wb") as f:
                f.write(base64.b64decode(b64))
            lines.append(f"<Picture {i}> is the image file {path} - open it with the Read tool before answering.")
        full_prompt = "\n".join(lines + [prompt])

        cmd = [_find_claude_cli(), "-p", "--output-format", "json", "--strict-mcp-config",
               "--max-turns", "6", "--tools", "Read", "--allowedTools", "Read", "--add-dir", tmp,
               "--model", model, "--effort", effort]
        if system:
            cmd += ["--system-prompt", system]

        env = os.environ.copy()
        # without these the CLI would bill the API key instead of the subscription
        env.pop("ANTHROPIC_API_KEY", None)
        env.pop("ANTHROPIC_AUTH_TOKEN", None)

        proc = subprocess.run(cmd, input=full_prompt, capture_output=True, text=True, encoding="utf-8",
                              errors="replace", cwd=tmp, env=env, timeout=timeout,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        data = json.loads(proc.stdout)
    except ValueError:
        raise RuntimeError(f"Claude CLI failed (exit {proc.returncode}): {(proc.stderr or proc.stdout).strip()}")
    if data.get("is_error"):
        raise RuntimeError(f"Claude CLI error: {data.get('result') or data.get('subtype')}")
    return data.get("result", "")


def _chat_anthropic_api(model: str, effort: str, system: str, prompt: str, images_b64: list, timeout: int) -> str:
    """Anthropic Messages API, credentials from ANTHROPIC_API_KEY / `ant auth login`."""
    try:
        import anthropic
    except ImportError:
        raise RuntimeError("Anthropic API provider needs the `anthropic` package: pip install anthropic")

    content = [{"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b64}}
               for b64 in images_b64]
    content.append({"type": "text", "text": prompt})
    kwargs = {}
    if model != "claude-haiku-5-5":
        # on a safety decline the API re-runs the request on a fallback model instead of failing
        kwargs = {"extra_headers": {"anthropic-beta": "server-side-fallback-2026-07-01"},
                  "extra_body": {"fallbacks": "default"}}

    client = anthropic.Anthropic(timeout=float(timeout))
    try:
        response = client.messages.create(
            model=model,
            max_tokens=16000,
            system=system or anthropic.NOT_GIVEN,
            output_config={"effort": effort},
            messages=[{"role": "user", "content": content}],
            **kwargs,
        )
    except anthropic.AuthenticationError:
        raise RuntimeError("Anthropic API: no valid credentials. Set ANTHROPIC_API_KEY or run `ant auth login`.")
    except TypeError as e:
        if "authentication" not in str(e).lower():
            raise
        raise RuntimeError("Anthropic API: no credentials found. Set ANTHROPIC_API_KEY or run `ant auth login`.")
    except anthropic.RateLimitError as e:
        raise RuntimeError(f"Anthropic API rate limit: {e.message}")
    except anthropic.APIStatusError as e:
        raise RuntimeError(f"Anthropic API error {e.status_code}: {e.message}")
    except anthropic.APIConnectionError:
        raise RuntimeError("Anthropic API: network error, check the internet connection.")

    if response.stop_reason == "refusal":
        raise RuntimeError("Claude declined this request (stop_reason=refusal).")
    return "".join(b.text for b in response.content if b.type == "text")


# ----------------------------------------------------------------------------- nodes
class OllamaPromptEnhancer:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt": ("STRING", {"multiline": True, "default": "a cat astronaut on the moon"}),
                "model": (_list_models(),),
                "preset": (PRESET_NAMES, {"default": "General (natural language)"}),
                "system_prompt": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "",
                        "placeholder": "Custom system prompt. With preset=Custom it replaces the preset, "
                        "otherwise it is appended to the preset as extra rules.",
                    },
                ),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0x7FFFFFFF}),
                "temperature": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 2.0, "step": 0.05}),
                "max_tokens": ("INT", {"default": 300, "min": 16, "max": 4096, "step": 16}),
                "num_ctx": ("INT", {"default": 2048, "min": 512, "max": 32768, "step": 256,
                    "tooltip": "Minimum context. It grows automatically when prompt + images + answer need more."}),
                "keep_alive": (KEEP_ALIVE_OPTIONS, {"default": KEEP_ALIVE_OPTIONS[0]}),
                "think": (THINK_OPTIONS, {"default": "off"}),
            },
            "optional": {
                "image": ("IMAGE",),
                "ollama_url": ("STRING", {"default": DEFAULT_URL}),
                "top_p": ("FLOAT", {"default": 0.9, "min": 0.0, "max": 1.0, "step": 0.01}),
                "num_gpu_layers": (
                    "INT",
                    {"default": -1, "min": -1, "max": 999,
                     "tooltip": "-1 = auto (all on GPU, fastest). 0 = CPU only (no VRAM, slower)."},
                ),
                "image_max_side": ("INT", {"default": 768, "min": 224, "max": 2048, "step": 32}),
                "max_images": ("INT", {"default": 4, "min": 1, "max": 32,
                    "tooltip": "Video/batch input is sampled to this many evenly spaced frames."}),
                "comfy_vram": (VRAM_MODES, {"default": VRAM_MODES[0],
                    "tooltip": "How to make room on the GPU for the LLM before it loads."}),
                "bypass": ("BOOLEAN", {"default": False, "tooltip": "Pass the prompt through unchanged."}),
                "use_cache": ("BOOLEAN", {"default": True}),
                # appended last so widget order of saved workflows stays valid
                "provider": (PROVIDERS, {"default": PROVIDERS[0],
                    "tooltip": "local = LM Studio / Ollama. Claude account = the logged-in Claude Code CLI "
                               "(subscription). Anthropic API = ANTHROPIC_API_KEY (paid per token)."}),
                "cloud_model": (list(CLOUD_MODELS), {"default": "sonnet",
                    "tooltip": "Claude model for the cloud providers (local `model` is ignored then)."}),
                "cloud_effort": (CLOUD_EFFORTS, {"default": "low",
                    "tooltip": "Claude reasoning effort. low is fast and enough for prompt rewriting."}),
                "cloud_timeout": ("INT", {"default": 300, "min": 30, "max": 3600, "step": 10}),
            },
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING")
    RETURN_NAMES = ("enhanced_prompt", "original_prompt", "system_prompt_used")
    FUNCTION = "enhance"
    CATEGORY = "Ollama"

    @classmethod
    def VALIDATE_INPUTS(cls, model):
        return True

    def enhance(self, prompt, model, preset, system_prompt, seed, temperature, max_tokens, num_ctx,
                keep_alive, think, image=None, ollama_url=DEFAULT_URL, top_p=0.9, num_gpu_layers=-1,
                image_max_side=768, max_images=4, comfy_vram=VRAM_MODES[0], bypass=False, use_cache=True,
                provider=PROVIDERS[0], cloud_model="sonnet", cloud_effort="low", cloud_timeout=300):
        preset_text = PRESETS.get(preset, "")
        extra = (system_prompt or "").strip()
        system = extra if preset == "Custom" else (preset_text + ("\n\n" + extra if extra else ""))

        if bypass or not prompt.strip() and image is None:
            return (prompt, prompt, system)
        if provider != PROVIDERS[0]:
            return self._enhance_cloud(prompt, preset, system, image, image_max_side, max_images, use_cache,
                                       provider, cloud_model, cloud_effort, cloud_timeout)
        if model.startswith("<"):
            raise RuntimeError(f"Selected model is not available: {model}")

        base_url, backend = _detect(ollama_url)
        is_structured = "MiniMax-H3" in preset
        eff_max_tokens = max(max_tokens, 900 if is_structured else max_tokens)

        # Build messages & images
        messages = []
        if system:
            messages.append({"role": "system", "content": system})

        raw_images_b64 = _images_to_b64(image, image_max_side, max_images) if image is not None else []
        img_hash = hashlib.sha1("".join(raw_images_b64).encode()).hexdigest() if raw_images_b64 else ""

        if backend == "lmstudio":
            if raw_images_b64:
                user_parts = [{"type": "text", "text": prompt.strip() or "Describe the image."}]
                for b64 in raw_images_b64:
                    user_parts.append({
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{b64}"}
                    })
                messages.append({"role": "user", "content": user_parts})
            else:
                messages.append({"role": "user", "content": prompt.strip() or "Describe the image."})
        else:
            user = {"role": "user", "content": prompt.strip() or "Describe the image."}
            if raw_images_b64:
                user["images"] = raw_images_b64
            messages.append(user)

        user_content_str = prompt.strip() or "Describe the image."
        key = hashlib.sha1(
            json.dumps([base_url, backend, model, system, user_content_str, img_hash,
                        temperature, top_p, seed, eff_max_tokens, think], sort_keys=True).encode()
        ).hexdigest()

        if use_cache and key in _cache:
            _cache.move_to_end(key)
            print("[OllamaPromptEnhancer] cache hit")
            return (_cache[key], prompt, system)

        _prepare_vram(comfy_vram, base_url, backend, model, num_ctx, num_gpu_layers)

        no_think = think == "off"
        content = ""
        try:
            if backend == "lmstudio":
                req_messages = list(messages)
                if no_think:
                    req_messages.append(_NO_THINK_PREFILL)
                content, _th = _chat_lmstudio(
                    base_url, model, req_messages, eff_max_tokens, temperature, top_p, seed, no_think, abort_on_thinking=False
                )
                if not content.strip() and _th:
                    # In case model placed answer in reasoning
                    content = _th
            else:
                # Ollama flow
                options = {
                    "temperature": temperature,
                    "top_p": top_p,
                    "seed": seed,
                    "num_predict": eff_max_tokens,
                    "num_ctx": num_ctx,
                }
                if num_gpu_layers >= 0:
                    options["num_gpu"] = num_gpu_layers

                payload = {
                    "model": model,
                    "messages": messages,
                    "stream": True,
                    "options": options,
                    "keep_alive": _keep_alive_value(keep_alive),
                }
                if think != "model default":
                    payload["think"] = think == "on"

                for attempt in range(3):
                    try:
                        content, _thinking = self._call_ollama(base_url, payload, messages, model, eff_max_tokens, no_think)
                        break
                    except RuntimeError as e:
                        m = _CTX_ERR_RE.search(str(e))
                        if not m or attempt == 2:
                            raise
                        need = _ctx_round(int(m.group(1)) + eff_max_tokens + 64)
                        if need <= options["num_ctx"] or need > _CTX_MAX:
                            raise
                        options["num_ctx"] = need

            # Handle keep_alive=0 for LM Studio
            if backend == "lmstudio" and _keep_alive_value(keep_alive) == 0:
                _unload(base_url, backend, model)

        except requests.ConnectionError:
            raise RuntimeError(f"Cannot connect to LLM server at {base_url}. Ensure LM Studio or Ollama is running.")
        except BaseException:
            if _keep_alive_value(keep_alive) == 0:
                _unload(base_url, backend, model)
            raise

        result = self._finish(content, preset)
        if use_cache:
            _cache[key] = result
            while len(_cache) > _CACHE_MAX:
                _cache.popitem(last=False)

        return (result, prompt, system)

    @staticmethod
    def _finish(content, preset):
        result = _clean(content)
        if "JSON" in preset and "{" in result and "}" in result:
            s, e = result.find("{"), result.rfind("}")
            candidate = result[s : e + 1]
            try:
                result = json.dumps(json.loads(candidate), ensure_ascii=False, indent=2)
            except Exception:
                result = candidate

        if not result:
            raise RuntimeError(
                "LLM returned an empty answer. If using a reasoning model, raise max_tokens or set think=off."
            )
        return result

    def _enhance_cloud(self, prompt, preset, system, image, image_max_side, max_images, use_cache,
                       provider, cloud_model, cloud_effort, cloud_timeout):
        images_b64 = _images_to_b64(image, image_max_side, max_images) if image is not None else []
        img_hash = hashlib.sha1("".join(images_b64).encode()).hexdigest() if images_b64 else ""
        user_text = prompt.strip() or "Describe the image."
        key = hashlib.sha1(
            json.dumps([provider, cloud_model, cloud_effort, system, user_text, img_hash], sort_keys=True).encode()
        ).hexdigest()

        if use_cache and key in _cache:
            _cache.move_to_end(key)
            print("[OllamaPromptEnhancer] cache hit")
            return (_cache[key], prompt, system)

        _interrupted()
        if provider == PROVIDERS[1]:
            content = _chat_claude_cli(cloud_model, cloud_effort, system, user_text, images_b64, cloud_timeout)
        else:
            content = _chat_anthropic_api(CLOUD_MODELS[cloud_model], cloud_effort, system, user_text,
                                          images_b64, cloud_timeout)

        result = self._finish(content, preset)
        if use_cache:
            _cache[key] = result
            while len(_cache) > _CACHE_MAX:
                _cache.popitem(last=False)
        return (result, prompt, system)

    @staticmethod
    def _call_ollama(url, payload, messages, model, max_tokens, no_think):
        prefill = no_think and model in _needs_prefill
        if prefill:
            payload.pop("think", None)
            payload["messages"] = messages + [_NO_THINK_PREFILL]
        try:
            return _chat_ollama(url, payload, max_tokens, abort_on_thinking=no_think and not prefill)
        except _ThinkingLeak:
            print(f"[OllamaPromptEnhancer] {model} ignores think=false -> using empty-think prefill")
            _needs_prefill.add(model)
            payload.pop("think", None)
            payload["messages"] = messages + [_NO_THINK_PREFILL]
            return _chat_ollama(url, payload, max_tokens, abort_on_thinking=False)
        except RuntimeError as e:
            if "think" in str(e).lower() and "think" in payload:
                payload.pop("think")
                return _chat_ollama(url, payload, max_tokens, abort_on_thinking=False)
            raise


class OllamaUnloadModels:
    """Frees VRAM held by LM Studio or Ollama."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "text": ("STRING", {"forceInput": True}),
                "unload": ("BOOLEAN", {"default": True}),
            },
            "optional": {"ollama_url": ("STRING", {"default": DEFAULT_URL})},
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("text",)
    FUNCTION = "run"
    CATEGORY = "Ollama"

    @classmethod
    def IS_CHANGED(cls, text="", unload=True, ollama_url=DEFAULT_URL):
        return hashlib.sha1(f"{text}|{unload}|{ollama_url}".encode("utf-8")).hexdigest()

    def run(self, text, unload=True, ollama_url=DEFAULT_URL):
        if unload:
            base_url, backend = _detect(ollama_url)
            _unload(base_url, backend, model=None)
            print(f"[OllamaPromptEnhancer] Unloaded models from {backend} ({base_url})")
        return (text,)


NODE_CLASS_MAPPINGS = {
    "OllamaPromptEnhancer": OllamaPromptEnhancer,
    "OllamaUnloadModels": OllamaUnloadModels,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "OllamaPromptEnhancer": "Ollama Prompt Enhancer ⚡",
    "OllamaUnloadModels": "Ollama Unload Models (free VRAM)",
}
