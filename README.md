# ComfyUI-OllamaPromptEnhancer ⚡

Ultra-fast, low-VRAM prompt enhancer custom node for ComfyUI supporting **LM Studio (Bionic)** and **Ollama**, with system prompt presets, vision/video frame sampling, and elastic VRAM handoff.

## Features

- **Hybrid Engine Auto-Detection**: Seamlessly connects to **LM Studio** (`127.0.0.1:1234` / `1235`) via OpenAI-compatible API or **Ollama** (`127.0.0.1:11434`). If Ollama is uninstalled, it transparently routes requests to LM Studio without breaking existing workflows.
- **Elastic VRAM Handoff (`comfy_vram = auto`)**: Automatically calculates the exact GPU memory needed by the LLM and offloads only the required amount from ComfyUI before loading the model, preventing Windows shared-VRAM slowdowns.
- **Zero-Footprint Unload (`keep_alive = 0`)**: Immediately frees GPU VRAM after prompt generation so diffusion/video models get 100% of the GPU (supports both LM Studio `/api/v1/models/unload` and Ollama `/api/generate`), while keeping GGUF weights warm in system RAM cache for ~1–3s reloads.
- **Built-in System Prompt Presets + Custom Rules**:
  - `General (natural language)`
  - `Flux / Qwen-Image / HiDream`
  - `SDXL / Pony / Illustrious (tags)`
  - `Wan / video (motion)`
  - `Bernini-R (R2V / R2I / V2V / RV2V)`
  - `MiniMax-H3 (Ref2VA / I2VA / T2VA)`
  - `MiniMax-H3 JSON (Chain Plan)`
  - `Photoreal photography`
  - `Image -> prompt (vision)`
  - `Translate to English only`
  - `Custom` (or append your own `system_prompt` rules to any preset)
- **Vision & Video Batch Ready**: Accepts `IMAGE` inputs (single images or full video batches) and automatically samples `max_images` evenly spaced keyframes while dynamically expanding `num_ctx`.
- **Smart Thinking Bypass**: Disables reasoning overhead (`think = off`) and automatically applies a prefill bypass for thinking-only VLMs (such as `qwen3-vl`).
- **Instant Cancel & LRU Cache**: Streams tokens with a ComfyUI progress bar, aborts generation immediately on **Cancel**, and caches identical requests in memory.
- **Cloud Claude models (`provider`)**: switch one widget between the local LLM and Claude:
  - `local (LM Studio / Ollama)` — default, free, everything stays on your GPU.
  - `Claude account (CLI)` — runs the [Claude Code](https://claude.com/claude-code) CLI headless (`claude -p`), so requests are covered by your Claude Pro/Max subscription. Install Claude Code and run `claude` once to log in. `ANTHROPIC_API_KEY` is ignored on this path so it never bills the API by accident.
  - `Anthropic API (key)` — direct Anthropic API call, billed per token. Needs `ANTHROPIC_API_KEY` (or `ant auth login`) and the `anthropic` Python package.
  - `cloud_model` (`sonnet` / `opus` / `haiku` / `fable`), `cloud_effort` (`low` … `max`) and `cloud_timeout` configure the cloud call. Images go to Claude too (downscaled by `image_max_side`), presets and system prompts work the same way.

## Nodes (Category: `Ollama`)

1. **`Ollama Prompt Enhancer ⚡`** — Enhances text/image/video prompts (`enhanced_prompt`, `original_prompt`, `system_prompt_used`).
2. **`Ollama Unload Models (free VRAM)`** — Pass-through string node that explicitly unloads all running Ollama models from VRAM.

## Installation

Clone into your `ComfyUI/custom_nodes` directory:

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/LBayani/ComfyUI-OllamaPromptEnhancer.git
```

Restart ComfyUI. Make sure **LM Studio** (`lms server start` or Developer tab on port 1234/1235) or **Ollama** (`http://127.0.0.1:11434`) is running.

## Changelog

- **1.1.0** — Cloud Claude provider: Claude account via Claude Code CLI (subscription) or Anthropic API key; new `provider`, `cloud_model`, `cloud_effort`, `cloud_timeout` inputs (appended last, existing workflows load unchanged).
- **1.0.0** — LM Studio (Bionic) + Ollama backends, presets, vision/video frames, VRAM handoff.

## Example Workflows

- [**LTX-2.5 22B Video-to-Video (IC-LoRA) + Ollama Prompt Enhancer + NVIDIA DLSS 5**](workflows/LTX2.5_Ollama_Optimized_Workflow.json) — Complete optimized workflow with automatic keyframe vision prompt enhancement, fast negative conditioning, streaming VAE, and 2K/4K DLSS 5 neural upscaling (includes embedded Russian guide and links to all required models, LoRAs, and runtimes).
