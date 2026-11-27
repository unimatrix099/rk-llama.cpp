# 4. Always-on vision LLM for the RK3588 board (research only)

From notes, 2026-09-29. No measurement was run by the assistant; the speeds below are the Qengineering published numbers.

## Goal

An LLM for **agents** (tool/function calling) that also reads images, running 24/7 on the Orange Pi 5 Ultra, separate from Bonsai.

## Key insight

Use the NPU through RKLLM, not the CPU/llama.cpp. Mainstream VLMs have RK3588 NPU ports at 5-11 t/s, lower power and free CPU cores. The board has RKNPU driver 0.9.8, which matches RKLLM 1.2.3 ports. It lacked only `librkllmrt` 1.2.3 and a converted `.rkllm`.

| Model (Qengineering ports, W8A8 LLM + fp16 vision encoder) | decode | RAM | notes |
|---|---|---|---|
| Qwen3-VL-2B | 11.5 t/s | 3.1 GB | fastest; weaker dense-doc OCR |
| Qwen2.5-VL-3B | 7.0 t/s | 4.8 GB | balanced default |
| Qwen3-VL-4B | 5.7 t/s | 8.7 GB | most intelligence that fits; DocVQA 95.3 |

## Recommendation recorded

Qwen3-VL-4B on the NPU behind an OpenAI-compatible tool-calling server (candidates: `rkllama`, Luna-Inference `rkllm-server`, `huangyajie/rkllm-openai`). 4B is the practical floor for multi-step agent tool use; 2B only for trivial single-step tools.

## Gemma 4 alternative

Gemma 4 E4B is natively agentic, has image/video/audio and 128K context. RKLLM Gemma builds are **text only** (vision encoder not converted). Vision on the board means the llama.cpp CPU path via mmproj. MoE models (Gemma-4-26B, Qwen3-VL-30B-A3B) do not fit 16 GB comfortably.

## Not yet run

The head-to-head test: Qwen3-VL-4B on NPU versus Gemma 4 E4B on llama.cpp CPU, using the same image + tool-call test, measuring t/s, image-prefill latency and tool-call reliability.

Related: Gemma-4-E4B was also converted for the official RKLLM runtime (text only); see `github.com/unimatrix099/rknn-llm`, branch `docs/e4b-conversion-handover`, `docs/handover/01-rknn-llm-gemma4-e4b.md`.
