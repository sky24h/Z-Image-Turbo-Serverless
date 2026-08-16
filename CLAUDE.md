# CLAUDE.md

## Project Overview

Serverless GPU endpoint for [Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) text-to-image inference. Supports two deployment targets: Modal (primary) and RunPod. All traffic is encrypted with Fernet symmetric encryption.

### Key Technologies
- **Python**: 3.10-3.12
- **Package Manager**: `uv`
- **ML Stack**: PyTorch 2.10, Diffusers 0.37.1, torchao 0.16.0
- **Encryption**: cryptography (Fernet)
- **Platforms**: Modal (GPU snapshot, primary), RunPod

## Architecture

### Shared Core
- `config.yaml` / `config.py` — all tunable settings, exposed as the `MODEL`, `INFERENCE`, `MODAL`, `RUNPOD`, `CLIENT` dicts
- `inference_util.py` — ZImage class: model loading, quantization, inference
- `crypto_util.py` — Fernet encrypt/decrypt for prompt and image data, `try_decrypt_text` with optional plaintext fallback

### Platform Entrypoints
- `app.py` — Modal (GPU memory snapshot, FastAPI endpoint) — primary target
- `server.py` — RunPod serverless handler

### Clients
- `client_modal.py` — HTTP client for Modal (`--url` flag or `ENDPOINT_URL` env)
- `client_runpod.py` — RunPod (runpod SDK)

### Encryption Flow
- Client encrypts prompt → Server decrypts → inference → Server encrypts image → Client decrypts
- Prompts are never logged; only prompt length appears in logs
- Set `ALLOW_PLAINTEXT=1` to accept unencrypted prompts (dev/testing only)

### Configuration
- Precedence: env var > `config.yaml` > built-in `DEFAULTS`
- Any key is overridable via `ZIT_<SECTION>_<KEY>` (e.g. `ZIT_MODAL_GPU`), typed by coercing to the built-in default's type
- Legacy aliases kept: `ZIT_QUANT` → `model.quantization`, `ENDPOINT_URL` → `client.endpoint_url`
- `ZIT_CONFIG` points the loader at a different YAML file
- **Secrets never go in `config.yaml`** (tracked by git) — `ENCRYPTION_KEY`, `ALLOW_PLAINTEXT`, `RUNPOD_API_KEY`, `RUNPOD_ENDPOINT_ID`, `HF_TOKEN` stay in `.env` / platform secrets
- Adding a setting means: add to `DEFAULTS` in `config.py` **and** `config.yaml`, then ship it to both platforms (`Dockerfile` ADD line, `app.py` `add_local_file`)
- In `app.py`, `config.py`/`config.yaml` MUST be baked with `add_local_file(..., copy=True)` **before** `run_function` — the build container imports `app.py` (which imports `config`) when running `download_model`; runtime mounts don't exist at build time. Editing `config.yaml` therefore re-runs the model bake

## Commands

```bash
uv sync                                # Deploy/client toolchain only (no GPU stack)
uv sync --extra local                  # + torch/diffusers for local GPU testing
uv sync --extra dev                    # + pre-commit (combine extras: --extra local --extra dev)
uv run pre-commit install              # Enable the commit hooks (lint/format run from here)
uv run python crypto_util.py           # Generate encryption key
uv run python config.py                # Print the resolved config
uv run modal deploy app.py             # Deploy to Modal (primary)
bash scripts/build.sh                  # Build & push RunPod Docker image
```

## Key Design Decisions
- Modal is the primary target; RunPod is kept as a secondary option. New features land on Modal first
- Models baked into Modal image — no volume, faster cold start
- Models NOT baked into Docker (RunPod) — loaded from HF cache at runtime
- GPU memory snapshot on Modal — restored cold starts ~20-40s end-to-end even with the 33 GB BF16 repo; first boot after a deploy ~1m45s (load + warmup + snapshot creation), measured 2026-08-16. Client base_timeout (240s) covers the first-boot case; timeouts below it cause abandoned duplicate runs that still bill GPU time
- Quantization is gated on GPU compute capability (`ZImage._quantize`): sm89+ uses torchao `Float8DynamicActivationFloat8WeightConfig`, sm80 (A100) stays BF16. Weight-only FP8 has no compute benefit and measured slower than BF16 — do not use it as the default
- FP8 checkpoint loading (CPU dequantize) activates only when the model repo contains `model_fp8.safetensors` files; the default official repo is sharded BF16 and takes the standard `from_pretrained` path
- Prompt is encoded once per request and reused across `n_samples` via `prompt_embeds`
- FP8 checkpoint loading MUST be sequential — parallel `init_empty_weights` causes NaN on some GPUs (known bug)
- Only BF16 dtype works for this model; FP16 overflows to NaN (black images)
- Environment vars (`CUDA_MODULE_LOADING`, `HF_HUB_OFFLINE`, etc.) set per-entrypoint, not in shared modules
- `.env` auto-loaded by `config.load_dotenv()` (no python-dotenv dependency)
