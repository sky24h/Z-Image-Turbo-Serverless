"""Central configuration loader.

Precedence: environment variable > config.yaml > built-in default.

Secrets are NEVER read from config.yaml (it is tracked by git). They stay in
environment variables / .env / platform secrets:
    ENCRYPTION_KEY, ALLOW_PLAINTEXT, RUNPOD_API_KEY, RUNPOD_ENDPOINT_ID, HF_TOKEN

Every non-secret key can be overridden by `ZIT_<SECTION>_<KEY>`, e.g.
    ZIT_MODEL_REPO_ID=my-org/my-fp8-repo
    ZIT_MODAL_GPU=H100
    ZIT_INFERENCE_STEPS=12
Two legacy names are kept as aliases: ZIT_QUANT and ENDPOINT_URL.

Set ZIT_CONFIG to load a config file from somewhere other than the repo root.
"""

import os
from pathlib import Path

import yaml

_ROOT = Path(__file__).parent

DEFAULTS: dict[str, dict] = {
    "model": {
        # Official public repo (sharded BF16). Point this at a repo containing
        # transformer/model_fp8.safetensors + text_encoder/model_fp8.safetensors
        # to enable the FP8 loading path automatically.
        "repo_id": "Tongyi-MAI/Z-Image-Turbo",
        # Directory (relative to repo root) checked when no platform cache is found
        "local_dir": "models",
        # auto | fp8dyn | fp8w | none
        "quantization": "auto",
    },
    "inference": {
        "steps": 9,
        "width": 1280,
        "height": 720,
        "jpeg_quality": 100,
    },
    "modal": {
        "app_name": "zit-serverless",
        "gpu": "A100-40GB",
        "timeout": 600,
        "scaledown_window": 2,
        "models_dir": "/models",
        "hf_secret": "huggingface-secret",
        "encryption_secret": "encryption-secret",
    },
    "runpod": {
        "docker_image": "your-dockerhub-user/zit:release",
        "request_timeout": 120,
        "hf_cache_root": "/runpod-volume/huggingface-cache/hub",
    },
    "client": {
        # Endpoint URL of your deployed Modal or RunPod endpoint.
        # Override with --url, ENDPOINT_URL, or ZIT_CLIENT_ENDPOINT_URL.
        "endpoint_url": "",
        "max_retries": 3,
        "base_timeout": 240,
        "per_image_timeout": 15,
        "output_dir": "/tmp",  # noqa: S108
    },
}

# Legacy env names kept working
_ALIASES = {
    "ZIT_QUANT": ("model", "quantization"),
    "ENDPOINT_URL": ("client", "endpoint_url"),
}


def load_dotenv():
    """Load .env from the repo root if present (avoids a python-dotenv dependency)."""
    env_path = _ROOT / ".env"
    if not env_path.is_file():
        return
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


def _coerce(default, raw: str):
    """Cast an env string to the type of the built-in default."""
    if isinstance(default, bool):
        return raw.strip().lower() in ("1", "true", "yes", "on")
    if isinstance(default, int):
        return int(raw)
    if isinstance(default, float):
        return float(raw)
    return raw


def _apply_file(config: dict, path: Path) -> None:
    """Overlay config.yaml onto the defaults, warning about unknown keys."""
    user = yaml.safe_load(path.read_text()) or {}
    unknown = []
    for section, values in user.items():
        if section not in config or not isinstance(values, dict):
            unknown.append(str(section))
            continue
        for key, value in values.items():
            if key in config[section]:
                config[section][key] = value
            else:
                unknown.append(f"{section}.{key}")
    if unknown:
        print(f"{path.name}: ignoring unknown key(s): {', '.join(unknown)}")


def _apply_env(config: dict) -> None:
    """Overlay ZIT_<SECTION>_<KEY> env vars, plus the legacy aliases."""
    for section, values in config.items():
        for key in values:
            raw = os.environ.get(f"ZIT_{section.upper()}_{key.upper()}")
            if raw is not None:
                config[section][key] = _coerce(DEFAULTS[section][key], raw)

    for env_name, (section, key) in _ALIASES.items():
        raw = os.environ.get(env_name)
        if raw is not None:
            config[section][key] = _coerce(DEFAULTS[section][key], raw)


def _load() -> dict:
    load_dotenv()

    config = {section: dict(values) for section, values in DEFAULTS.items()}

    path = Path(os.environ.get("ZIT_CONFIG", _ROOT / "config.yaml"))
    if path.is_file():
        _apply_file(config, path)
    _apply_env(config)

    return config


CONFIG = _load()

MODEL = CONFIG["model"]
INFERENCE = CONFIG["inference"]
MODAL = CONFIG["modal"]
RUNPOD = CONFIG["runpod"]
CLIENT = CONFIG["client"]


if __name__ == "__main__":
    print(yaml.safe_dump(CONFIG, sort_keys=False, default_flow_style=False))
