import io
import json
import os

import PIL.Image
import torch
from diffusers import ZImagePipeline, ZImageTransformer2DModel
from diffusers.loaders.single_file_utils import convert_z_image_transformer_checkpoint_to_diffusers
from safetensors.torch import load_file

from config import INFERENCE, MODEL, RUNPOD

# RunPod HuggingFace model cache
HF_CACHE_ROOT = RUNPOD["hf_cache_root"]


def resolve_snapshot_path(model_id: str) -> str:
    """Resolve the local snapshot path for a cached model."""
    if "/" not in model_id:
        raise ValueError(f"model_id '{model_id}' must be in 'org/name' format")

    org, name = model_id.split("/", 1)
    model_dir_name = f"models--{org}--{name}"
    # RunPod may lowercase the directory name, so try both
    if not os.path.isdir(os.path.join(HF_CACHE_ROOT, model_dir_name)):
        model_dir_name = model_dir_name.lower()
    model_root = os.path.join(HF_CACHE_ROOT, model_dir_name)
    refs_main = os.path.join(model_root, "refs", "main")
    snapshots_dir = os.path.join(model_root, "snapshots")

    if os.path.isfile(refs_main):
        with open(refs_main) as f:
            snapshot_hash = f.read().strip()
        candidate = os.path.join(snapshots_dir, snapshot_hash)
        if os.path.isdir(candidate):
            return candidate

    if os.path.isdir(snapshots_dir):
        versions = [d for d in os.listdir(snapshots_dir) if os.path.isdir(os.path.join(snapshots_dir, d))]
        if versions:
            versions.sort()
            return os.path.join(snapshots_dir, versions[0])

    raise RuntimeError(f"Cached model not found: {model_id}")


def resolve_model_path(model_id: str) -> str:
    """Resolve model path: RunPod cache → local models/ dir."""
    # 1. RunPod cached volume
    try:
        path = resolve_snapshot_path(model_id)
        print(f"Using RunPod cached model: {path}")
        return path
    except (RuntimeError, ValueError):
        pass

    # 2. Local models/ directory
    local_path = os.path.join(os.path.dirname(__file__), MODEL["local_dir"], model_id.split("/")[-1])
    if os.path.isdir(local_path):
        print(f"Using local model: {local_path}")
        return local_path

    # Debug: print cache state
    print(f"Model not found: {model_id}")
    for check_dir in ["/runpod-volume", "/runpod-volume/huggingface-cache", HF_CACHE_ROOT]:
        if os.path.isdir(check_dir):
            print(f"  {check_dir}/: {os.listdir(check_dir)}")
        else:
            print(f"  {check_dir} does not exist")
    raise RuntimeError(f"Cached model not found: {model_id}")


def image_to_bytes(image: PIL.Image.Image) -> bytes:
    """Encode PIL image to JPEG bytes in memory (no disk I/O)."""
    buf = io.BytesIO()
    image.save(buf, "JPEG", quality=INFERENCE["jpeg_quality"], optimize=True, progressive=True)
    return buf.getvalue()


def check_data_format(job_input):
    # must have prompt in the input, otherwise raise error to the user
    if "prompt" in job_input:
        prompt = job_input["prompt"]
    else:
        raise ValueError("The input must contain a prompt.")
    if not isinstance(prompt, str):
        raise ValueError("prompt must be a string.")

    # optional params, make sure they are in the right format here, otherwise raise error to the user
    steps = job_input.get("steps")
    width = job_input.get("width")
    height = job_input.get("height")
    seed = job_input.get("seed")
    n_samples = job_input.get("n_samples")

    # check optional params
    if steps is not None and not isinstance(steps, int):
        raise ValueError("steps must be an integer.")
    if width is not None and not isinstance(width, int):
        raise ValueError("width must be an integer.")
    if height is not None and not isinstance(height, int):
        raise ValueError("height must be an integer.")
    if seed is not None and not isinstance(seed, int):
        raise ValueError("seed must be an integer.")
    if n_samples is not None and (not isinstance(n_samples, int) or n_samples < 1):
        raise ValueError("n_samples must be a positive integer.")

    return {
        "prompt": prompt,
        "steps": steps,
        "width": width,
        "height": height,
        "seed": seed,
        "n_samples": n_samples,
    }


class ZImage:
    def __init__(self, model_dir: str = None, model_id: str = None):
        model_id = model_id or MODEL["repo_id"]
        self.model_path = model_dir if model_dir else resolve_model_path(model_id)
        # BF16 only: FP16 overflows to NaN (black images) with this model's weight range
        self.dtype = torch.bfloat16
        self.device = "cuda"

        # default generation params (overridable per request)
        self.steps = INFERENCE["steps"]
        self.width = INFERENCE["width"]
        self.height = INFERENCE["height"]

        # load model (auto-detect FP8 checkpoints, fallback to standard from_pretrained)
        kwargs = {"torch_dtype": self.dtype}

        fp8_transformer = os.path.join(self.model_path, "transformer", "model_fp8.safetensors")
        fp8_text_encoder = os.path.join(self.model_path, "text_encoder", "model_fp8.safetensors")
        has_fp8 = os.path.exists(fp8_transformer) and os.path.exists(fp8_text_encoder)

        if has_fp8:
            kwargs["transformer"] = self._load_fp8_transformer(fp8_transformer)
            kwargs["text_encoder"] = self._load_fp8_text_encoder(fp8_text_encoder)
        else:
            if os.path.exists(fp8_transformer):
                kwargs["transformer"] = self._load_fp8_transformer(fp8_transformer)
            if os.path.exists(fp8_text_encoder):
                kwargs["text_encoder"] = self._load_fp8_text_encoder(fp8_text_encoder)

        self.pipe = ZImagePipeline.from_pretrained(self.model_path, local_files_only=True, **kwargs)
        if has_fp8:
            # FP8-loaded models use init_empty_weights (meta device).
            # After load_state_dict, most tensors are on GPU, but some buffers
            # not in the checkpoint remain on meta. Materialize those first.
            self._materialize_meta_tensors(self.pipe.transformer)
            self._materialize_meta_tensors(self.pipe.text_encoder)
            self.pipe.transformer.to(self.device, self.dtype)
            self.pipe.text_encoder.to(self.device, self.dtype)
            self.pipe.vae.to(self.device, self.dtype)
            self._remove_accelerate_hooks(self.pipe.transformer)
            self._remove_accelerate_hooks(self.pipe.text_encoder)
        else:
            self.pipe.to(self.device)

        self._quantize()

    # FP8 tensor-core GEMMs need sm89+; A100 (sm80) only emulates them.
    _FP8_MIN_CAPABILITY = (8, 9)

    def _quantize(self):
        """Quantize to FP8 when the GPU supports it, else stay BF16.

        Set via config.yaml model.quantization, or ZIT_QUANT=auto|fp8dyn|fp8w|none.
        """
        capability = torch.cuda.get_device_capability()
        mode = str(MODEL["quantization"]).lower()
        if mode == "auto":
            mode = "fp8dyn" if capability >= self._FP8_MIN_CAPABILITY else "none"

        if mode == "none":
            print(f"Model loaded (BF16, sm{capability[0]}{capability[1]})")
            return

        if mode == "fp8dyn" and capability < self._FP8_MIN_CAPABILITY:
            raise RuntimeError(f"quantization=fp8dyn needs compute capability >= 8.9, got sm{capability[0]}{capability[1]}")

        from torchao.quantization import Float8DynamicActivationFloat8WeightConfig, Float8WeightOnlyConfig, quantize_

        if mode == "fp8dyn":
            config = Float8DynamicActivationFloat8WeightConfig()
        elif mode == "fp8w":
            config = Float8WeightOnlyConfig()
        else:
            raise ValueError(f"Unknown quantization value: {mode!r}")

        quantize_(self.pipe.transformer, config)
        quantize_(self.pipe.text_encoder, config)
        print(f"Model loaded (FP8 {mode}, sm{capability[0]}{capability[1]})")

    @staticmethod
    def _remove_accelerate_hooks(module):
        """Remove accelerate's register_parameter patches left by init_empty_weights."""
        for m in module.modules():
            if "register_parameter" in m.__dict__:
                del m.__dict__["register_parameter"]

    @staticmethod
    def _materialize_meta_tensors(module):
        """Replace any remaining meta tensors with real empty tensors on CPU."""
        for submodule in module.modules():
            for name, param in list(submodule.named_parameters(recurse=False)):
                if param.device.type == "meta":
                    submodule._parameters[name] = torch.nn.Parameter(
                        torch.empty(param.shape, dtype=param.dtype, device="cpu"),
                        requires_grad=param.requires_grad,
                    )
            for name, buf in list(submodule.named_buffers(recurse=False)):
                if buf.device.type == "meta":
                    submodule._buffers[name] = torch.empty(buf.shape, dtype=buf.dtype, device="cpu")

    def _dequantize_fp8(self, checkpoint):
        """Dequantize FP8 weights on GPU and drop scale/metadata keys."""
        for k in list(checkpoint.keys()):
            if k.endswith(".weight_scale"):
                weight_key = k[: -len("_scale")]
                if weight_key in checkpoint and checkpoint[weight_key].dtype == torch.float8_e4m3fn:
                    checkpoint[weight_key] = checkpoint[weight_key].to(self.dtype) * checkpoint[k]
                del checkpoint[k]
            elif k.endswith(".comfy_quant"):
                del checkpoint[k]
        return checkpoint

    # Lock to serialize init_empty_weights which patches torch.nn.Module globally
    _init_weights_lock = __import__("threading").Lock()

    def _load_fp8_transformer(self, path):
        from accelerate import init_empty_weights

        # IO + dequantize (parallel-safe)
        checkpoint = self._dequantize_fp8(load_file(path, device="cpu"))
        converted = convert_z_image_transformer_checkpoint_to_diffusers(checkpoint=checkpoint)
        del checkpoint
        config = ZImageTransformer2DModel.load_config(os.path.join(self.model_path, "transformer"))
        # Model creation (serialized — init_empty_weights patches globals)
        with self._init_weights_lock, init_empty_weights():
            transformer = ZImageTransformer2DModel.from_config(config)
        transformer.load_state_dict(converted, assign=True)
        return transformer

    def _load_fp8_text_encoder(self, path):
        from accelerate import init_empty_weights
        from transformers import Qwen3Model

        # IO + dequantize (parallel-safe)
        checkpoint = self._dequantize_fp8(load_file(path, device="cpu"))
        checkpoint = {k.removeprefix("model."): v for k, v in checkpoint.items()}
        config = Qwen3Model.config_class.from_pretrained(os.path.join(self.model_path, "text_encoder"))
        # Model creation (serialized — init_empty_weights patches globals)
        with self._init_weights_lock, init_empty_weights():
            text_encoder = Qwen3Model(config)
        text_encoder.load_state_dict(checkpoint, assign=True)
        return text_encoder

    def inference(
        self,
        prompt,
        steps=None,
        width=None,
        height=None,
        seed=None,
        n_samples=None,
    ):
        n_samples = n_samples or 1
        results = []

        # Encode once — only the seed varies across samples.
        with torch.no_grad():
            prompt_embeds, _ = self.pipe.encode_prompt(
                prompt=prompt,
                device=self.device,
                do_classifier_free_guidance=False,
            )

        for i in range(n_samples):
            if seed is not None:
                current_seed = seed + i
            else:
                current_seed = torch.randint(0, 1000000000, (1,)).item()
            torch.manual_seed(current_seed)
            print(f"[{i + 1}/{n_samples}] seed: {current_seed}, prompt_len: {len(prompt)}")

            with torch.no_grad():
                image = self.pipe(
                    prompt_embeds=list(prompt_embeds),
                    height=self.height if height is None else height,
                    width=self.width if width is None else width,
                    num_inference_steps=self.steps if steps is None else steps,
                    guidance_scale=0.0,
                    generator=torch.Generator(self.device).manual_seed(current_seed),
                ).images[0]

            results.append(image)

        return results if n_samples > 1 else results[0]


if __name__ == "__main__":
    from config import CLIENT

    out_dir = CLIENT["output_dir"]
    zimage = ZImage()

    # simple config
    with open("test_input_simple.json") as f:
        test_input = json.load(f)["input"]

    test_input = check_data_format(test_input)

    image = zimage.inference(prompt=test_input["prompt"])
    simple_path = os.path.join(out_dir, "test_simple.jpg")
    image.save(simple_path)
    print(f"Result of simple config is saved to: {simple_path}\n")

    # complex custom config with n_samples
    with open("./test_input.json") as f:
        test_input = json.load(f)["input"]

    test_input = check_data_format(test_input)

    images = zimage.inference(
        prompt=test_input["prompt"],
        steps=test_input["steps"],
        width=test_input["width"],
        height=test_input["height"],
        seed=test_input["seed"],
        n_samples=test_input["n_samples"],
    )
    for i, img in enumerate(images if isinstance(images, list) else [images]):
        path = os.path.join(out_dir, f"test_custom_{i}.jpg")
        img.save(path)
        print(f"Result of custom config saved to: {path}")
