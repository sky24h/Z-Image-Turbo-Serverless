import modal

from config import MODAL, MODEL

MODELS_DIR = MODAL["models_dir"]
HF_REPO_ID = MODEL["repo_id"]

app = modal.App(MODAL["app_name"])


def download_model():
    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id=HF_REPO_ID,
        local_dir=MODELS_DIR,
        local_dir_use_symlinks=False,
    )


image = (
    modal.Image.debian_slim(python_version="3.12")
    .env(
        {
            "HF_HUB_DOWNLOAD_TIMEOUT": "600",
            "SAFETENSORS_FAST_GPU": "1",
            "TORCHINDUCTOR_COMPILE_THREADS": "1",
        }
    )
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install(
        "torch==2.10.0",
        "torchvision==0.25.0",
        "diffusers==0.37.1",
        "transformers==4.57.1",
        "huggingface_hub==0.35.1",
        "accelerate>=0.27.2",
        "safetensors",
        "Pillow",
        "fastapi[standard]",
        "torchao==0.16.0",
        "cryptography>=44.0.0",
        "pyyaml>=6.0",
        extra_index_url="https://download.pytorch.org/whl/cu128",
    )
    # Baked (copy=True) so app.py can import config inside the build container;
    # must precede run_function. Editing config.yaml re-runs the model bake.
    .add_local_file("config.py", "/root/config.py", copy=True)
    .add_local_file("config.yaml", "/root/config.yaml", copy=True)
    # Bake models into image — no volume read on cold start
    .run_function(download_model, secrets=[modal.Secret.from_name(MODAL["hf_secret"])], timeout=900)
    .add_local_file("inference_util.py", "/root/inference_util.py")
    .add_local_file("crypto_util.py", "/root/crypto_util.py")
)

with image.imports():
    from crypto_util import encrypt_bytes, try_decrypt_text
    from inference_util import ZImage, check_data_format, image_to_bytes


@app.cls(
    image=image,
    gpu=MODAL["gpu"],
    timeout=MODAL["timeout"],
    scaledown_window=MODAL["scaledown_window"],
    enable_memory_snapshot=True,
    experimental_options={"enable_gpu_snapshot": True},
    secrets=[modal.Secret.from_name(MODAL["encryption_secret"])],
)
class Inference:
    @modal.enter(snap=True)
    def load_model(self):
        import os

        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

        self.model = ZImage(model_dir=MODELS_DIR)

        print("Warming up...")
        self.model.inference(prompt="warmup", steps=4, width=640, height=480, seed=0)
        print("Warmup done, snapshotting.")

    @modal.fastapi_endpoint(method="POST", docs=True)
    def generate(self, request: dict):
        try:
            # Compatible with RunPod format {"input": {...}} and direct format {...}
            raw = request.get("input", request)
            job_input = check_data_format(raw)
            job_input["prompt"] = try_decrypt_text(job_input["prompt"])
            print("prompt length: {}".format(len(job_input["prompt"])))

            result = self.model.inference(
                prompt=job_input["prompt"],
                steps=job_input["steps"],
                width=job_input["width"],
                height=job_input["height"],
                seed=job_input["seed"],
                n_samples=job_input["n_samples"],
            )

            def encode(img, idx):
                return {"filename": f"output_{idx}.jpg", "data": encrypt_bytes(image_to_bytes(img))}

            images = result if isinstance(result, list) else [result]
            encoded = [encode(img, i) for i, img in enumerate(images)]
            return encoded if len(encoded) > 1 else encoded[0]
        except Exception as e:
            return {"error": f"Something went wrong: {e}"}
