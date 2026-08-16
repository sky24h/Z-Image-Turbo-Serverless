import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["CUDA_MODULE_LOADING"] = "LAZY"
os.environ["SAFETENSORS_FAST_GPU"] = "1"

import signal

import runpod

from config import RUNPOD
from crypto_util import encrypt_bytes, try_decrypt_text
from inference_util import ZImage, check_data_format, image_to_bytes

model = ZImage()
timeout_s = RUNPOD["request_timeout"]


def encode_image(img, idx):
    return {"filename": f"output_{idx}.jpg", "data": encrypt_bytes(image_to_bytes(img))}


def handle_timeout(signum, frame):
    # raise an error when timeout, so that the serverless function will be terminated to avoid extra cost
    raise TimeoutError("Request Timeout! Please check the log for more details.")


def text2video(job):
    try:
        signal.signal(signal.SIGALRM, handle_timeout)
        signal.alarm(timeout_s)
        job_input = job["input"]
        job_input = check_data_format(job_input)
        job_input["prompt"] = try_decrypt_text(job_input["prompt"])
        print("prompt length: {}".format(len(job_input["prompt"])))
        result = model.inference(
            prompt=job_input["prompt"],
            steps=job_input["steps"],
            width=job_input["width"],
            height=job_input["height"],
            seed=job_input["seed"],
            n_samples=job_input["n_samples"],
        )
        images = result if isinstance(result, list) else [result]
        encoded = [encode_image(img, i) for i, img in enumerate(images)]
        return encoded if len(encoded) > 1 else encoded[0]
    except Exception as e:
        import traceback

        traceback.print_exc()
        return {"error": f"Something went wrong, error message: {e}"}
    finally:
        signal.alarm(0)


runpod.serverless.start({"handler": text2video})
