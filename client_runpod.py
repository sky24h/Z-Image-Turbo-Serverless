import json
import os
import time

import runpod

from config import CLIENT
from crypto_util import decrypt_bytes, encrypt_text

time_out = CLIENT["base_timeout"]

with open("test_input.json") as f:
    test_input = json.load(f)["input"]

test_input["prompt"] = encrypt_text(test_input["prompt"])


def decode_data(data, save_path):
    with open(save_path, "wb") as fh:
        fh.write(decrypt_bytes(data))


# Credentials come from the environment / .env — never commit them
runpod.api_key = os.environ.get("RUNPOD_API_KEY", "")
endpoint_id = os.environ.get("RUNPOD_ENDPOINT_ID", "")
if not runpod.api_key or not endpoint_id:
    raise SystemExit("Set RUNPOD_API_KEY and RUNPOD_ENDPOINT_ID (in .env or the environment).")
endpoint = runpod.Endpoint(endpoint_id)

# Send the request to the endpoint
print("Sending request...")
run_request = endpoint.run(test_input)
result = run_request
print("Got response!", result.status())

time_waited = 0
if run_request.status() == "IN_QUEUE" or result.status() == "IN_PROGRESS":
    while True:
        print(f"Waiting for completion... ({time_waited}/{time_out})")
        time.sleep(5)
        time_waited += 5
        if run_request.status() == "COMPLETED":
            print("Generation completed successfully!")
            output = run_request.output()
            # Handle both single image (dict) and multiple images (list)
            images = output if isinstance(output, list) else [output]
            for img in images:
                filename = img["filename"]
                save_path = os.path.join(CLIENT["output_dir"], filename)
                decode_data(img["data"], save_path)
                print("Saved to " + save_path)
            break
        elif run_request.status() == "FAILED":
            print("Generation failed after starting :")
            print(run_request._fetch_job()["error"])
            break
        elif time_waited > time_out:
            print("Timeout !")
            break
else:
    print("Generation failed before starting :")
    print(run_request._fetch_job()["error"])
