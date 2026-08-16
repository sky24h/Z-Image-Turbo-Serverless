import argparse
import json
import os

import requests

from config import CLIENT
from crypto_util import decrypt_bytes, encrypt_text

MAX_RETRIES = CLIENT["max_retries"]
BASE_TIMEOUT = CLIENT["base_timeout"]  # cold start + single image
PER_IMAGE_TIMEOUT = CLIENT["per_image_timeout"]  # extra time per additional image


def send_with_retry(endpoint_url, payload):
    raw = payload.get("input", payload)
    n_samples = raw.get("n_samples", 1) or 1
    timeout = BASE_TIMEOUT + PER_IMAGE_TIMEOUT * max(0, n_samples - 1)

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            print(f"Attempt {attempt}/{MAX_RETRIES} → {endpoint_url} (timeout={timeout}s, n_samples={n_samples})...")
            resp = requests.post(endpoint_url, json=payload, timeout=timeout)
            resp.raise_for_status()
            return resp.json()
        except requests.exceptions.Timeout:
            print(f"  Timed out after {timeout}s, retrying...")
        except requests.exceptions.RequestException as e:
            print(f"  Request failed: {e}, retrying...")
    raise RuntimeError(f"All {MAX_RETRIES} attempts failed")


def save_results(result):
    """Handle both single image and multi-image (n_samples) responses."""
    items = result if isinstance(result, list) else [result]
    for item in items:
        if "error" in item:
            print(f"Error: {item['error']}")
            return
        save_path = os.path.join(CLIENT["output_dir"], item["filename"])
        with open(save_path, "wb") as f:
            f.write(decrypt_bytes(item["data"]))
        print(f"Image saved to {save_path}")


def main():
    parser = argparse.ArgumentParser(description="Call a deployed Z-Image-Turbo endpoint over HTTP (Modal)")
    parser.add_argument("input_file", nargs="?", default="test_input.json", help="JSON input file (default: test_input.json)")
    parser.add_argument("--url", default=CLIENT["endpoint_url"], help="Endpoint URL (default: client.endpoint_url or $ENDPOINT_URL)")
    args = parser.parse_args()

    if not args.url:
        parser.error("No endpoint URL. Pass --url, set ENDPOINT_URL, or fill in client.endpoint_url in config.yaml.")

    with open(args.input_file) as f:
        payload = json.load(f)

    # Encrypt prompt before sending
    raw = payload.get("input", payload)
    raw["prompt"] = encrypt_text(raw["prompt"])

    result = send_with_retry(args.url, payload)

    if isinstance(result, dict) and "error" in result:
        print(f"Error: {result['error']}")
        return

    save_results(result)


if __name__ == "__main__":
    main()
