#!/bin/bash
# Image name comes from config.yaml (runpod.docker_image)
cd "$(dirname "$0")/.." || exit 1
docker_image_name=$(uv run python -c "import config; print(config.RUNPOD['docker_image'])")

docker build . --tag="$docker_image_name"
docker push "$docker_image_name"
