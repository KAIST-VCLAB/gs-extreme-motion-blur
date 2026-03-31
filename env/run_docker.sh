#!/bin/bash

# assume this script location is CODE_ROOT/env/run_docker.sh
CODE_ROOT_DIR="$(dirname -- "$(dirname -- "$(realpath -- "$0")")")"

docker run -dti \
--name madgs \
--net=host \
--ipc=host \
--gpus all \
-e NVIDIA_DRIVER_CAPABILITIES=all \
-v "$CODE_ROOT_DIR":/root/code \
-w /root/code \
nvidia/cuda:11.8.0-cudnn8-devel-ubuntu22.04
