#!/bin/bash
set -e

mamba create -y -n madgs python=3.10
eval "$(conda shell.bash hook)"
conda activate madgs

pip install -U pip
pip install torch==2.3.1 torchvision==0.18.1 torchaudio==2.3.1 --index-url https://download.pytorch.org/whl/cu118

pip install tqdm==4.65.0 Pillow opencv-python imageio matplotlib pyyaml plyfile kornia open3d timm==0.6.11 einops evo pymcubes

# install gaussian stuff
cd .. && mkdir -p submodules && cd submodules
if [ ! -d "diff-gaussian-rasterization" ]; then
    echo "Cloning diff-gaussian-rasterization repository..."
    git clone --recursive https://github.com/ashawkey/diff-gaussian-rasterization.git
else
    echo "diff-gaussian-rasterization repository already exists, skipping clone."
fi
pip install --no-build-isolation ./diff-gaussian-rasterization
if [ ! -d "simple-knn" ]; then
    echo "Cloning simple-knn repository..."
    git clone --recursive https://gitlab.inria.fr/bkerbl/simple-knn.git
else
    echo "simple-knn repository already exists, skipping clone."
fi
pip install --no-build-isolation ./simple-knn
cd ..

# install lietorch
pip uninstall -y setuptools
pip install setuptools==81.0.0
pip install --no-build-isolation git+https://github.com/princeton-vl/lietorch.git

# pretrained unimatch weights
if [ ! -f "unimatch/pretrained/gmflow-scale2-regrefine6-mixdata-train320x576-4e7b215d.pth" ]; then
    wget -P unimatch/pretrained https://s3.eu-central-1.amazonaws.com/avg-projects/unimatch/pretrained/gmflow-scale2-regrefine6-mixdata-train320x576-4e7b215d.pth
else
    echo "Pretrained unimatch weights already exist, skipping download."
fi
