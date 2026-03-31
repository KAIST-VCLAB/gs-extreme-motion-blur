#!/bin/bash
apt update && apt install -y --no-install-recommends git wget
echo "" >> /etc/profile && echo "umask 0" >> /etc/profile
echo "" >> $HOME/.bashrc && echo "umask 0" >> $HOME/.bashrc

apt update && apt install -y --no-install-recommends \
    pkg-config \
    libglvnd-dev \
    libgl1-mesa-dev \
    libegl1-mesa-dev \
    libglu1-mesa-dev \
    libgles2-mesa-dev \
    mesa-utils

wget -O Miniforge3.sh "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-$(uname)-$(uname -m).sh"
bash Miniforge3.sh -b -p "${HOME}/conda"
source "${HOME}/conda/etc/profile.d/conda.sh"
source "${HOME}/conda/etc/profile.d/mamba.sh"
conda activate
conda init bash
rm -r Miniforge3.sh

echo "Install complete. Close this shell and re-open the shell."
