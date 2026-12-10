#!/usr/bin/env bash
# Dependencies for MOCA (Python 3.10, CUDA 12.x). Run inside a fresh environment:
#   conda create -n moca python=3.10 -y && conda activate moca && bash install.sh
set -e

# PyTorch 2.5.1
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124

# Diffusers (transformer building blocks of the flow model)
pip install diffusers==0.33.0

# torch-cluster (farthest point sampling inside the Hunyuan3D-2 ShapeVAE)
pip install ninja
pip install torch-cluster -f https://data.pyg.org/whl/torch-2.5.1+cu124.html

# PyTorch3D (Chamfer distance, ICP)
pip install https://dl.fbaipublicfiles.com/pytorch3d/packaging/wheels/py310_cu121_pyt251/pytorch3d-0.7.8-cp310-cp310-linux_x86_64.whl

# FlashAttention 2.7.4 (works with PyTorch 2.5)
pip install https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1+cu12torch2.5cxx11abiFALSE-cp310-cp310-linux_x86_64.whl

# Lightning
pip install lightning==2.5.2

# Remaining dependencies
pip install -r requirements.txt
