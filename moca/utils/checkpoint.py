import logging
import random
import os

import numpy as np
import torch
from huggingface_hub import hf_hub_download

logger = logging.getLogger("Utils")

# Hugging Face model repository with the released weights. The MOCA-Benchmark data is
# in the dataset repository of the same name (huggingface.co/datasets/gradient-spaces/MOCA).
MOCA_HF_REPO = "gradient-spaces/MOCA"
MOCA_DEFAULT_CKPT = "MOCA_base.ckpt"


def download_moca_checkpoint(filename: str = MOCA_DEFAULT_CKPT, local_dir: str = "./weights",
                             repo_id: str = MOCA_HF_REPO) -> str:
    """Return the local path of a released MOCA checkpoint, downloading it if needed."""
    os.makedirs(local_dir, exist_ok=True)  # Ensure the directory exists
    ckpt_path = os.path.join(local_dir, filename)
    if not os.path.exists(ckpt_path):
        hf_hub_download(repo_id=repo_id, filename=filename, local_dir=local_dir)
    return ckpt_path

# RNG State Saving and Loading

def get_rng_state():
    """Get the RNG state."""
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all(),
    }

def set_rng_state(state: dict):
    """Set the RNG state."""
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    cuda_states_num = len(torch.cuda.get_rng_state_all())
    if len(state["torch_cuda"]) != cuda_states_num:
        print(
            f"Warning: Expected {cuda_states_num} CUDA states, but found {len(state['torch_cuda'])} in checkpoint."
        )
        used_state_num = min(cuda_states_num, len(state["torch_cuda"]))
    else:
        used_state_num = cuda_states_num
    torch.cuda.set_rng_state_all(state["torch_cuda"][:used_state_num])
    print("RNG state restored from checkpoint.")
