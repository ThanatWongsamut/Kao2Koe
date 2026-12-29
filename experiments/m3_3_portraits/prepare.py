"""Run on a fresh Colab GPU via colab exec -f. Only downloads the pinned base release."""
import os
import shutil
import subprocess
import sys

import torch

print(sys.version, torch.__version__, torch.cuda.get_device_name(0),
      round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1), 'GiB VRAM',
      round(shutil.disk_usage('/content').free / 2**30, 1), 'GiB disk free', flush=True)
if shutil.disk_usage('/content').free < 60 * 2**30:
    raise RuntimeError('Not enough runtime disk for Qwen-Image')
subprocess.run([sys.executable, '-m', 'pip', 'install', '--disable-pip-version-check', '-q',
                'diffusers==0.37.1', 'transformers==4.57.6', 'accelerate==1.13.0',
                'huggingface_hub==0.36.2', 'sentencepiece', 'safetensors'], check=True)
os.environ.update(HF_HUB_DISABLE_IMPLICIT_TOKEN='1', HF_HUB_DISABLE_PROGRESS_BARS='1',
                  HF_HUB_DOWNLOAD_TIMEOUT='120', HF_XET_HIGH_PERFORMANCE='1')
subprocess.run([sys.executable, '-u', '-c', """
from huggingface_hub import snapshot_download
print('Downloading Qwen-Image', flush=True)
print(snapshot_download('Qwen/Qwen-Image', revision='75e0b4be04f60ec59a75f475837eced720f823b6',
                        local_dir='/content/qwen33', max_workers=4, token=False))
"""], check=True)
