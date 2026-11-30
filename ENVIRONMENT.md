# Environment Setup

## 1. Prerequisites

- The reference setup uses eight H200 GPUs; the launcher accepts 1, 2, 4, or 8 GPUs and defaults to 8.
- An NVIDIA driver from the 580 series or newer for CUDA 13; check with `nvidia-smi`.
- About 145 GB for the selected weights, plus space for dependencies, data, and generated outputs.

## 2. Install the environment

```bash
git clone https://github.com/Riga2/IndoorMem.git
cd IndoorMem

conda create --name IndoorMem --channel conda-forge python=3.11 pip ffmpeg -y
conda activate IndoorMem

python -m pip install --upgrade pip "setuptools<82" wheel packaging psutil ninja

python -m pip install torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0 \
    --index-url https://download.pytorch.org/whl/cu130

python -m pip install -r requirements.txt
MAX_JOBS=4 python -m pip install "flash-attn==2.8.3" --no-build-isolation --no-deps
```

## 3. Download the model weights

Download the required components from the official [MiniMax-H3 repository](https://huggingface.co/MiniMaxAI/MiniMax-H3/tree/main/Ref2VA). 
```bash
hf download MiniMaxAI/MiniMax-H3 --local-dir models \
    --include "Ref2VA/text_encoder/*.safetensors" \
    --include "Ref2VA/text_encoder/model.safetensors.index.json" \
    --include "Ref2VA/transformer/*.safetensors" \
    --include "Ref2VA/transformer/model.safetensors.index.json" \
    --include "Ref2VA/video_vae/source/model.safetensors" \
    --include "Ref2VA/audio_vae/model.safetensors" \
    --include "Ref2VA/processor/*" \
    --include "LICENSE"
```

Download the [IndoorMem LoRA](https://huggingface.co/JerryLee123/IndoorMem):

```bash
hf download JerryLee123/IndoorMem step-1000.safetensors --local-dir models/indoormem
```

The LoRA command expects `step-1000.safetensors` at the model repository root.
The resulting paths match `configs/default.json`:

```text
models/
  Ref2VA/
    text_encoder/          # shard index and weights
    transformer/           # shard index and weights
    video_vae/source/model.safetensors
    audio_vae/model.safetensors
    processor/
  indoormem/step-1000.safetensors
```

## 4. Verify the environment

```bash
python -m pip check
ffmpeg -version
ffprobe -version

python - <<'PY'
import torch
import indoormem.pipeline
from flash_attn import flash_attn_func

assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
with torch.no_grad():
    q = torch.randn(1, 16, 2, 64, device="cuda", dtype=torch.bfloat16)
    output = flash_attn_func(q, q, q)
    assert output.shape == q.shape and torch.isfinite(output).all().item()
print("GPU check passed:", torch.cuda.get_device_name(0))
PY
```

See [README.md](README.md) for dataset setup and inference instructions.
