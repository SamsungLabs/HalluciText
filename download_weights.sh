#!/bin/bash
# Public weights into weights/. Stable Diffusion 3.5 Medium is gated: accept its license on Hugging Face and run
# `huggingface-cli login` first. The VLMs (Qwen3-VL-8B-Instruct, Qwen2.5-VL-7B-Instruct) are fetched by transformers on
# first use; the PP-OCRv5 models by paddlex.
set -e
mkdir -p weights/unit_ckpt

# SD3.5 Medium: only what UniT loads (VAE, the three text encoders and tokenizers, scheduler), about 21 GB
huggingface-cli download stabilityai/stable-diffusion-3.5-medium --local-dir weights/stable-diffusion-3.5-medium \
    --include "model_index.json" "vae/*" "text_encoder/*" "text_encoder_2/*" "text_encoder_3/*" \
              "tokenizer/*" "tokenizer_2/*" "tokenizer_3/*" "scheduler/*"

# UniT checkpoint (DiT and text spotting module), released by the UniT authors on Google Drive.
# Expected layout afterwards: weights/unit_ckpt/dit/transformer/{config.json,diffusion_pytorch_model.safetensors}
# and weights/unit_ckpt/tsm.pt; move files accordingly if the Drive folder is organised differently.
gdown --folder https://drive.google.com/drive/folders/1JJOdEgM-rdu9GYGifG4kFxKF66JMeagR -O weights/unit_ckpt

# SwinIR, the reference restorer for V-TTG (DiffBIR release)
wget -c https://huggingface.co/lxq007/DiffBIR-v2/resolve/main/realesrgan_s4_swinir_100k.pth -O weights/realesrgan_s4_swinir_100k.pth
