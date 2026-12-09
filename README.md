# HalluciText: Mitigating Text Hallucinations in Diffusion-Based Image Restoration (NeurIPS 2026)

[![NeurIPS](https://img.shields.io/badge/NeurIPS-2026-4b44ce.svg)](https://neurips.cc/virtual/2026/loc/paris/poster/155031)
[![arXiv](https://img.shields.io/badge/arXiv-2612.12446-b31b1b.svg)](https://arxiv.org/abs/2612.12446)
[![Project Page](https://img.shields.io/badge/Project-Page-blue.svg)](https://hallucitext.github.io/)

## 📰 News
- 🎉 **HalluciText** has been accepted to **NeurIPS 2026**!
- 💻 Code released.

> **HalluciText** is a training-free framework consisting of two complementary interventions: (i) **Confidence-Weighted Classifier-Free Guidance (CW-CFG)**, which concentrates guidance energy on text regions weighted by OCR confidence to improve text recall; and (ii) **VLM-Guided Test-Time Guidance (V-TTG)**, which leverages a vision-language model (VLM) to identify hallucinated regions and corrects them towards a faithful reference, improving text precision. Both operate solely on the noise prediction or latent representation, making them agnostic to the diffusion backbone and text spotting model.

<p align="center"><img src="assets/teaser.jpg" width="100%"></p>

HalluciText faithfully restores all forms of text hallucination, accurately recovering partially ("Mascarello") or entirely ("IVECO") corrupted text when low-resolution evidence is sufficient, while withholding erroneous generation where evidence is weak ("MAIRIE").

On Real-Text, applying HalluciText to UniT raises OCR-F1 from 53.74 to 57.11, while on SA-Text-Test, OCR-F1 improves 3.53 points.

| Method | Real-Text OCR-P / R / F1 ↑ | SA-Text-Test OCR-P / R / F1 ↑ |
|---|---|---|
| UniT | 69.70 / 43.73 / 53.74 | 47.08 / 22.62 / 30.56 |
| + HalluciText (PaddleOCR) | 70.97 / 46.74 / 56.36 | 50.85 / 24.52 / 33.09 |
| + HalluciText | **72.75 / 47.01 / 57.11** | **54.09 / 24.89 / 34.09** |

## Installation

```bash
uv venv --python 3.12 && source .venv/bin/activate
uv sync
uv pip install -e detectron2 --no-deps --no-build-isolation --config-settings editable_mode=compat
uv pip install -e testr --no-deps --no-build-isolation --config-settings editable_mode=compat
uv pip install cloudpickle --no-deps
```

Check the build:

```bash
python -c "import torch, detectron2; from testr.adet import _C; print(torch.__version__, torch.cuda.is_available())"
```

## Weights

```bash
# Authenticate with your HF access token (needed for SD3.5 Medium)
huggingface-cli login
# Download SD3.5 Medium, the UniT checkpoint and SwinIR into weights/
bash download_weights.sh
```

The VLMs (Qwen3-VL-8B, Qwen2.5-VL-7B) are downloaded on first use.

## Data

| dataset | source |
|---|---|
| Real-Text | [TAIR release](https://huggingface.co/datasets/Min-Jaewon/Real-Text) |
| SA-Text-Test | [TAIR release](https://huggingface.co/datasets/Min-Jaewon/SA-Text-test) |

## Inference

```bash
python val.py --config configs/hallucitext_realtext.yaml          # one GPU
bash scripts/run_val.sh configs/hallucitext_realtext.yaml 8       # 8 GPUs, then aggregation
```

Set `eval_lq_path` and `eval_gt_path` in the config first. Results and metrics are saved to `save.output_dir`. `--limit N` processes N images per shard; `--skip-existing` scores already restored images instead of regenerating them. One process needs about 40 GB of GPU memory; on smaller cards set `vlm_device: cuda:1`.

| config | paper |
|---|---|
| `unit_realtext.yaml` | UniT baseline |
| `unit_qwen3_realtext.yaml` | UniT + Qwen3-VL |
| `hallucitext_realtext.yaml` | UniT + HalluciText |
| `hallucitext_paddleocr_realtext.yaml` | UniT + HalluciText with PaddleOCR |

Settings in `data.val` (paper symbol in parentheses):

| key | meaning |
|---|---|
| `use_stcfg` | CW-CFG on or off |
| `stcfg_scale_text` (s_text), `stcfg_scale_base` (s_base) | guidance scale inside and outside text |
| `stcfg_blur_kernel` (k_blur) | blur applied to the text masks |
| `guidance_apply_range` (T_C) | denoising steps where V-TTG is active; remove to disable V-TTG |
| `reuse_mask` (K) | query the VLM every K steps |
| `guidance_scale_mse` (lambda) | V-TTG step length |
| `det_model` | `testr` (TSM) or `paddleocr` |

## PaddleOCR variant

```bash
uv pip install paddlepaddle-gpu==3.2.0 -i https://www.paddlepaddle.org.cn/packages/stable/cu126/
patch -p1 -d "$(python -c 'import paddlex, os; print(os.path.dirname(os.path.dirname(paddlex.__file__)))')" < paddlex_word_conf.patch
```

The patch makes paddlex return per-word confidences, which CW-CFG needs.

## Acknowledgements

This code builds on [UniT](https://github.com/cvlab-kaist/UniT), [TAIR / TeReDiff](https://github.com/cvlab-kaist/TAIR), [DiffBIR](https://github.com/XPixelGroup/DiffBIR), [TESTR](https://github.com/mlpc-ucsd/TESTR), [AdelaiDet](https://github.com/aim-uofa/AdelaiDet), [detectron2](https://github.com/facebookresearch/detectron2), [diffusers](https://github.com/huggingface/diffusers), [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) and [pyiqa](https://github.com/chaofengc/IQA-PyTorch).

## Citation

If you find HalluciText useful in your research, please cite our paper:

```bibtex
@inproceedings{hu2026hallucitext,
  title={HalluciText: Mitigating Text Hallucinations in Diffusion-Based Image Restoration},
  author={Hu, Zhiming and Ye, Angela and Zhang, Ran and Aumentado-Armstrong, Tristan Ty and Rangrej, Samrudhdhi B. and Ali, Faraz and Huo, Dong and Derpanis, Konstantinos and Levinshtein, Alex and Mohomed, Iqbal},
  booktitle={Advances in Neural Information Processing Systems},
  year={2026}
}
```
