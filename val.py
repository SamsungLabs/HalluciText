"""Restore a folder of LQ images with UniT (optionally with HalluciText's CW-CFG and V-TTG) and score them.
The image list is split over --num-shards processes, one per GPU; --aggregate-only merges the shard metrics."""
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import sys
import glob
import json
import random
import argparse

import numpy as np
import pyiqa
import torch
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from PIL import Image
from tqdm import tqdm
from omegaconf import OmegaConf
from accelerate.utils import set_seed
from transformers import AutoProcessor, AutoModelForImageTextToText, Qwen2_5_VLForConditionalGeneration

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import initialize
from pipelines.pipeline_unit import StableDiffusion3ControlNetPipeline
from hallucitext.guidance import vlm_initial_text_extraction

METRICS = ['psnr', 'ssim', 'lpips', 'dists', 'niqe', 'musiq', 'maniqa', 'clipiqa']
FULL_REFERENCE = ('psnr', 'ssim', 'lpips', 'dists')


def load_vlm(vlm_path, device):
    """Qwen2.5-VL goes through its own class, Qwen3-VL through the image-text-to-text auto class."""
    if 'Qwen2.5-VL' in vlm_path:
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(vlm_path, dtype=torch.bfloat16, device_map=device)
        processor = AutoProcessor.from_pretrained(vlm_path)
    else:
        model = AutoModelForImageTextToText.from_pretrained(vlm_path, dtype=torch.bfloat16, device_map=device, trust_remote_code=True)
        processor = AutoProcessor.from_pretrained(vlm_path, trust_remote_code=True)
    return model.eval(), processor


def load_swinir(ckpt_path, device):
    from model_unit.swinir import SwinIR
    model = SwinIR(
        img_size=64, patch_size=1, in_chans=3, embed_dim=180, depths=[6] * 8, num_heads=[6] * 8,
        window_size=8, mlp_ratio=2, sf=8, img_range=1.0, upsampler='nearest+conv',
        resi_connection='1conv', unshuffle=True, unshuffle_scale=8,
    )
    sd = torch.load(ckpt_path, map_location='cpu')
    if 'state_dict' in sd:
        sd = sd['state_dict']
    sd = {(k[len('module.'):] if k.startswith('module.') else k): v for k, v in sd.items()}
    model.load_state_dict(sd, strict=True)
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad = False
    print(f"-- SwinIR checkpoint: {ckpt_path} --")
    return model


def swinir_reference_latent(swinir, vae, lq_pil, device):
    """z0_ref: the SwinIR restoration of the LQ image at 512x512, encoded by the VAE."""
    lq = TF.to_tensor(lq_pil).unsqueeze(0).to(device)
    _, _, h, w = lq.shape
    lq = torch.nn.functional.pad(lq, (0, (64 - w % 64) % 64, 0, (64 - h % 64) % 64), mode='reflect')
    out = swinir(lq)[:, :, :h, :w]
    out = torch.nn.functional.interpolate(out, size=(512, 512), mode='bicubic', antialias=True).clamp(0, 1)
    latent = vae.encode(out.to(dtype=vae.dtype) * 2 - 1).latent_dist.mode()
    return (latent - vae.config.shift_factor) * vae.config.scaling_factor


def prepare_lq(lq_pil, rscale=4):
    """UniT input preprocessing: short side to at least 128 px, x4 bicubic, then round down to multiples of 8."""
    w, h = lq_pil.size
    if w < 512 // rscale or h < 512 // rscale:
        scale = (512 // rscale) / min(w, h)
        lq_pil = lq_pil.resize((int(scale * w), int(scale * h)), Image.BICUBIC)
    lq_pil = lq_pil.resize((lq_pil.size[0] * rscale, lq_pil.size[1] * rscale), Image.BICUBIC)
    return lq_pil.resize((lq_pil.size[0] // 8 * 8, lq_pil.size[1] // 8 * 8), Image.BICUBIC)


def adain_color_fix(target, source):
    """Match the per-channel mean and std of target to source (AdaIN color correction)."""
    t, s = TF.to_tensor(target), TF.to_tensor(source)
    t_mean, t_std = t.mean((1, 2), keepdim=True), (t.var((1, 2), keepdim=True) + 1e-5).sqrt()
    s_mean, s_std = s.mean((1, 2), keepdim=True), (s.var((1, 2), keepdim=True) + 1e-5).sqrt()
    return TF.to_pil_image(((t - t_mean) / t_std * s_std + s_mean).clamp(0, 1))


def aggregate_metrics(output_dir, num_shards):
    all_metrics = {m: [] for m in METRICS}
    found = 0
    for shard_idx in range(num_shards):
        path = os.path.join(output_dir, f'metrics_shard_{shard_idx}.json')
        if not os.path.exists(path):
            print(f"[Aggregate] {path} not found, skipping")
            continue
        with open(path) as f:
            shard = json.load(f)
        for m in METRICS:
            all_metrics[m].extend(shard.get(m, []))
        found += 1
    if found == 0:
        print(f"[Aggregate] no shard metrics in {output_dir}")
        return
    mean = {m: float(np.mean(v)) if v else float('nan') for m, v in all_metrics.items()}
    print(f"Aggregated over {found}/{num_shards} shards, {len(all_metrics['psnr'])} images")
    for m in METRICS:
        print(f"  {m:8s} {mean[m]:.4f}")
    with open(os.path.join(output_dir, 'metrics_aggregated.json'), 'w') as f:
        json.dump({'mean': mean, 'num_shards': found, 'total_shards': num_shards,
                   'per_metric_counts': {m: len(v) for m, v in all_metrics.items()}}, f, indent=2)


def main(cfg, args):
    val = cfg.data.val
    if cfg.init.seed is not None:
        set_seed(cfg.init.seed)
    os.makedirs(cfg.save.output_dir, exist_ok=True)
    device = torch.device('cuda')

    models = initialize.load_model(cfg)
    initialize.set_model_device(models, device)
    vlm_device = torch.device(getattr(val, 'vlm_device', None) or device)  # a second GPU keeps 48 GB cards within budget
    vlm_model, vlm_processor = load_vlm(val.vlm_model, vlm_device)
    swinir = load_swinir(cfg.ckpt.swinir_path, device) if getattr(cfg.ckpt, 'swinir_path', None) else None

    pipeline = StableDiffusion3ControlNetPipeline(
        vae=models['vae'],
        text_encoder=models['text_encoders'][0],
        text_encoder_2=models['text_encoders'][1],
        text_encoder_3=models['text_encoders'][2],
        tokenizer=models['tokenizers'][0],
        tokenizer_2=models['tokenizers'][1],
        tokenizer_3=models['tokenizers'][2],
        transformer=models['transformer'],
        scheduler=models['noise_scheduler'],
        ts_module=models['testr'],
        paddle_module=models['paddle'],
    )

    metrics = {
        'psnr': pyiqa.create_metric('psnr', test_y_channel=True, color_space='ycbcr', device=device),
        'ssim': pyiqa.create_metric('ssim', test_y_channel=True, color_space='ycbcr', device=device),
    }
    for m in METRICS[2:]:
        metrics[m] = pyiqa.create_metric(m, device=device)
    preprocess_gt = T.Compose([T.Resize((512, 512), interpolation=T.InterpolationMode.BICUBIC), T.ToTensor()])

    lq_paths = sorted(glob.glob(f'{val.eval_lq_path}/*.jpg') + glob.glob(f'{val.eval_lq_path}/*.png'))
    gt_paths = sorted(glob.glob(f'{val.eval_gt_path}/*.jpg') + glob.glob(f'{val.eval_gt_path}/*.png'))
    gt_lookup = {os.path.splitext(os.path.basename(p))[0]: p for p in gt_paths}
    total = len(lq_paths)
    lq_paths = lq_paths[args.shard_index::args.num_shards]
    random.shuffle(lq_paths)
    if args.limit:
        lq_paths = lq_paths[:args.limit]
    print(f"[Shard {args.shard_index}/{args.num_shards}] {len(lq_paths)}/{total} images")

    gt_annotations = None
    if getattr(val, 'use_gt_text', False):
        with open(val.gt_annotation_path) as f:
            gt_annotations = json.load(f)

    results = {m: [] for m in METRICS}
    for lq_path in tqdm(lq_paths, desc=f'shard {args.shard_index}'):
        img_id = os.path.splitext(os.path.basename(lq_path))[0]
        if img_id not in gt_lookup:
            print(f"[Shard {args.shard_index}] no GT for {img_id}, skipping")
            continue
        output_path = os.path.join(cfg.save.output_dir, f'{img_id}.png')
        if args.skip_existing and os.path.exists(output_path):
            restored = Image.open(output_path).convert("RGB")
        else:
            generator = None
            if cfg.init.seed is not None:
                generator = torch.Generator(device=device).manual_seed(cfg.init.seed)

            gt_texts = []
            if gt_annotations is not None and img_id in gt_annotations:
                gt_texts = [inst['text'] for inst in gt_annotations[img_id]["0"]["text_instances"]]
            if gt_texts:
                prompt = ' '.join(gt_texts)
            else:
                prompt = vlm_initial_text_extraction(lq_path, vlm_model, vlm_processor)

            lq_pil = prepare_lq(Image.open(lq_path).convert("RGB"))
            with torch.no_grad():
                z_0_swinir = swinir_reference_latent(swinir, models['vae'], lq_pil, device) if swinir is not None else None
                restored = pipeline(
                    prompt=prompt,
                    control_image=lq_pil,
                    cfg=cfg,
                    vlm_model=vlm_model,
                    vlm_processor=vlm_processor,
                    z_0_swinir=z_0_swinir,
                    num_inference_steps=val.num_inference_steps,
                    guidance_scale=val.guidance_scale,
                    generator=generator,
                    height=512,
                    width=512,
                )
            restored = adain_color_fix(restored, lq_pil)
            restored.save(output_path)

        restored_t = TF.to_tensor(restored).unsqueeze(0).to(device)
        gt_t = preprocess_gt(Image.open(gt_lookup[img_id]).convert("RGB")).unsqueeze(0).to(device)
        with torch.no_grad():
            for m in METRICS:
                score = metrics[m](restored_t, gt_t) if m in FULL_REFERENCE else metrics[m](restored_t)
                results[m].append(score.mean().item())

    print(f"[Shard {args.shard_index}/{args.num_shards}] {len(results['psnr'])} images")
    for m in METRICS:
        print(f"  {m:8s} {np.mean(results[m]) if results[m] else float('nan'):.4f}")
    metrics_path = os.path.join(cfg.save.output_dir, f'metrics_shard_{args.shard_index}.json')
    with open(metrics_path, 'w') as f:
        json.dump(results, f)
    print(f"[Shard {args.shard_index}] metrics saved to {metrics_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="UniT / HalluciText evaluation")
    parser.add_argument("--config", type=str, required=True, help="YAML config, see configs/")
    parser.add_argument("--skip-existing", action="store_true", help="score the existing output PNG instead of regenerating it")
    parser.add_argument("--shard-index", type=int, default=0, help="index of this shard (0-based)")
    parser.add_argument("--num-shards", type=int, default=1, help="total number of shards (one per GPU)")
    parser.add_argument("--aggregate-only", action="store_true", help="only merge existing shard metrics")
    parser.add_argument("--limit", type=int, default=0, help="process at most this many images of the shard (smoke tests)")
    args = parser.parse_args()
    cfg = OmegaConf.load(args.config)

    if args.aggregate_only:
        aggregate_metrics(cfg.save.output_dir, args.num_shards)
        sys.exit(0)
    if args.shard_index < 0 or args.shard_index >= args.num_shards:
        raise ValueError(f"--shard-index must be in [0, {args.num_shards}), got {args.shard_index}")
    main(cfg, args)
