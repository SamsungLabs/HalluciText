"""Load the UniT inference stack: SD3.5 VAE, text encoders, tokenizers and scheduler, the UniT DiT and its text
spotting module (TSM), and PaddleOCR when it replaces the TSM."""
import os

import torch
from diffusers import AutoencoderKL, FlowMatchEulerDiscreteScheduler
from diffusers.training_utils import cast_training_params
from transformers import CLIPTextModelWithProjection, CLIPTokenizer, T5EncoderModel, T5TokenizerFast

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
TESTR_CONFIG = os.path.join(REPO_ROOT, 'testr', 'configs', 'TESTR', 'TESTR_R_50_Polygon.yaml')


def load_model(cfg):
    sd3 = cfg.ckpt.sd3_path
    models = {}

    vae = AutoencoderKL.from_pretrained(sd3, subfolder="vae")
    vae.requires_grad_(False)
    models['vae'] = vae
    models['noise_scheduler'] = FlowMatchEulerDiscreteScheduler.from_pretrained(sd3, subfolder="scheduler")
    models['tokenizers'] = [
        CLIPTokenizer.from_pretrained(sd3, subfolder="tokenizer"),
        CLIPTokenizer.from_pretrained(sd3, subfolder="tokenizer_2"),
        T5TokenizerFast.from_pretrained(sd3, subfolder="tokenizer_3"),
    ]
    text_encoders = [
        CLIPTextModelWithProjection.from_pretrained(sd3, subfolder="text_encoder"),
        CLIPTextModelWithProjection.from_pretrained(sd3, subfolder="text_encoder_2"),
        T5EncoderModel.from_pretrained(sd3, subfolder="text_encoder_3"),
    ]
    for text_encoder in text_encoders:
        text_encoder.requires_grad_(False)
        text_encoder.eval()
    models['text_encoders'] = text_encoders

    from model_unit.transformer_sd3 import SD3Transformer2DModel
    transformer = SD3Transformer2DModel.from_pretrained_local(cfg.ckpt.dit_path, subfolder="transformer", cfg=cfg)
    transformer.requires_grad_(False)
    models['transformer'] = transformer
    print(f"-- DiT checkpoint: {cfg.ckpt.dit_path} --")

    det_model = getattr(cfg.data.val, 'det_model', 'testr')
    models['testr'] = load_tsm(cfg.ckpt.tsm_path) if det_model == 'testr' else None
    models['paddle'] = load_paddleocr(cfg.data.val) if det_model == 'paddleocr' else None
    return models


def load_tsm(ckpt_path):
    from testr.adet.modeling.transformer_detector import TransformerDetector
    from testr.adet.config import get_cfg
    config_testr = get_cfg()
    config_testr.merge_from_file(TESTR_CONFIG)
    config_testr.freeze()
    detector = TransformerDetector(config_testr)
    ckpt = torch.load(ckpt_path, map_location="cpu")
    load_result = detector.load_state_dict(ckpt["ts_module"], strict=False)
    print(f"-- TSM checkpoint: {ckpt_path} (missing keys: {load_result.missing_keys}) --")
    return detector.eval()


def load_paddleocr(val_cfg):
    from paddleocr import PaddleOCR
    kwargs = dict(
        lang='en',
        text_recognition_model_name="PP-OCRv5_server_rec",
        text_detection_model_name="PP-OCRv5_server_det",
        device="gpu",
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        return_word_box=True,
    )
    if getattr(val_cfg, 'rec_model_pth', None):
        kwargs['text_recognition_model_dir'] = val_cfg.rec_model_pth
    if getattr(val_cfg, 'det_model_pth', None):
        kwargs['text_detection_model_dir'] = val_cfg.det_model_pth
    return PaddleOCR(**kwargs)


def set_model_device(models, device, weight_dtype=torch.float16):
    """Move every module to the GPU in fp16, then put the TSM back to fp32 (its deformable attention has no fp16 path)."""
    for name, model in models.items():
        if isinstance(model, torch.nn.Module):
            models[name] = model.to(device, dtype=weight_dtype)
        elif isinstance(model, list) and name == 'text_encoders':
            models[name] = [m.to(device, dtype=weight_dtype) for m in model]
    fp32_models = [models['transformer']] + ([models['testr']] if models['testr'] is not None else [])
    cast_training_params(fp32_models, dtype=torch.float32)
    return weight_dtype
