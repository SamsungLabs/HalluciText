"""HalluciText building blocks: CW-CFG guidance map, V-TTG latent mask, and the two VLM calls
(initial transcription of the LQ image, distorted-region query on the annotated prediction)."""
import os
import re

import cv2
import numpy as np
import torch
from PIL import ImageDraw, ImageFont
from qwen_vl_utils import process_vision_info

FONT_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'NotoSerifSC-Regular.ttf')

QUALITY_PROMPT = (
    "You are given an image with labeled text regions. Each region is outlined "
    "with a green polygon and labeled with its index number.\n\n"
    "{region_list_line}"
    "For each region, examine whether the text appears clearly formed, legible, "
    "and correctly spelled. Identify regions where the text looks distorted, "
    "hallucinated, misspelled, or incorrectly rendered.\n\n"
    "Output ONLY a comma-separated list of the index numbers of distorted regions. "
    "If all regions look correct, output NONE."
)


def vlm_generate(model, processor, messages, max_new_tokens):
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(text=[text], images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt")
    inputs = inputs.to(model.device)
    generated_ids = model.generate(**inputs, max_new_tokens=max_new_tokens)
    generated_ids_trimmed = [out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)]
    return processor.batch_decode(generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]


def vlm_initial_text_extraction(image_path, model, processor):
    """Transcribe the English text in the LQ image; this is the DiT prompt for the whole denoising run."""
    messages = [{
        "role": "user",
        "content": [
            {"type": "image", "image": f"{image_path}"},
            {"type": "text", "text": "OCR this image and transcribe only the English text."},
        ],
    }]
    return vlm_generate(model, processor, messages, max_new_tokens=128).replace('\n', "")


def draw_labeled_polygons(pil_image, polygons, texts):
    """Draw each polygon in green with an "idx: text" tag above its top-left corner (modifies pil_image)."""
    try:
        font = ImageFont.truetype(FONT_PATH, 11)
    except OSError:
        print(f"font not loaded: {FONT_PATH}")
        font = ImageFont.load_default()
    draw = ImageDraw.Draw(pil_image)
    for polygon, _ in zip(polygons, texts):
        draw.polygon(polygon.cpu().numpy().astype(np.int32).tolist(), outline=(0, 255, 0), width=2)

    for idx, (polygon, text) in enumerate(zip(polygons, texts)):
        pts = polygon.reshape(-1, 2).cpu().numpy().astype(np.int32)
        label = f"{idx}: {text}"
        bbox = font.getbbox(label)
        b_width = bbox[2] - bbox[0]
        b_height = bbox[3] - bbox[1] + 2
        x_min, y_min = pts[:, 0].min(), pts[:, 1].min()
        draw.rectangle([x_min, max(y_min - b_height, 0), x_min + b_width, y_min + 2], fill=(0, 255, 0))
        draw.text((x_min, max(y_min - b_height - 1, 0)), label, fill=(0, 0, 0), font=font)
    return pil_image


def vlm_quality_assessment(annotated_image, texts, vlm_model, vlm_processor):
    """Ask the VLM which labeled regions look distorted; returns the list of flagged region indices."""
    region_list = ", ".join([f'{i}: "{t}"' for i, t in enumerate(texts)])
    instruction = QUALITY_PROMPT.format(region_list_line=f"The labeled regions are: {region_list}\n\n")
    messages = [{
        "role": "user",
        "content": [
            {"type": "image", "image": annotated_image},
            {"type": "text", "text": instruction},
        ],
    }]
    response = vlm_generate(vlm_model, vlm_processor, messages, max_new_tokens=64).strip()
    if "NONE" in response.upper():
        return []
    return [int(x) for x in re.findall(r'\d+', response) if int(x) < len(texts)]


def polygons_to_latent_mask(polygons, indices, img_size=512, latent_size=64):
    """Rasterize the selected polygons at pixel resolution and downsample to a binary latent-space mask."""
    mask_pixel = np.zeros((img_size, img_size), dtype=np.float32)
    for idx in indices:
        if idx < len(polygons):
            pts = polygons[idx].reshape(-1, 2).cpu().numpy().astype(np.int32)
            cv2.fillPoly(mask_pixel, [pts], 1.0)
    mask_latent = cv2.resize(mask_pixel, (latent_size, latent_size), interpolation=cv2.INTER_AREA)
    return (mask_latent > 0.01).astype(np.float32)


def build_stcfg_guidance_map(polygons, confidences, scale_text, scale_base, latent_size, img_size=512,
                             blur_kernel=5, device='cuda', dtype=torch.float16):
    """CW-CFG guidance map S (Eq. 3): s_base everywhere, s_base + c_j (s_text - s_base) inside polygon j
    (max over overlaps), Gaussian-blurred and area-downsampled to the latent grid. Returns [1, 1, H, W]."""
    if len(polygons) == 0:
        scale_map = np.full((latent_size, latent_size), scale_base, dtype=np.float32)
        return torch.from_numpy(scale_map).to(device=device, dtype=dtype).unsqueeze(0).unsqueeze(0)

    scale_map = np.full((img_size, img_size), scale_base, dtype=np.float32)
    for polygon, confidence in zip(polygons, confidences):
        mask = np.zeros((img_size, img_size), dtype=np.float32)
        pts_int = polygon.reshape(-1, 2).cpu().numpy().astype(np.int32)
        cv2.fillPoly(mask, [pts_int], 1.0)
        effective_text_scale = scale_base + confidence * (scale_text - scale_base)
        scale_map[mask > 0] = np.maximum(scale_map[mask > 0], effective_text_scale)

    if blur_kernel > 0 and blur_kernel % 2 == 1:
        scale_map = cv2.GaussianBlur(scale_map, (blur_kernel, blur_kernel), 0)

    scale_map_latent = cv2.resize(scale_map, (latent_size, latent_size), interpolation=cv2.INTER_AREA)
    return torch.from_numpy(scale_map_latent).to(device=device, dtype=dtype).unsqueeze(0).unsqueeze(0)
