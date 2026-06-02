# pipeline.py
from PIL import Image, ImageFilter, ImageOps, ImageDraw
import numpy as np
import torch
import clip
from typing import Optional, Union, Dict
import os
#from RealESRGAN import RealESRGAN
import huggingface_hub
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer
import base64
from io import BytesIO
from vae_class import VAE224, ConvEncoder, ConvDecoder, MHSelfAttention, ResUp
from transformers import pipeline
import time
from huggingface_hub import login
from transformers import AutoTokenizer, BitsAndBytesConfig, Gemma3ForCausalLM
from PIL import Image

# Load HuggingFace token from environment variable
hf_token = os.getenv("HUGGINGFACE_TOKEN")
if hf_token:
    login(token=hf_token)
# ---------------------------- Device ----------------------------
device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')

# ---------------------------- Models ----------------------------
# CLIP
clip_model, preprocess = clip.load("ViT-B/32", device=device)
z = torch.randn(1, 768, device=device)

pipe = pipeline("text-generation", model="google/gemma-3-1b-it", device=device, torch_dtype=torch.bfloat16)


prev_text=''
device_str = 'mps' if torch.backends.mps.is_available() else 'cpu'
def make_prompt(input):
    messages = [
        {
            "role": "system",
            "content": "You job is to act as a context maintainer for a text-to-image generation pipeline. You will receive a series of text inputs, and your task is to summarize and maintain the most relevant information from these inputs to guide the image generation process. Always prioritize new information and contradictions in the input, and ensure that the summary is concise and focused on the key details needed for generating an accurate image."
        },
        {
            "role": "user",
            "content": (
                f"Text to summarize: {input}\n"
                'Include only the summary in the output, nothing else.'
            )
        }
    ]
    return messages


# ---------------------------- Utilities ----------------------------
def summarize_text(user_input):
    global prev_text
    print(prev_text+user_input)
    messages=make_prompt(prev_text+user_input)
    outputs = pipe(messages, max_new_tokens=70)
    summary = outputs[0]["generated_text"][-1]["content"]
    print(summary)
    prev_text=summary
    return summary

def summarize_text_transformer(text):
    global prev_text
    summarizer = pipeline("summarization",model="google/flan-t5-large", device=device)
    prompt = "Summarize the following text, giving priority to new information and contradictions: " + prev_text+text
    summary = summarizer(prompt, max_length=70, min_length=10, do_sample=False)
    prev_text=summary[0]['summary_text']
    print(prev_text)
    return summary[0]['summary_text']
def get_clip_embedding(text: str) -> np.ndarray:
    tokens = clip.tokenize([text]).to(device)
    with torch.no_grad():
        embedding = clip_model.encode_text(tokens)
    return embedding.cpu().numpy().flatten()

def pil_to_base64(img_path):
    img = Image.open(img_path)
    buffered = BytesIO()
    img.save(buffered, format="PNG")
    return base64.b64encode(buffered.getvalue()).decode("utf-8")

# ---------------------------- Image Enhancements ----------------------------
try:
    import cv2
    has_cv2 = True
except ImportError:
    has_cv2 = False


def enhance_vae_image(in_path: str, scale: int = 1):
    orig = Image.open(in_path).convert("RGB")
    upscaled = orig.resize((orig.width*scale, orig.height*scale), resample=Image.LANCZOS)
    img_np = np.array(upscaled)

    if has_cv2:
        img_np = cv2.bilateralFilter(img_np, d=5, sigmaColor=30, sigmaSpace=5)
        blur = cv2.GaussianBlur(img_np, (0,0), sigmaX=1.0)
        sharp = cv2.addWeighted(img_np, 1.2, blur, -0.3, 0)
        try:
            sharp = cv2.detailEnhance(sharp, sigma_s=8, sigma_r=0.2)
        except Exception:
            pass
        noise = np.random.normal(0, 0.2, sharp.shape).astype(np.float32)  # lower variance
        sharp = np.clip(sharp.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        enhanced = Image.fromarray(sharp)
    else:
        tmp = ImageOps.autocontrast(upscaled, cutoff=2)
        enhanced = tmp.filter(ImageFilter.UnsharpMask(radius=1.5, percent=120, threshold=2))

    # Save
    enhanced_path = in_path.replace(".png",'')+'_enhanced.png'
    comp_path = "vae_output_before_after.png"
    enhanced.save(enhanced_path)

    # Comparison image
    pad = 16
    comp_w, comp_h = upscaled.width*2+pad, max(upscaled.height, enhanced.height)
    comp = Image.new("RGB", (comp_w, comp_h), (20,20,20))
    comp.paste(upscaled, (0,0))
    comp.paste(enhanced, (upscaled.width+pad, 0))
    try:
        draw = ImageDraw.Draw(comp)
        draw.rectangle([(0, comp_h-40), (upscaled.width, comp_h)], fill=(0,0,0,160))
        draw.rectangle([(upscaled.width+pad, comp_h-40), (comp_w, comp_h)], fill=(0,0,0,160))
        draw.text((10, comp_h-32), "Upscaled (baseline)", fill=(255,255,255))
        draw.text((upscaled.width+pad+10, comp_h-32), "Enhanced (refined)", fill=(255,255,255))
    except Exception:
        pass
    comp.save(comp_path)

    return enhanced_path, comp_path

import subprocess
import os

def enhance_with_codeformer(input_path, output_path="results_codeformer", fidelity=0.2):
    """
    Enhance/restore faces in an image using CodeFormer CLI.
    
    Args:
        input_path (str): Path to input image or folder.
        output_path (str): Path to save output image(s).
        fidelity (float): Fidelity parameter (0~1).
        
    Returns:
        str: Path to enhanced image (if single image).
    """
    os.makedirs(output_path, exist_ok=True)
    
    # Construct the command
    cmd = [
        "python3", "CodeFormer/inference_codeformer.py",
        "--input_path", input_path,
        "--output_path", output_path,
        "--bg_upsampler", "realesrgan",
        "--fidelity", str(fidelity)
    ]
    
    # Run CodeFormer
    subprocess.run(cmd, check=True)
    
    # If single image, return its path
    if os.path.isfile(input_path):
        base_name = os.path.basename(input_path)
        return os.path.join(os.path.join(output_path,'final_results'),base_name)
    return output_path

# ---------------------------- Full Pipeline ----------------------------
import time
from typing import Dict
from PIL import Image
import torch

def generate_and_upscale(vae_model, text: str, latent_dim: int = 768) -> Dict[str, str]:
    timings = {}
    total_start = time.time()

    # Step 1: Summarize text
    t0 = time.time()
    summary_text = summarize_text(text)
    #conversation_history.append(summary_text)
    timings["summarize_text"] = time.time() - t0

    # Step 2: Get CLIP embedding
    t0 = time.time()
    clip_emb = get_clip_embedding(summary_text)
    clip_tensor = torch.tensor(clip_emb, dtype=torch.float32, device=device).reshape(1, -1)
    timings["clip_embedding"] = time.time() - t0

    # Step 3: Sample from VAE
    t0 = time.time()
    #z = torch.randn(1, latent_dim, device=device)
    samples = vae_model.sample(z=z, cond=clip_tensor)
    samples = samples[:, :, 16:240, 16:240]
    img_arr = ((samples[0].cpu() + 1) * 127.5).clamp(0, 255).byte().permute(1, 2, 0).numpy()
    sample_img = Image.fromarray(img_arr)
    vae_path = "vae_output.png"
    sample_img.save(vae_path)
    timings["vae_sampling"] = time.time() - t0

    # Step 4: Enhance VAE image
    t0 = time.time()
    enhanced_path, comp_path = enhance_vae_image(vae_path)
    timings["enhance_vae_image"] = time.time() - t0

    # Step 5: Upscale with CodeFormer
    t0 = time.time()
    upscaled_path = enhance_with_codeformer(enhanced_path)
    timings["codeformer_upscale"] = time.time() - t0

    # Total time
    timings["total_time"] = time.time() - total_start

    print("\n--- Timing Summary ---")
    for step, duration in timings.items():
        print(f"{step:25s}: {duration:.3f} sec")
    print("----------------------\n")

    return {
        "upscaled": upscaled_path,
    }
def clear_history():
    global prev_text, z
    z = torch.randn(1, 768, device=device)
    prev_text = ""
#enhanced_path, comp_path = enhance_vae_image('vae_output.png')
#upscaled_path = enhance_with_codeformer('vae_output_enhanced.png')