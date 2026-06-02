# Torch & Deep Learning
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
import torchvision.utils as vutils
from torch.utils.data import DataLoader, Dataset

# Image Processing
import os
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2

# Text Processing
import numpy as np
from sklearn.decomposition import PCA
import gensim.downloader as api

# Miscellaneous
import json
# Device Configuration
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

# Hyperparameters
latent_dim = 768
text_embed_dim = 256  
image_size = 64
batch_size = 16
lr_d = 0.00005
lr_g = 0.0002
beta1 = 0.0
epochs = 50
betas = (0.0, 0.9)
# Dataset Paths
repo_dir = os.path.dirname(os.path.abspath(__file__))
dataset_root = os.path.join(repo_dir, "dataset")
image_dir = os.path.join(dataset_root, "images")
text_dir = os.path.join(dataset_root, "captions")

# Lazy-initialized text models (CLIP + summarizer)
clip_model = None
preprocess = None
summarizer = None

import clip
from transformers import pipeline
import joblib

def init_text_models(device_override=None):
    """Initialize CLIP and summarization models. Call once before embeddings.

    Returns (clip_model, preprocess, summarizer)
    """
    global clip_model, preprocess, summarizer, device
    if device_override is not None:
        device = device_override
    if clip_model is None:
        clip_model, preprocess = clip.load("ViT-B/32", device=device)
    if summarizer is None:
        summarizer = pipeline("summarization", device=0 if str(device).startswith("mps") else -1)
    return clip_model, preprocess, summarizer

def summarize_text(text, max_length=70):
    """Summarizes text using a transformer model. Initializes models if needed."""
    if summarizer is None:
        init_text_models()
    summary = summarizer(text, max_length=max_length, min_length=10, do_sample=False)
    return summary[0]["summary_text"]

def get_clip_embedding(text):
    """Convert text to a CLIP-based embedding. Initializes models if needed."""
    if clip_model is None:
        init_text_models()
    text = summarize_text(text)
    text_tokens = clip.tokenize([text]).to(device)
    with torch.no_grad():
        text_embedding = clip_model.encode_text(text_tokens)
    return text_embedding.cpu().numpy().flatten()
# Image transformations using Albumentations
transform = A.Compose([
    A.Resize(224, 224),  # step 1: normalize input size
    A.PadIfNeeded(
        min_height=256, 
        min_width=256,
        border_mode=0,             # constant padding
        value=(255, 255, 255),     # white pixels
        position='center'          # keep image centered
    ),
    A.HorizontalFlip(p=0.5),
    A.RandomBrightnessContrast(p=0.2),
    A.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
    ToTensorV2()
])

def load_image_text_pairs(image_dir=image_dir, text_dir=text_dir, limit=None, verbose=False):
    """Loads image-text pairs from the dataset directories.

    Args:
        image_dir: path to images
        text_dir: path to text captions
        limit: optional max number of files to process
        verbose: print progress

    Returns:
        pairs: list of (image_path, caption)
        captions: list of caption strings
    """
    if not os.path.isdir(image_dir):
        raise FileNotFoundError(f"Image directory not found: {image_dir}")
    if not os.path.isdir(text_dir):
        raise FileNotFoundError(f"Text directory not found: {text_dir}")

    pairs, captions = [], []
    count = 0
    filenames = os.listdir(image_dir)
    if limit is not None:
        filenames = filenames[:limit]
    for filename in filenames:
        if verbose and count % 100 == 0:
            print("Loading image ", count)
        count += 1
        if filename.lower().endswith((".jpg", ".jpeg", ".png")):
            image_id = os.path.splitext(filename)[0]
            text_file = os.path.join(text_dir, image_id + ".txt")
            if os.path.exists(text_file):
                with open(text_file, "r", encoding="utf-8") as f:
                    caption = f.read().strip()
                image_path = os.path.join(image_dir, filename)
                captions.append(caption)
                pairs.append((image_path, caption))
    return pairs, captions


def compute_clip_embeddings(captions):
    """Compute CLIP embeddings for a list of captions. Returns a NumPy array."""
    embeddings = [get_clip_embedding(c) for c in captions]
    return np.array(embeddings)


def reduce_dimensionality(X, n_components=256, save_path=None):
    """Reduce embeddings using PCA and optionally save the PCA model."""
    pca = PCA(n_components=n_components)
    reduced = pca.fit_transform(X)
    if save_path:
        joblib.dump(pca, save_path)
    return reduced, pca


# Dataset class
class CustomDataset(Dataset):
    def __init__(self, image_caption_pairs, text_embeddings, transform=None):
        self.image_caption_pairs = image_caption_pairs
        self.text_embeddings = text_embeddings
        self.transform = transform

    def __len__(self):
        return len(self.image_caption_pairs)

    def __getitem__(self, idx):
        img_path, _ = self.image_caption_pairs[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image=np.array(image))["image"]
        text_embedding = torch.tensor(self.text_embeddings[idx], dtype=torch.float32)
        return image, text_embedding


def build_tensors_from_pairs(image_caption_pairs, text_embeddings, transform=transform, batch_size=32, shuffle=True):
    """Create a DataLoader from pairs+embeddings and return concatenated tensors.

    Returns (images_tensor, embeddings_tensor)
    """
    dataset = CustomDataset(image_caption_pairs, text_embeddings, transform=transform)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
    all_images = []
    all_embeddings = []
    for img, emb in dataloader:
        all_images.append(img)
        all_embeddings.append(emb)
    images_tensor = torch.cat(all_images, dim=0)
    embeddings_tensor = torch.cat(all_embeddings, dim=0)
    return images_tensor, embeddings_tensor


def save_tensors(path, images_tensor, embeddings_tensor):
    torch.save({"images": images_tensor, "embeddings": embeddings_tensor}, path)


import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

def make_edge_mask(H, W, r_y=0.25, r_x=0.18, power=2.0):
    yy, xx = torch.meshgrid(
        torch.linspace(-1, 1, H),
        torch.linspace(-1, 1, W),
        indexing="ij"
    )
    
    # Ellipse equation
    d = (yy / r_y) ** 2 + (xx / r_x) ** 2
    
    # Inside ellipse: scale 0 at center to 1 at boundary, outside clipped to 1
    mask = torch.clamp(d, 0.0, 1.0)  # values inside [0,1], outside remains 1
    mask = mask ** power  # optional: make the transition sharper or smoother
    
    return mask