# SKETCH-VAE: Semantically Keyed and Eyewitness Testimony aligned Character Headshot generation for Forensic Identification

## Abstract

Suspect modelling refers to the characterisation of a suspect’s potential unique
features to aid visual identification. In the absence of digital evidence, modelling
relies primarily on eye witness descriptions. Forensic artists are employed to
convert these natural-language statements into visual cues via sketching, which
introduces ambiguity. This paper introduces a novel hybrid VAE-GAN frame-
work, SKETCH-VAE, for forensic suspect modelling from raw natural-language
eyewitness descriptions. The study introduces a custom loss function for text-to-
image generation and model training. An interactive environment that supports
consecutive generation and manipulation operations through a feedback mech-
anism is also incorporated. The proposed approach achieves a SSIM of 0.48, a
KID score of 0.068 ± 0.0054, an LPIPS of 0.50, and a CLIP Score of 0.2671,
which are superior to those of existing GAN-based approaches for text-to-image
generation.

## Project Structure

```
SKETCH-VAE/
├── backend.py              # Flask API server for image generation
├── frontend.py             # Frontend interface (UI components)
├── vae_class.py            # VAE architecture with encoders/decoders
├── train.py                # Training pipeline and discriminator
├── loss.py                 # Perceptual loss and VAE loss functions
├── pipeline.py             # Image generation & upscaling pipeline
├── preprocessing.py        # Data preprocessing and embedding computation
├── vae_model.pt            # Pre-trained VAE model weights
│
├── CodeFormer/             # CodeFormer repository (face restoration)
│   ├── facelib/            # Face detection and analysis utilities
│   ├── basicsr/            # Basic super-resolution library
│   ├── detection/          # Face detection models
│   ├── utils/              # CodeFormer utilities
│   └── inference.py        # CodeFormer inference script
│
├── dataset/
│   ├── captions/           # Text descriptions for training
│   └── images/             # Training image dataset
│
├── results_codeformer/     # CodeFormer enhancement results
│   └── (enhanced output images)
│
└── README.md               # Project documentation
```

### Directory Descriptions

| Directory | Purpose |
|-----------|---------|
| **Root (*.py files)** | Core model components and training/inference scripts |
| **CodeFormer/** | Face restoration and detail enhancement module |
| **dataset/captions/** | Text embeddings and CLIP descriptions for image-text pairs |
| **dataset/images/** | Original training and inference image dataset |
| **results_codeformer/** | Enhanced output images processed with CodeFormer for face/detail restoration |

## Quick Start

### Prerequisites
```python
torch
torchvision
flask
clip
joblib
matplotlib
CodeFormer
```

### Installation
```bash
# Clone the repository
git clone <repository-url>
cd SKETCH-VAE

# Install dependencies
pip install -r requirements.txt

# Install CodeFormer
Follow the official CodeFormer installation instructions from:
https://github.com/sczhou/CodeFormer
```

### Training
```bash
python train.py
```

### Inference
```bash
# Start the backend server
python backend.py

# Server will run on http://localhost:5001

# Start the frontend
streamlit run fronted.py
```

## API Usage

### Generate Image from Text
```bash
curl -X POST http://localhost:5001/generate \
  -H "Content-Type: application/json" \
  -d '{"text": "a beautiful sunset over mountains"}'
```

### Clear Conversation History
```bash
curl -X POST http://localhost:5001/clear_history
```

## Model Architecture

The VAE consists of:
- **Encoder**: Multi-head self-attention enhanced convolutional encoder
- **Latent Space**: Variational bottleneck for generative diversity
- **Decoder**: Residual upsampling blocks with attention mechanisms
- **Discriminator**: Patch-based discriminator for adversarial training

## Output

Generated images are:
1. Created from text-guided VAE inference
2. Post-processed with CodeFormer for enhancement
3. Returned as base64-encoded images via API

## License

[Add your license here]

## Author

[Your Name]

## Acknowledgments

- [CLIP](https://github.com/openai/CLIP) for text-image understanding
- [CodeFormer](https://github.com/sczhou/CodeFormer) for image enhancement
