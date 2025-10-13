# Demo Setup Guide

## Phase 1: Environment Setup

### Step 1: Create Virtual Environment
```bash
# Create virtual environment
python -m venv venv_demo

# Activate virtual environment (Windows)
venv_demo\Scripts\activate

# Activate virtual environment (Linux/Mac)
# source venv_demo/bin/activate
```

### Step 2: Install Dependencies
```bash
# Install all required packages
pip install -r requirements_demo.txt

# Or install manually if needed:
# pip install torch torchvision transformers datasets numpy pandas pillow matplotlib seaborn scikit-learn nltk gensim flask flask-cors requests tqdm
```

### Step 3: Download NLTK Data (Required for text processing)
```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
```

## Phase 2: Download Lightweight Dataset

### Option A: Flickr8k (Recommended - 1GB)
```bash
# Download Flickr8k dataset
curl -L "https://github.com/awsaf49/flickr-dataset/releases/download/v1.0/flickr8k.zip" -o flickr8k.zip
unzip flickr8k.zip -d data/
rm flickr8k.zip
```

### Option B: Use Built-in Datasets (Automatic)
- IMDB text dataset (built into Keras/TensorFlow)
- CIFAR-10 images (built into Keras/TensorFlow)
- No manual download needed!

## Phase 3: Verify Installation
```python
# Test imports
import torch
import torchvision
import transformers
from datasets import load_dataset
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn
import nltk
import gensim
import flask

print("✅ All dependencies installed successfully!")
print(f"PyTorch version: {torch.__version__}")
print(f"Transformers version: {transformers.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
```

## Next Steps
1. Run the modified demo code
2. Download pre-trained models (automatic on first run)
3. Start training on lightweight dataset
4. Launch demo interface

## Estimated Resource Usage
- **Storage**: ~1.2GB total
- **RAM**: ~2-4GB during training
- **Training Time**: 5-10 minutes
- **Setup Time**: 15-20 minutes
