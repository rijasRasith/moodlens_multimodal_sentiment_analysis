# Large-Scale Training Setup Guide
**Optimized for TPU v5e-1 and T4 GPU with CelebA/FaceForensics Datasets**

## 🚀 Quick Start

### 1. Environment Setup

```bash
# Create virtual environment
python -m venv venv_large_scale
source venv_large_scale/bin/activate  # Linux/Mac
# or
venv_large_scale\Scripts\activate  # Windows

# Install enhanced requirements
pip install -r requirements_large_scale.txt

# For TPU support (if using Google Cloud TPU)
pip install torch-xla[tpu] -f https://storage.googleapis.com/libtpu-releases/index.html
```

### 2. Dataset Preparation

```bash
# Prepare all datasets with face detection
python prepare_large_datasets.py --base_path data --device auto

# Or prepare specific datasets
python prepare_large_datasets.py --datasets celeba flickr8k --max_images 10000

# Skip face detection for faster setup (testing only)
python prepare_large_datasets.py --no_face_detection
```

### 3. Training

```bash
# TPU training (recommended for large datasets)
python large_scale_train.py --accelerator tpu --dataset_scale large

# GPU training
python large_scale_train.py --accelerator gpu --dataset_scale large

# Medium-scale training for testing
python large_scale_train.py --accelerator gpu --dataset_scale medium
```

## 📊 Dataset Integration Strategy

### Your Face-Rich Dataset Plan

Based on your requirements to combine **CelebA/FaceForensics with Flickr8k**, here's the recommended approach:

#### **Dataset Distribution:**
- **CelebA**: ~200K face images with attribute-based sentiment
- **FaceForensics**: ~1M face images (real/fake with sentiment mapping)  
- **Flickr8k Enhanced**: ~8K images with face detection + your custom captions

#### **Caption Enhancement:**
```python
# Example of enhancing Flickr8k with face-aware captions
additional_captions = {
    "image_001.jpg": "A smiling person with a joyful expression",
    "image_002.jpg": "Someone looking thoughtful and contemplative",
    # Add your custom captions here
}

# Integrate with existing captions
preparator.integrate_flickr8k_captions(additional_captions)
```

## 🔧 Configuration Options

### TPU Optimization (v5e-1)

```python
# Automatic configuration via LargeScaleConfig
from src.config.large_scale_config import get_tpu_large_config

config = get_tpu_large_config()
# Key settings:
# - Batch size: 128 per core (1024 global)
# - Learning rates: Scaled for large batches
# - Mixed precision: bfloat16 (TPU native)
# - Dynamic padding: Disabled for efficiency
```

### GPU Optimization (T4)

```python
from src.config.large_scale_config import get_gpu_large_config

config = get_gpu_large_config()
# Key settings:
# - Batch size: 64 with 4x gradient accumulation
# - Mixed precision: fp16
# - Memory optimization: Dynamic padding enabled
```

## 📁 Directory Structure

After setup, your directory should look like:

```
multimodal-sentiment-analysis/
├── data/
│   ├── celeba/
│   │   ├── img_align_celeba/          # 200K+ face images
│   │   ├── list_attr_celeba.txt       # Attributes for sentiment
│   │   └── face_detection_results.json
│   ├── faceforensics/
│   │   ├── original_sequences/        # Real videos/frames
│   │   ├── manipulated_sequences/     # Deepfake videos/frames
│   │   └── face_detection_results.json
│   ├── flickr8k/
│   │   ├── Images/                    # Original 8K images
│   │   ├── captions.txt              # Original captions
│   │   ├── enhanced_captions.txt     # Face-enhanced captions
│   │   └── face_detection_results.json
│   └── dataset_info.json            # Combined dataset statistics
├── src/
│   ├── config/
│   │   └── large_scale_config.py     # TPU/GPU configurations
│   ├── dataset_generators/
│   │   └── large_scale_dataset.py    # CelebA/FaceForensics handlers
│   └── [existing model files]
├── large_scale_train.py             # Main training script
├── prepare_large_datasets.py        # Dataset preparation
└── requirements_large_scale.txt     # Enhanced dependencies
```

## 🎯 Performance Expectations

### Training Scale Estimates

| Configuration | Dataset Size | Training Time | Memory Usage | Throughput |
|---------------|--------------|---------------|--------------|------------|
| **TPU v5e-1** | 1M+ images | ~12-16 hours | 32GB HBM | ~1000 samples/sec |
| **T4 GPU** | 200K images | ~8-12 hours | 16GB VRAM | ~200 samples/sec |
| **Combined** | 1.2M images | ~20-24 hours | Variable | Optimal |

### Recommended Batch Sizes

```python
# TPU v5e-1 (8 cores)
batch_size = 128  # Per core
global_batch_size = 1024  # Total across all cores

# T4 GPU (single card)
batch_size = 64
gradient_accumulation_steps = 4
effective_batch_size = 256
```

## 🔍 Monitoring and Optimization

### Memory Optimization

```python
# Enable these for large datasets:
config = {
    'performance': {
        'mixed_precision': True,
        'gradient_checkpointing': True,
        'compile_model': True,  # PyTorch 2.0+
        'pin_memory': True,
        'persistent_workers': True
    }
}
```

### Distributed Training (Multi-GPU)

```bash
# Multi-GPU training on multiple T4s
python -m torch.distributed.launch \
    --nproc_per_node=4 \
    large_scale_train.py \
    --accelerator gpu \
    --dataset_scale large
```

## 📈 Face Detection Strategy

### MTCNN vs Haar Cascades

**Recommended: MTCNN** (implemented in large_scale_dataset.py)
- Better accuracy on diverse face poses
- Confidence scores for filtering
- Batch processing support
- GPU acceleration

```python
# Face detection configuration
face_detection_config = {
    'detector': 'mtcnn',
    'confidence_threshold': 0.95,
    'min_face_size': 20,
    'batch_size': 64,
    'use_gpu': True
}
```

## 🎨 Custom Caption Integration

### Adding Your Face-Rich Captions

```python
# Method 1: During dataset preparation
python prepare_large_datasets.py --base_path data

# Then manually add to enhanced_captions.txt:
# image_name,caption,has_face,face_confidence,sentiment
# your_image_001.jpg,"Happy person smiling broadly",True,0.98,2
# your_image_002.jpg,"Sad expression on face",True,0.95,0

# Method 2: Programmatically
from src.dataset_generators.large_scale_dataset import CombinedLargeDataset

additional_captions = {
    "face_image_001.jpg": "Joyful expression with bright smile",
    "face_image_002.jpg": "Contemplative look with serious expression"
}

# Integrate during training
```

## 🚨 Troubleshooting

### Common Issues

**1. TPU Setup Issues:**
```bash
# Check TPU availability
python -c "import torch_xla; print(torch_xla.xm.xla_device())"

# TPU environment variables
export TPU_NAME=your-tpu-name
export XLA_USE_BF16=1
```

**2. Memory Issues:**
```python
# Reduce batch size
config['batch_size'] = 32  # Instead of 64

# Enable gradient checkpointing
config['performance']['gradient_checkpointing'] = True
```

**3. Face Detection Errors:**
```bash
# Install MTCNN
pip install facenet-pytorch

# Fallback to CPU if GPU issues
python prepare_large_datasets.py --device cpu
```

## 📊 Expected Results

### Performance Targets

With your enhanced setup:
- **Text-only baseline**: ~75-80%
- **Enhanced multimodal**: ~85-90%
- **Face vs No-face difference**: 5-10% improvement on face images

### Dataset-Specific Benefits
- **CelebA**: Rich attribute-based sentiment (smile, attractive, etc.)
- **FaceForensics**: Real vs fake sentiment mapping
- **Enhanced Flickr8k**: Your custom face-rich captions

## 🎯 Next Steps

1. **Start with medium-scale** to validate the pipeline
2. **Scale up gradually** to full datasets
3. **Monitor training** with Weights & Biases
4. **Fine-tune configurations** based on your specific data
5. **Experiment with different** fusion strategies

## 📞 Support

For issues with large-scale training:
1. Check the training logs in `large_scale_output_*/logs/`
2. Monitor GPU/TPU utilization
3. Validate dataset preparation with `dataset_info.json`
4. Use smaller datasets for debugging

---
**Ready for Large-Scale Training!** 🚀

Your setup is optimized for training on 1M+ face-rich images with state-of-the-art multimodal architecture and attention mechanisms.
