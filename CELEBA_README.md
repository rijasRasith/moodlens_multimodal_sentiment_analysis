# CelebA Multimodal Sentiment Analysis

## 🎭 Enhanced for Face-Centric Analysis

This project has been **upgraded from Flickr8k to CelebA** dataset for superior face-aware multimodal sentiment analysis. The CelebA dataset provides **202,599 face images** with captions, enabling 100% utilization of the face-aware processing components.

## 🚀 Key Improvements with CelebA

### **Dataset Advantages**
- **202,599 face images** vs Flickr8k's 174 face images (~2%)
- **100% face coverage** - every image contains faces
- **Single caption per image** - perfect for current architecture
- **Attribute-rich descriptions** - better for sentiment analysis

### **Model Optimizations**
- **Face-aware processing** fully utilized (vs 2% with Flickr8k)
- **Enhanced image model** with ResNet50 + face attention
- **CelebA-specific sentiment rules** for face-centric analysis
- **Skip face detection** - all images guaranteed to have faces

## 📁 Project Structure for CelebA

```
multimodal-sentiment-analysis/
├── data/celeba/
│   ├── celeba_captions.txt        # 202,599 image-caption pairs
│   └── sample_images/             # Local development samples
├── src/
│   ├── models/
│   │   ├── enhanced_image_model.py      # ResNet50 + face attention
│   │   └── enhanced_multimodal_model.py # Advanced fusion
│   └── dataset_generators/
│       └── enhanced_multimodal_dataset.py # CelebA integration
├── train_celeba_colab.py          # Colab-optimized training
├── enhanced_train.py              # Updated for CelebA
└── main.py                        # Updated demo API
```

## 🔧 Setup Instructions

### **For Google Colab (Recommended)**

1. **Upload CelebA Images**:
   ```python
   # In Colab, upload img_align_celeba.zip and extract to:
   /content/img_align_celeba/
   ```

2. **Clone and Setup Project**:
   ```bash
   !git clone <your-repo-url>
   %cd multimodal-sentiment-analysis
   !pip install -r requirements.txt
   ```

3. **Run Training**:
   ```python
   python train_celeba_colab.py
   ```

### **For Local Development**

1. **Setup Dataset**:
   ```bash
   # Place sample images in:
   data/celeba/sample_images/
   # Caption file already included:
   data/celeba/celeba_captions.txt
   ```

2. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure for Local**:
   ```python
   # In enhanced_train.py, set:
   config['colab_mode'] = False
   config['max_samples'] = 1000  # Use samples for local testing
   ```

## ⚙️ Configuration Changes

### **Key Configuration Updates**

```python
# Enhanced Training Configuration
{
    'data_path': 'data/celeba',           # Changed from flickr8k
    'max_samples': 5000,                  # Increased from 1000
    'colab_mode': True,                   # New parameter
    'run_face_detection': False,          # Disabled for CelebA
    'use_face_filtering': False,          # Disabled for CelebA
    'use_face_aware_image_model': True,   # Fully utilized
}
```

### **CelebA-Optimized Sentiment Keywords**

```python
# Face-centric positive indicators
positive_words = [
    'smile', 'smiling', 'happy', 'cheerful', 'beautiful',
    'attractive', 'gorgeous', 'radiant', 'confident', 'glamorous'
]

# Face-centric negative indicators  
negative_words = [
    'frowning', 'sad', 'angry', 'serious', 'stern', 
    'tired', 'worried', 'stressed', 'disappointed'
]
```

## 🎯 Training Process

### **Simplified Pipeline (No Face Detection Needed)**

1. **Dataset Loading**: Load CelebA captions and set all `has_face=True`
2. **Sentiment Assignment**: Apply CelebA-optimized sentiment rules
3. **Model Training**: Train with 100% face-aware processing
4. **Evaluation**: Enhanced metrics with face-stratified analysis

### **Expected Performance Improvements**

- **Face-aware utilization**: 2% → 100% (50x improvement)
- **Training efficiency**: Faster (no face detection preprocessing)
- **Model accuracy**: Better face-text correlation
- **Generalization**: Superior real-world face sentiment analysis

## 🚀 Running the Enhanced System

### **Quick Start (Colab)**

```python
# 1. Upload CelebA images to /content/img_align_celeba/
# 2. Run training
python train_celeba_colab.py

# 3. Results saved to:
# celeba_training_output/models/
# celeba_training_output/results/
```

### **Local Development**

```python
# 1. Set colab_mode=False in config
# 2. Use sample images for testing
python enhanced_train.py
```

### **Demo API**

```python
# Updated for CelebA-trained models
python main.py
# Visit: http://localhost:5000/demo
```

## 📊 Expected Results

### **Performance Targets**
- **Multimodal F1-Score**: 85-90% (vs 80-85% with Flickr8k)
- **Face Processing**: 100% samples utilize face features
- **Training Time**: Faster (no face detection overhead)
- **Model Size**: ~100MB (optimized for production)

### **Face-Aware Analysis**
- All samples benefit from face-aware attention
- Enhanced emotion detection from facial expressions
- Better text-face correlation learning
- Superior generalization to real-world face images

## 🔍 Key Files Modified

1. **`enhanced_multimodal_dataset.py`**: CelebA dataset integration
2. **`enhanced_train.py`**: Updated configuration and preprocessing
3. **`train_celeba_colab.py`**: New Colab-optimized training script
4. **`main.py`**: Updated for CelebA-trained models

## 🎭 CelebA Dataset Format

The `celeba_captions.txt` file contains:
```csv
image,caption
000001.jpg,the woman is posing for a picture with her long hair
000002.jpg,there is a woman with red hair smiling and looking at the camera
000003.jpg,there is a man that is talking on a cell phone
...
```

## 🚀 Next Steps

1. **Scale Training**: Increase `max_samples` to use full 202k dataset
2. **Fine-tune Models**: Experiment with different fusion architectures
3. **Add Emotions**: Extend beyond 3-class to detailed emotion recognition
4. **Real-time Processing**: Optimize for streaming face sentiment analysis

---

**The CelebA upgrade transforms this from a demonstration project to a production-ready face-centric sentiment analysis system with 50x better face processing utilization.**
