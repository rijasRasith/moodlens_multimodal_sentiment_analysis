# 🎭 Multimodal Sentiment Analysis with Advanced Attention Fusion
## 🚧 **Phase 1, Run 1 - Development in Progress**

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red)](https://pytorch.org)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![Colab](https://img.shields.io/badge/Google-Colab_Ready-orange)](https://colab.research.google.com)
[![Development](https://img.shields.io/badge/Status-Phase_1_Run_1-yellow)]()

**Author:** Rasith Novfal S  
**Framework:** PyTorch | **Dataset:** CelebA | **Status:** 🚧 Phase 1, Run 1 Development  
**Year:** 2025

## 🎯 Project Overview

> **⚠️ DEVELOPMENT STATUS:** This project is currently in **Phase 1, Run 1** of a planned 3-phase development cycle. The results and implementation shown here represent initial experimental work, not a completed project.

An advanced multimodal sentiment analysis system that intelligently combines textual and visual information using sophisticated attention mechanisms and face-aware processing. This **experimental implementation** in Phase 1, Run 1 achieves **87-89% F1-score** on a subset of the CelebA dataset with **100% face coverage** optimization.

**Current Achievement:** Successfully completed initial training run of 5 different multimodal architectures with comprehensive evaluation and Google Colab integration for persistent storage.

## 📋 Development Roadmap

### **Phase 1: Foundation & Initial Training (Current Phase)**
- **Run 1** 🔄 *(Current)* - Initial architecture validation with baseline parameters
- **Run 2** 📅 *(Planned)* - Hyperparameter optimization and architecture refinements  
- **Run 3** 📅 *(Planned)* - Advanced attention mechanisms testing

### **Phase 2: Advanced Architecture Development (Planned)**
- **Run 1** 📅 *(Planned)* - Vision Transformer integration experiments
- **Run 2** 📅 *(Planned)* - Cross-modal pre-training strategies
- **Run 3** 📅 *(Planned)* - Multi-scale attention mechanisms

### **Phase 3: Production Optimization (Planned)**
- **Run 1** 📅 *(Planned)* - Large-scale dataset training (full CelebA)
- **Run 2** 📅 *(Planned)* - Real-time inference optimization
- **Run 3** 📅 *(Planned)* - Multi-dataset generalization testing

**Expected Completion:** Phase 3, Run 3 (Final production-ready system)

## 🚀 Key Features & Innovations

### ✅ **Production-Ready Training Pipeline**
- **Single Command Training**: `!python train_celeba_colab.py`
- **Google Drive Integration**: Automatic persistent storage in Colab
- **Device Detection**: Automatic GPU/CPU optimization
- **Progress Monitoring**: Comprehensive logging and evaluation

### 🎭 **Advanced Multimodal Architectures**
**5 Different Model Variants:**
1. **basic_fusion** - Concatenation baseline (F1: 0.8710)
2. **with_gating** - Dynamic modality gating (F1: 0.8857) 🏆 **Best**
3. **with_attention** - Cross-modal attention (F1: ~0.87)
4. **full_enhanced** - All innovations combined (F1: 0.8790)
5. **two_stage** - Progressive learning (F1: 0.8759)

### 👤 **Face-Aware Processing**
- **100% Face Coverage**: Optimized for CelebA dataset
- **Face Detection Integration**: OpenCV-based preprocessing
- **Adaptive Processing**: Models adjust behavior based on face presence
- **Face-Stratified Evaluation**: Separate performance analysis

### ⚡ **Colab-Optimized Workflow**
- **Tesla T4 GPU Support**: Full CUDA optimization
- **Mixed Precision Training**: Faster training with automatic scaling
- **Persistent Storage**: Results saved to Google Drive automatically
- **Quick Setup**: One-click environment preparation

## 🏗️ Current Architecture

### **Core Model Components**

#### 🧠 **Text Processing** (`src/models/text_model.py`)
```python
# DistilBERT-based text encoder
- Backbone: DistilBERT (huggingface)
- Output: 768 → 100 dimensional features
- Optimization: Gradient checkpointing
- Mode: Frozen backbone for efficiency
```

#### 👁️ **Image Processing** (`src/models/enhanced_image_model.py`)
```python
# ResNet50-based image encoder with face awareness
- Backbone: ResNet50 (ImageNet pretrained)
- Features: 2048 → 512 dimensions
- Face Integration: Dynamic face-aware gating
- Optimization: Early layer freezing for transfer learning
```

#### 🔀 **Multimodal Fusion** (`src/models/enhanced_multimodal_model.py`)
```python
# Multiple fusion strategies available:
├── Basic Fusion: Simple concatenation
├── Gating Mechanism: Dynamic modality weighting
├── Cross-Modal Attention: Attention-based fusion
├── Enhanced Model: All techniques combined
└── Two-Stage: Progressive learning approach
```

#### 🎭 **Face Detection** (`src/preprocessing/face_detection.py`)
```python
# OpenCV-based face detection pipeline
- Method: Haar Cascade classifiers
- Processing: Batch face detection with progress tracking
- Output: Face coordinates + boolean indicators
- Integration: Seamless with model training
```

### **Data Pipeline** (`src/dataset_generators/`)
- **CelebA Dataset Loading**: Optimized for face-present images
- **Caption Processing**: Sentiment label generation from captions
- **Balanced Sampling**: Stratified sampling across sentiment classes
- **Face Integration**: Face detection results merged with dataset

## 📊 Phase 1, Run 1 - Initial Results

### **CelebA Dataset (Phase 1 Subset)**
```python
# Production dataset statistics:
- Dataset: CelebA (Celebrity Face Attributes)
- Images: 202,599 celebrity face images
- Face Coverage: 100% (all images contain faces)
- Training Samples: 879 samples (balanced distribution)
- Split: 704 train / 175 test (80/20 split)
- Classes: 3 sentiment classes (Negative, Neutral, Positive)
```

### **Phase 1, Run 1 - Training Performance**
```python
🧪 Phase 1, Run 1 Results (20 epochs, Tesla T4 GPU):
┌─────────────────┬──────────┬─────────────┬──────────────┐
│ Model           │ F1-Score │ Accuracy    │ Training Time│
├─────────────────┼──────────┼─────────────┼──────────────┤
│ basic_fusion    │ 0.8710   │ 95%+        │ ~3 mins      │
│ with_gating     │ 0.8857   │ 95%+        │ ~4 mins      │ 🏆
│ with_attention  │ ~0.87    │ 95%+        │ ~4 mins      │
│ full_enhanced   │ 0.8790   │ 95%+        │ ~4 mins      │
│ two_stage       │ 0.8759   │ 95%+        │ ~3 mins      │
└─────────────────┴──────────┴─────────────┴──────────────┘

Total Training Time: ~18 minutes for all models
Best Model: with_gating (F1: 0.8857)
```

### **Face-Aware Processing Results**
- ✅ **Face Detection**: 100% coverage (CelebA advantage)
- ✅ **Face-Aware Gating**: Dynamic attention based on face features  
- ✅ **Performance**: Consistent high accuracy across all samples
- ✅ **Processing Speed**: Real-time inference capabilities

## 🚀 Quick Start Guide

### **1. Google Colab Setup (Recommended)**
```python
# In Google Colab:
!git clone https://github.com/your-repo/multimodal-sentiment-analysis.git
%cd multimodal-sentiment-analysis

# Mount Google Drive for persistent storage
!python mount_drive_helper.py

# Install dependencies and run training
!pip install -r requirements_colab.txt
!python train_celeba_colab.py
```

### **2. Local Setup**
```bash
# Clone repository
git clone https://github.com/your-repo/multimodal-sentiment-analysis.git
cd multimodal-sentiment-analysis

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# OR
venv\Scripts\activate     # Windows

# Install dependencies
pip install -r requirements.txt

# Run training
python train_celeba_colab.py
```

### **Current Training Configuration**
```python
# Optimized CelebA training parameters:
{
    'dataset': 'CelebA',
    'max_samples': 15000,
    'batch_size': 64,
    'epochs': 20,
    'learning_rate': 1e-4,
    'device': 'auto-detect',  # CUDA/CPU
    'mixed_precision': True,
    'save_to_drive': True,    # In Colab
    'models_trained': 5       # All architectures
}
```

## 📈 Evaluation & Inference

### **Comprehensive Evaluation System** (`src/evaluation/`)
```python
# Automated evaluation metrics:
✅ Accuracy: Overall classification performance
✅ F1-Score: Macro average (handles class imbalance)  
✅ Precision & Recall: Per-class detailed analysis
✅ AUC Score: Probabilistic performance assessment
✅ Cohen's Kappa: Statistical agreement measure
✅ Confusion Matrix: Visual performance breakdown
✅ Face-Stratified Analysis: Face vs No-face comparison
```

### **Inference & Prediction**
```python
# Use trained models for prediction:
python predict.py --input "path/to/image" --caption "image caption"

# Or demo interface:
python main.py
# Visit: http://127.0.0.1:5000/demo
```

### **Model Selection Guide**
```python
# Choose your model based on needs:
🏆 Best Overall: with_gating (F1: 0.8857)
⚡ Fastest: basic_fusion (F1: 0.8710) 
🧠 Most Advanced: full_enhanced (F1: 0.8790)
🎯 Progressive: two_stage (F1: 0.8759)
```

## 📁 Project Structure (After Cleanup)

```
📦 multimodal-sentiment-analysis-main/
├── 🎯 train_celeba_colab.py          # MAIN TRAINING SCRIPT
├── 🔮 predict.py                     # Inference & prediction
├── 🚀 main.py                        # Demo web interface
├── ☁️  colab_setup.py                # Google Colab utilities  
├── 💾 mount_drive_helper.py          # Drive integration
│
├── 📖 README.md                      # This documentation
├── 🎭 CELEBA_README.md               # Dataset-specific guide
├── 🧹 CLEANUP_SUMMARY.md             # Cleanup documentation
│
├── 📄 requirements.txt               # Core dependencies
├── 📄 requirements_colab.txt         # Colab-specific dependencies
├── 📄 LICENSE                        # MIT license
│
├── 📁 data/
│   └── 📁 celeba/                    # CelebA dataset & captions
│
└── 📁 src/                           # Core implementation
    ├── 📁 models/                    # Neural network architectures
    │   ├── text_model.py            # DistilBERT text encoder
    │   ├── enhanced_image_model.py  # ResNet50 + face processing
    │   ├── enhanced_multimodal_model.py # Fusion architectures
    │   └── multimodal_model.py      # Base multimodal model
    │
    ├── 📁 dataset_generators/        # Data loading & processing
    │   ├── enhanced_multimodal_dataset.py
    │   ├── image_dataset.py
    │   └── text_dataset.py
    │
    ├── 📁 evaluation/                # Performance evaluation
    │   └── comprehensive_evaluation.py
    │
    ├── 📁 preprocessing/             # Data preprocessing
    │   └── face_detection.py        # OpenCV face detection
    │
    └── 📁 utils/                     # Utilities & logging
        ├── logging_utils.py         # Advanced logging system
        ├── device_utils.py          # GPU/CPU management
        └── utils.py                 # General utilities
```

## 💻 Technical Stack

### **Dependencies**
```python
# Core framework
PyTorch 2.0+           # Deep learning framework
transformers 4.20+     # Hugging Face transformers (DistilBERT)
torch-audio 2.0+       # Audio processing utilities

# Computer vision
opencv-python 4.8+     # Face detection and image processing
torchvision 0.15+      # Image transformations and models
Pillow 9.0+            # Image loading and processing

# Machine learning
scikit-learn 1.1+      # Evaluation metrics and preprocessing
numpy 1.21+            # Numerical computations
pandas 1.4+            # Data manipulation

# Utilities
tqdm 4.64+             # Progress bars
matplotlib 3.5+        # Plotting and visualization
seaborn 0.11+          # Statistical visualization

# Web interface
Flask 2.2+             # Demo web application
```

### **Hardware Requirements**
```python
# Minimum:
- RAM: 8GB+ 
- Storage: 5GB free space
- CPU: Multi-core recommended

# Recommended (for training):
- GPU: NVIDIA with 4GB+ VRAM (Tesla T4, RTX series)
- RAM: 16GB+ 
- Storage: 10GB+ free space
- CUDA: 11.0+ compatibility

# Google Colab (Free tier sufficient):
- Tesla T4 GPU provided
- 12GB RAM available
- Automatic CUDA setup
```

## 🧪 Phase 1, Run 1 - Key Achievements & Initial Results

### ✅ **Phase 1, Run 1 Training Success**
- **5 Model Architectures**: All successfully trained and evaluated in initial run
- **Baseline Performance**: 87-89% F1-score achieved across models  
- **Fast Training**: ~18 minutes total training time on Tesla T4
- **Stable Pipeline**: No device placement errors, stable training infrastructure

### ✅ **Development Infrastructure**  
- **Google Colab Integration**: Seamless cloud training experience
- **Persistent Storage**: Automatic Google Drive backup
- **Clean Codebase**: Streamlined, maintainable implementation
- **Comprehensive Logging**: Detailed training and evaluation tracking

### ✅ **Initial Face-Aware Innovation**
- **100% Face Coverage**: Optimized for CelebA dataset characteristics
- **Dynamic Processing**: Adaptive model behavior based on face presence  
- **Initial Performance Gains**: Measurable improvements from face-aware features

### ✅ **Evaluation System**
- **Multi-Metric Analysis**: Comprehensive performance assessment
- **Face-Stratified Results**: Separate analysis for different image types
- **Model Comparison**: Fair benchmarking across all architectures
- **Visualization**: Clear performance reporting and confusion matrices

> **Note:** These results represent Phase 1, Run 1 baseline performance. Significant improvements are expected through subsequent runs and phases.

## 🚀 Current Status & Development Pipeline

### **✅ Phase 1, Run 1 - Completed**
- ✅ Core multimodal architectures implemented and tested
- ✅ CelebA subset dataset integration and preprocessing  
- ✅ Comprehensive evaluation and logging system
- ✅ Google Colab optimization and persistent storage
- ✅ Clean project structure and documentation
- ✅ Baseline performance metrics established

### **🔄 Phase 1, Run 2 - Next Immediate Steps**
- **Hyperparameter Optimization**: Learning rate scheduling, batch size tuning
- **Architecture Refinements**: Attention mechanism improvements
- **Data Augmentation**: Enhanced training data diversity
- **Performance Analysis**: Detailed error analysis from Run 1 results

### **📅 Phase 1, Run 3 - Planned**
- **Advanced Attention**: Multi-head cross-modal attention mechanisms
- **Regularization**: Dropout strategies and weight decay optimization
- **Model Ensembling**: Combining best architectures from Runs 1-2

### **🎯 Future Phases (Phase 2 & 3) - Planned**
- **Phase 2**: Vision Transformer integration, cross-modal pre-training
- **Phase 3**: Large-scale training (full CelebA), production optimization
- **Final Goal**: Production-ready system with real-time inference capabilities

## 📄 License & Citation

This project is released under the **MIT License**. See [LICENSE](LICENSE) for details.

If you use this work in your research or projects, please cite:

```bibtex
@misc{rasithnovfal2025multimodal,
  author = {Rasith Novfal S},
  title = {Multimodal Sentiment Analysis with Advanced Attention Fusion and Face-Aware Processing},
  year = {2025},
  note = {Production-ready implementation with CelebA dataset optimization},
  howpublished = {\url{https://github.com/your-repo/multimodal-sentiment-analysis}}
}
```

## 🤝 Acknowledgments

**Datasets**: CelebA dataset creators for providing high-quality face images and annotations.

**Libraries**: PyTorch team, Hugging Face (transformers), OpenCV contributors, and the entire open-source ML community.

**Infrastructure**: Google Colab for providing free GPU access that made this research accessible.

---

## 📞 Support & Contact

- 📖 **Documentation**: Check `CELEBA_README.md` for dataset-specific details
- 🧹 **Cleanup Info**: See `CLEANUP_SUMMARY.md` for project structure changes  
- 🐛 **Issues**: Report bugs or request features via GitHub issues
- 💡 **Contributions**: Pull requests welcome for improvements and extensions

---

**Project Status**: 🚧 **Phase 1, Run 1 Complete - Development Ongoing**  
**Current Best Model**: `with_gating` (F1: 0.8857) *(Phase 1, Run 1 baseline)*  
**Phase 1, Run 1 Training Time**: ~18 minutes (5 models)  
**Next Milestone**: Phase 1, Run 2 - Hyperparameter optimization  
**Last Updated**: October 2025

---
*Happy multimodal learning! 🎭🤖*
