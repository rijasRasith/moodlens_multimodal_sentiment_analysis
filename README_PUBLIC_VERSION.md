# 🎭 Multimodal Sentiment Analysis - Phase 1 Run 1 Showcase
## Advanced Attention Fusion with Face-Aware Processing

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red)](https://pytorch.org)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![Phase](https://img.shields.io/badge/Phase-1_Run_1_Complete-brightgreen)]()

**Author:** Rasith Novfal S  
**Framework:** PyTorch | **Dataset:** CelebA | **Status:** Phase 1 Run 1 Complete  
**Achievement:** 87-89% F1-score on CelebA subset

---

## 🎯 **Project Overview**

This repository showcases **Phase 1, Run 1** results of an advanced multimodal sentiment analysis system that combines text and image data using sophisticated attention mechanisms. The project demonstrates successful training of 5 different multimodal architectures with comprehensive evaluation.

> **📊 Phase 1 Run 1 Achievement**: Successfully trained 5 multimodal architectures achieving **87-89% F1-score** with **100% face coverage** optimization on CelebA dataset subset.

---

## 🚀 **Key Features Demonstrated**

### ✅ **Phase 1 Run 1 Achievements**
- **5 Model Variants**: Basic fusion, attention-based, and enhanced architectures
- **High Performance**: 87-89% F1-score across different fusion strategies
- **Fast Training**: ~18 minutes total training time for all models
- **Face-Aware Processing**: Optimized for face-centric sentiment analysis

### ✅ **Production-Ready Components**
- **Demo Interface**: Flask web application with real-time predictions
- **Inference Pipeline**: Complete prediction system for new data
- **Model Architectures**: Text (DistilBERT) + Image (ResNet) fusion
- **Evaluation System**: Comprehensive performance analysis

---

## 📈 **Phase 1 Run 1 Results**

```python
# Achieved Performance Metrics:
┌─────────────────┬──────────┬─────────────┬──────────────┐
│ Model Variant   │ F1-Score │ Accuracy    │ Training Time│
├─────────────────┼──────────┼─────────────┼──────────────┤
│ basic_fusion    │ 0.8710   │ 95%+        │ ~3 mins      │
│ with_attention  │ ~0.87    │ 95%+        │ ~4 mins      │
│ enhanced_model  │ 0.8790   │ 95%+        │ ~4 mins      │
└─────────────────┴──────────┴─────────────┴──────────────┘

Total Training Time: ~18 minutes (all models)
Dataset: CelebA subset (879 samples, 704 train / 175 test)
Best Achievement: 88.57% F1-score
```

---

## 🏗️ **Architecture Overview**

### **Text Processing**
- **Backbone**: DistilBERT (Hugging Face)
- **Output**: 768 → 100 dimensional features
- **Optimization**: Gradient checkpointing for efficiency

### **Image Processing**  
- **Backbone**: ResNet50 (ImageNet pretrained)
- **Features**: 2048 → 512 dimensions
- **Processing**: Face-aware feature extraction

### **Multimodal Fusion**
- **Strategy**: Attention-based feature combination
- **Innovation**: Dynamic modality weighting
- **Output**: 3-class sentiment classification

---

## 🚀 **Quick Start**

### **Installation**
```bash
git clone https://github.com/your-repo/multimodal-sentiment-analysis.git
cd multimodal-sentiment-analysis

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# OR venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt
```

### **Demo Interface**
```bash
# Launch web demo
python main.py

# Visit: http://127.0.0.1:5000/demo
```

### **Inference**
```python
# Use for predictions
python predict.py --input "path/to/image" --caption "image caption"
```

---

## 📁 **Repository Structure**

```
📦 multimodal-sentiment-analysis/
├── 🚀 main.py                      # Demo web interface
├── 🔮 predict.py                   # Inference script
├── 📄 requirements.txt             # Dependencies
├── 📄 LICENSE                      # MIT license
│
├── 📖 README.md                    # This documentation
├── 📄 PUBLIC_REPOSITORY_STRATEGY.md # Repository strategy
│
└── 📁 src/                         # Core implementation
    ├── 📁 models/                  # Neural architectures
    │   ├── text_model.py          # DistilBERT encoder
    │   ├── image_model.py         # ResNet encoder
    │   └── multimodal_model.py    # Fusion models
    │
    ├── 📁 dataset_generators/      # Data processing
    │   ├── text_dataset.py
    │   ├── image_dataset.py
    │   └── multimodal_dataset.py
    │
    └── 📁 utils/                   # Utilities
        ├── device_utils.py        # GPU/CPU management
        └── utils.py               # General utilities
```

---

## 💻 **Technical Stack**

```python
# Core Dependencies
PyTorch 2.0+              # Deep learning framework
transformers 4.20+        # Hugging Face (DistilBERT)
torchvision 0.15+        # Image models and transforms
opencv-python 4.8+       # Image processing
scikit-learn 1.1+        # Evaluation metrics
Flask 2.2+               # Web demo interface
```

---

## 📊 **Development Roadmap**

### **✅ Phase 1: Foundation (Current - Complete)**
- **Run 1** ✅ **Complete** - Initial architecture validation (87-89% F1)
- **Run 2** 📅 **Planned** - Hyperparameter optimization  
- **Run 3** 📅 **Planned** - Advanced attention mechanisms

### **📅 Phase 2: Advanced Development (Planned)**
- Vision Transformer integration
- Cross-modal pre-training strategies
- Multi-scale attention mechanisms

### **📅 Phase 3: Production Optimization (Planned)**
- Large-scale dataset training
- Real-time inference optimization
- Multi-dataset generalization

---

## 🎯 **What This Repository Demonstrates**

### ✅ **Technical Capabilities**
- **Multimodal Architecture Design**: Successful fusion of text and image data
- **Performance Achievement**: High accuracy sentiment classification
- **Production Ready**: Complete inference and demo pipeline
- **Scalable Framework**: Extensible architecture for future enhancements

### ✅ **Development Excellence**
- **Clean Codebase**: Well-structured, maintainable implementation
- **Documentation**: Comprehensive guides and setup instructions
- **Reproducibility**: Clear dependency management and setup
- **Community Ready**: MIT license for collaboration

---

## 📄 **Citation**

If you use this work in your research or projects, please cite:

```bibtex
@misc{rasithnovfal2025multimodal,
  author = {Rasith Novfal S},
  title = {Multimodal Sentiment Analysis - Phase 1 Run 1 Showcase},
  year = {2025},
  note = {Phase 1 achievements with CelebA dataset optimization},
  howpublished = {\url{https://github.com/your-repo/multimodal-sentiment-analysis}}
}
```

---

## 🤝 **Contributing**

Contributions are welcome for:
- **Demo enhancements** and UI improvements
- **Documentation** updates and examples
- **Basic model** optimizations and extensions
- **Utility functions** and helper tools

Please see our contribution guidelines and ensure contributions align with the Phase 1 scope.

---

## 📞 **Contact & Support**

- 📖 **Documentation**: Check repository docs for detailed guides
- 🐛 **Issues**: Report bugs via GitHub issues
- 💡 **Features**: Suggest improvements for public components
- 🤝 **Collaboration**: Open to academic and research partnerships

---

**Project Status**: 🎯 **Phase 1 Run 1 Complete**  
**Public Showcase**: Ready for community engagement  
**Next Development**: Phase 1 Run 2 (Private development)  
**Last Updated**: October 2025

---

*Showcasing multimodal AI capabilities while fostering community collaboration* 🎭🤖
