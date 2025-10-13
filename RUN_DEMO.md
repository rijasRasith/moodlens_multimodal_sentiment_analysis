# 🚀 Multimodal Sentiment Analysis - Complete Demo Guide

## ✅ Prerequisites (Already Completed)
- [x] Virtual environment created (`venv_demo`)
- [x] Dependencies installed (`requirements_minimal.txt`)
- [x] Flickr8k dataset downloaded and placed in `data/flickr8k/`

## 🎯 Quick Start (3 Steps)

### Step 1: Train the Model (5-10 minutes)
```bash
# Activate virtual environment (if not already activated)
venv_demo\Scripts\activate

# Train the lightweight model
python train_demo.py
```
**What happens:**
- Downloads pre-trained DistilBERT and MobileNetV2 automatically
- Creates synthetic sentiment labels for Flickr8k images
- Trains multimodal attention fusion model
- Saves best model to `data/models/best_multimodal_model.pth`
- Generates training curves and confusion matrix

### Step 2: Test Individual Predictions
```bash
# Run demo predictions
python demo_predict.py
```
**What happens:**
- Shows comparison between text-only, image-only, and multimodal predictions
- Creates visualization plots
- Demonstrates attention fusion benefits

### Step 3: Launch Interactive Demo
```bash
# Start the Flask API server
python main_demo.py
```
**What happens:**
- Launches web API at http://127.0.0.1:5000
- Visit http://127.0.0.1:5000/demo for interactive interface
- API endpoints available for integration

---

## 📊 What Each Script Does

### `train_demo.py` - Model Training
- **Purpose**: Train the multimodal model using Flickr8k dataset
- **Runtime**: 5-10 minutes on CPU, 2-3 minutes on GPU
- **Output**: 
  - Trained model weights
  - Training curves plot
  - Confusion matrix
  - Performance metrics

### `demo_predict.py` - Prediction Demo  
- **Purpose**: Compare different prediction approaches
- **Features**:
  - Text-only sentiment analysis
  - Image-only sentiment analysis  
  - Multimodal fusion analysis
  - Side-by-side comparison visualization

### `main_demo.py` - Web API Server
- **Purpose**: Production-ready API for real-time predictions
- **Features**:
  - REST API endpoints
  - Interactive web interface
  - JSON responses
  - Base64 image upload support

---

## 🌐 API Usage Examples

### Text Analysis
```bash
curl -X POST http://127.0.0.1:5000/text \
  -H "Content-Type: application/json" \
  -d '{"text": "I love this beautiful sunny day!"}'
```

### Multimodal Analysis
```bash
curl -X POST http://127.0.0.1:5000/multimodal \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Amazing sunset!", 
    "image": "base64_encoded_image_data"
  }'
```

### Health Check
```bash
curl http://127.0.0.1:5000/health
```

---

## 📁 Project Structure

```
multimodal-sentiment-analysis-main/
├── 📂 data/
│   └── 📂 flickr8k/
│       ├── 📂 images/          # 8091 images
│       └── 📄 captions.txt     # Image captions
│
├── 📂 src/
│   ├── 📂 models/
│   │   ├── lightweight_text_model.py      # DistilBERT-based
│   │   ├── lightweight_image_model.py     # MobileNet-based  
│   │   └── lightweight_multimodal_model.py # Attention fusion
│   └── 📂 dataset_generators/
│       └── lightweight_multimodal_dataset.py
│
├── 📂 results/                 # Generated plots and results
├── 📂 venv_demo/              # Virtual environment
│
├── 🚀 train_demo.py          # Main training script
├── 🔮 demo_predict.py        # Prediction demo
├── 🌐 main_demo.py           # Web API server
├── 📋 requirements_minimal.txt
└── 📖 RUN_DEMO.md            # This file
```

---

## 🎭 Demo Presentation Flow

### 1. Architecture Overview (2-3 minutes)
- Explain multimodal fusion concept
- Show attention mechanism diagram
- Compare with traditional approaches

### 2. Live Training Demo (5 minutes)
```bash
python train_demo.py
```
- Show real-time training progress
- Explain synthetic dataset creation  
- Display training curves and metrics

### 3. Prediction Comparisons (3-4 minutes)
```bash
python demo_predict.py
```
- Demonstrate text-only vs image-only vs multimodal
- Show attention fusion benefits
- Explain performance improvements

### 4. Interactive API Demo (3-4 minutes)
```bash
python main_demo.py
# Open http://127.0.0.1:5000/demo
```
- Live text input testing
- Show API JSON responses
- Demonstrate real-time predictions

---

## 🔧 Troubleshooting

### Model Training Issues
```bash
# If CUDA out of memory
# Edit train_demo.py, reduce batch_size from 16 to 8 or 4

# If too slow on CPU
# Edit train_demo.py, reduce max_samples from 1000 to 500
```

### Import Errors
```bash
# If module not found errors
pip install transformers torch torchvision

# If NLTK data missing  
python -c "import nltk; nltk.download('punkt')"
```

### Dataset Issues
```bash
# If Flickr8k images not found
# Ensure data/flickr8k/images/ contains .jpg files
# Ensure data/flickr8k/captions.txt exists
```

---

## 📈 Expected Results

### Training Performance
- **Training Accuracy**: ~75-85%
- **Validation Accuracy**: ~70-80%  
- **Training Time**: 5-10 minutes (CPU), 2-3 minutes (GPU)

### Model Comparison
- **Text-Only**: Baseline performance
- **Image-Only**: Good for visual content
- **Multimodal**: **Best overall performance** (demonstrates fusion benefits)

---

## 🎉 Success Indicators

✅ **Training Completes Successfully**
- Model saved to `data/models/best_multimodal_model.pth`
- Training curves generated in `results/`
- No CUDA/memory errors

✅ **Predictions Work**
- All three prediction methods return results
- Multimodal shows different probabilities than single modes
- API responds with JSON data

✅ **Web Interface Loads**
- http://127.0.0.1:5000/demo accessible
- Text input generates predictions
- API documentation visible

---

## 💡 Presentation Tips

1. **Start with training** - Show live model training progress
2. **Emphasize innovation** - Highlight attention fusion mechanism  
3. **Show comparisons** - Demonstrate multimodal > single modal
4. **Interactive demo** - Let audience test with their own text
5. **Explain scaling** - Mention how this works with larger datasets

---

## 🚀 Ready to Start?

1. **Activate environment**: `venv_demo\Scripts\activate`
2. **Train model**: `python train_demo.py`
3. **Test predictions**: `python demo_predict.py` 
4. **Launch demo**: `python main_demo.py`
5. **Present confidently!** 🎯

The lightweight version preserves all core functionality while being presentation-ready in minutes instead of hours!
