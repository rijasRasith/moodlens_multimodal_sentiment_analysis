# 🚀 Deployment Guide: Multimodal Sentiment Analysis Platform

Complete guide for deploying your advanced multimodal sentiment analysis project with **Next.js frontend** on **Vercel** and **PyTorch backend** on **Hugging Face Spaces**.

## 📋 Architecture Overview

```
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   Next.js UI   │────│  Hugging Face    │────│   Google Colab  │
│   (Vercel)     │    │  Spaces API      │    │   (Training)    │
│   - Frontend   │    │  - Model Serving │    │   - New Models  │
│   - Dashboard  │    │  - Inference     │    │   - Experiments │
└─────────────────┘    └──────────────────┘    └─────────────────┘
         │                       │                       │
         │              ┌──────────────────┐            │
         └──────────────│  Hugging Face    │────────────┘
                        │  Hub             │
                        │  - Model Storage │
                        │  - Versioning    │
                        │  - Metadata      │
                        └──────────────────┘
```

## 🎯 Deployment Strategy

### **Phase 1: Hugging Face Backend (FREE)**
- Deploy PyTorch models to Hugging Face Spaces
- Utilize community GPU for inference
- Model storage on Hugging Face Hub

### **Phase 2: Vercel Frontend (FREE)**
- Deploy Next.js application to Vercel
- Connect to Hugging Face Spaces API
- Custom domain and analytics

---

## 🤗 Part 1: Hugging Face Spaces Deployment

### **Step 1: Prepare Your Models**

First, upload your trained models to Hugging Face Hub:

```python
# scripts/upload_models_to_hf.py
from huggingface_hub import HfApi, upload_file, create_repo
import torch
import os

# Initialize Hugging Face API
api = HfApi()

# Your Hugging Face username
HF_USERNAME = "your-username"
REPO_NAME = "multimodal-sentiment-analysis"

# Create repository
try:
    api.create_repo(
        repo_id=f"{HF_USERNAME}/{REPO_NAME}",
        repo_type="model",
        exist_ok=True
    )
    print(f"✅ Repository created: {HF_USERNAME}/{REPO_NAME}")
except:
    print("ℹ️ Repository already exists")

# Upload each model
models = [
    "two_stage_best.pth",
    "with_attention_best.pth", 
    "full_enhanced_best.pth",
    "basic_fusion_best.pth",
    "with_gating_best.pth"
]

for model_file in models:
    model_path = f"celeba_training_output/models/{model_file}"
    if os.path.exists(model_path):
        api.upload_file(
            path_or_fileobj=model_path,
            path_in_repo=f"models/{model_file}",
            repo_id=f"{HF_USERNAME}/{REPO_NAME}",
            repo_type="model"
        )
        print(f"✅ Uploaded {model_file}")
```

### **Step 2: Create Hugging Face Space**

Create a new Space on [Hugging Face Spaces](https://huggingface.co/spaces):

1. **Space Configuration**:
   - **Name**: `multimodal-sentiment-demo`
   - **SDK**: `Gradio`
   - **Hardware**: `CPU Basic` (free) or `GPU T4` (if available)
   - **Visibility**: `Public`

2. **Upload Space Files**:

```python
# app.py (for Hugging Face Space)
import gradio as gr
import torch
import torch.nn as nn
from transformers import DistilBertTokenizer
from PIL import Image
import numpy as np
import sys
import os

# Add your source code to the space
sys.path.append('.')

# Import your models (you'll need to upload the src/ directory)
from src.models.enhanced_multimodal_model import EnhancedMultimodalModel, TwoStageMultimodalModel
from src.models.text_model import LightweightTextModel
from src.models.enhanced_image_model import EnhancedImageModel

# Model configuration
MODELS_CONFIG = {
    'two_stage': {
        'name': 'Two-Stage Training (Best)',
        'description': 'Progressive learning: text-first, then multimodal fusion',
        'accuracy': '90.86%',
        'f1_score': '0.9023'
    },
    'with_attention': {
        'name': 'Cross-Modal Attention', 
        'description': 'Multi-head attention for text-image interaction',
        'accuracy': '90.86%',
        'f1_score': '0.8996'
    },
    'full_enhanced': {
        'name': 'Full Enhanced',
        'description': 'Gating + attention + face-aware processing',
        'accuracy': '89.71%',
        'f1_score': '0.8874'
    },
    'basic_fusion': {
        'name': 'Basic Fusion',
        'description': 'Simple concatenation baseline',
        'accuracy': '89.14%',
        'f1_score': '0.8773'
    },
    'with_gating': {
        'name': 'Gating Mechanism',
        'description': 'Dynamic modality weighting',
        'accuracy': '87.43%',
        'f1_score': '0.8597'
    }
}

class MultimodalPredictor:
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
        self.models = {}
        self.load_models()
    
    def load_models(self):
        """Load all trained models"""
        print("🔄 Loading models...")
        
        for model_id, config in MODELS_CONFIG.items():
            try:
                # Create model architecture
                text_model = LightweightTextModel(num_classes=3, is_for_multimodal=True)
                image_model = EnhancedImageModel(num_classes=3, is_for_multimodal=True, face_aware=True)
                
                if model_id == 'two_stage':
                    model = TwoStageMultimodalModel(text_model, image_model, num_classes=3)
                    model.switch_to_multimodal()  # Set to multimodal mode
                else:
                    from src.models.enhanced_multimodal_model import create_enhanced_multimodal_models
                    models_dict = create_enhanced_multimodal_models(text_model, image_model, num_classes=3)
                    model = models_dict[model_id]
                
                # Load weights
                model_path = f"models/{model_id}_best.pth"
                if os.path.exists(model_path):
                    model.load_state_dict(torch.load(model_path, map_location=self.device))
                    model.to(self.device)
                    model.eval()
                    self.models[model_id] = model
                    print(f"✅ Loaded {config['name']}")
                else:
                    print(f"⚠️ Model file not found: {model_path}")
                    
            except Exception as e:
                print(f"❌ Failed to load {model_id}: {e}")
    
    def predict(self, text, image, model_choice):
        """Make prediction using selected model"""
        if not text and image is None:
            return "Please provide text input and/or upload an image."
        
        if model_choice not in self.models:
            return f"Model {model_choice} not available."
        
        model = self.models[model_choice]
        
        try:
            with torch.no_grad():
                # Process text
                if text:
                    encoded = self.tokenizer(
                        text,
                        padding='max_length',
                        truncation=True,
                        max_length=128,
                        return_tensors='pt'
                    )
                    input_ids = encoded['input_ids'].to(self.device)
                    attention_mask = encoded['attention_mask'].to(self.device)
                else:
                    input_ids = torch.zeros(1, 128, dtype=torch.long).to(self.device)
                    attention_mask = torch.zeros(1, 128, dtype=torch.long).to(self.device)
                
                # Process image
                if image is not None:
                    from torchvision import transforms
                    transform = transforms.Compose([
                        transforms.Resize((224, 224)),
                        transforms.ToTensor(),
                        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
                    ])
                    
                    if isinstance(image, str):  # File path
                        image = Image.open(image).convert('RGB')
                    image_tensor = transform(image).unsqueeze(0).to(self.device)
                    has_face = torch.tensor([True]).to(self.device)
                else:
                    image_tensor = torch.zeros(1, 3, 224, 224).to(self.device)
                    has_face = torch.tensor([False]).to(self.device)
                
                # Forward pass
                if hasattr(model, 'forward'):
                    output = model(input_ids, attention_mask, image_tensor, has_face)
                else:
                    output = model(input_ids, attention_mask)
                
                # Get predictions
                if isinstance(output, dict):
                    logits = output['logits']
                    probabilities = output.get('probabilities', torch.softmax(logits, dim=1))
                else:
                    logits = output
                    probabilities = torch.softmax(logits, dim=1)
                
                probs = probabilities.cpu().numpy()[0]
                predicted_class = int(torch.argmax(logits, dim=1).cpu().numpy()[0])
                
                # Map predictions
                class_names = ['Negative', 'Neutral', 'Positive']
                prediction = class_names[predicted_class]
                confidence = float(probs[predicted_class])
                
                # Format results
                result = f"""
**Prediction**: {prediction}
**Confidence**: {confidence:.1%}

**Detailed Probabilities**:
- Negative: {probs[0]:.1%}
- Neutral: {probs[1]:.1%}  
- Positive: {probs[2]:.1%}

**Model Used**: {MODELS_CONFIG[model_choice]['name']}
**Model Accuracy**: {MODELS_CONFIG[model_choice]['accuracy']}
"""
                return result
                
        except Exception as e:
            return f"Prediction error: {str(e)}"

# Initialize predictor
predictor = MultimodalPredictor()

# Create Gradio interface
def predict_sentiment(text, image, model_choice):
    return predictor.predict(text, image, model_choice)

# Gradio interface
demo = gr.Interface(
    fn=predict_sentiment,
    inputs=[
        gr.Textbox(
            label="Text Input",
            placeholder="Enter text to analyze sentiment... (e.g., 'I love this beautiful sunset!')",
            lines=3
        ),
        gr.Image(
            label="Image Input (Optional)",
            type="pil"
        ),
        gr.Dropdown(
            choices=list(MODELS_CONFIG.keys()),
            value="two_stage",
            label="Select Model"
        )
    ],
    outputs=gr.Markdown(label="Prediction Results"),
    title="🎭 Multimodal Sentiment Analysis - Phase 1, Run 1",
    description="""
    Advanced AI that understands sentiment from both text and images using cutting-edge attention mechanisms.
    
    **Research Highlights**:
    - 🏆 Best Model: Two-Stage Training (90.86% accuracy, 0.9023 F1-score)
    - 🧠 5 different fusion architectures tested
    - 👤 Face-aware processing with 100% face coverage
    - ⚡ Trained on Tesla T4 GPU in just 19 minutes
    
    **Usage**: Provide text, image, or both for multimodal sentiment analysis.
    """,
    examples=[
        ["I'm feeling amazing today!", None, "two_stage"],
        ["This weather is terrible", None, "with_attention"], 
        ["", "path/to/sample/image.jpg", "full_enhanced"],
        ["Beautiful sunset with friends!", "path/to/sample/image.jpg", "two_stage"]
    ],
    theme=gr.themes.Soft()
)

if __name__ == "__main__":
    demo.launch()
```

3. **Requirements for Space**:

```txt
# requirements.txt (for Hugging Face Space)
torch>=2.0.0
torchvision>=0.15.0
transformers>=4.30.0
gradio>=3.40.0
Pillow>=9.0.0
numpy>=1.21.0
opencv-python>=4.7.0
scikit-learn>=1.3.0
```

### **Step 3: Deploy to Hugging Face Spaces**

1. **Upload files** to your Space:
   - `app.py`
   - `requirements.txt` 
   - Your entire `src/` directory
   - Model files in `models/` directory

2. **Space will automatically build** and be available at:
   `https://your-username-multimodal-sentiment-demo.hf.space`

---

## ▲ Part 2: Vercel Frontend Deployment

### **Step 1: Prepare Frontend**

Navigate to your frontend directory:

```bash
cd frontend
```

### **Step 2: Environment Configuration**

Create `.env.local`:

```env
# Backend API Configuration
NEXT_PUBLIC_API_URL=https://your-username-multimodal-sentiment-demo.hf.space
NEXT_PUBLIC_HF_SPACE_URL=https://your-username-multimodal-sentiment-demo.hf.space

# Application Configuration
NEXT_PUBLIC_APP_NAME=Multimodal Sentiment Analysis
NEXT_PUBLIC_APP_VERSION=1.0.0
NEXT_PUBLIC_APP_DESCRIPTION=Advanced multimodal sentiment analysis with attention fusion

# Analytics (Optional)
NEXT_PUBLIC_GA_TRACKING_ID=G-XXXXXXXXXX
```

### **Step 3: Deploy to Vercel**

#### **Option A: Vercel CLI (Recommended)**

```bash
# Install Vercel CLI
npm i -g vercel

# Login to Vercel
vercel login

# Deploy
vercel

# For production deployment
vercel --prod
```

#### **Option B: GitHub Integration**

1. **Push to GitHub**:
   ```bash
   git add .
   git commit -m "feat: complete frontend implementation"
   git push origin main
   ```

2. **Connect to Vercel**:
   - Go to [vercel.com](https://vercel.com)
   - Import your GitHub repository
   - Configure environment variables
   - Deploy automatically

### **Step 4: Configure Domain (Optional)**

1. **Custom Domain**:
   - Add your domain in Vercel dashboard
   - Update DNS records as instructed
   - SSL certificate will be auto-generated

2. **Subdomain**:
   - Use Vercel's provided domain
   - Example: `multimodal-sentiment-analysis.vercel.app`

---

## 🧪 Testing Your Deployment

### **Backend Testing**

Test your Hugging Face Space:

```python
import requests

# Test health endpoint
response = requests.get("https://your-username-multimodal-sentiment-demo.hf.space/")
print(f"Status: {response.status_code}")

# Test prediction endpoint
data = {
    "text": "I love this beautiful day!",
    "model": "two_stage"
}
response = requests.post("https://your-username-multimodal-sentiment-demo.hf.space/predict", json=data)
print(f"Prediction: {response.json()}")
```

### **Frontend Testing**

1. **Local Testing**:
   ```bash
   cd frontend
   npm run build
   npm start
   ```

2. **Production Testing**:
   - Visit your deployed URL
   - Test all 5 models
   - Try text-only, image-only, and multimodal inputs
   - Verify responsive design on mobile/desktop

### **End-to-End Testing Checklist**

- [ ] ✅ All 5 models load and make predictions
- [ ] ✅ Text input validation works
- [ ] ✅ Image upload and processing works
- [ ] ✅ Error handling displays appropriately  
- [ ] ✅ Mobile responsive design functions
- [ ] ✅ Model comparison charts display correctly
- [ ] ✅ Research paper content loads
- [ ] ✅ API integration works seamlessly

---

## 🔧 Troubleshooting

### **Common Issues**

#### **Hugging Face Spaces Issues**

1. **Model Loading Errors**:
   ```python
   # Check if model files exist
   import os
   print(os.listdir('models/'))
   
   # Verify model architecture matches
   # Ensure device compatibility (CPU vs GPU)
   ```

2. **Memory Issues**:
   - Use CPU Basic if GPU T4 unavailable
   - Optimize model loading (load only when needed)
   - Consider model quantization

3. **Gradio Interface Issues**:
   ```python
   # Test individual components
   demo.launch(debug=True, show_error=True)
   ```

#### **Vercel Deployment Issues**

1. **Build Errors**:
   ```bash
   # Clear cache and rebuild
   rm -rf .next
   npm run build
   ```

2. **Environment Variables**:
   - Verify all `NEXT_PUBLIC_*` variables are set
   - Check Vercel dashboard environment settings

3. **API Connection Issues**:
   - Verify CORS headers in Hugging Face Space
   - Check network connectivity between services

### **Performance Optimization**

#### **Hugging Face Spaces**

1. **Model Optimization**:
   ```python
   # Use torch.jit.script for faster inference
   model_scripted = torch.jit.script(model)
   
   # Consider model quantization
   model_quantized = torch.quantization.quantize_dynamic(
       model, {torch.nn.Linear}, dtype=torch.qint8
   )
   ```

2. **Caching**:
   ```python
   # Add caching for repeated predictions
   from functools import lru_cache
   
   @lru_cache(maxsize=100)
   def cached_predict(text_hash, model_name):
       return predict(text, model_name)
   ```

#### **Vercel Frontend**

1. **Image Optimization**:
   ```javascript
   // Use Next.js Image component
   import Image from 'next/image'
   
   <Image
     src="/hero-image.jpg"
     alt="Description"
     width={800}
     height={600}
     priority
   />
   ```

2. **Bundle Optimization**:
   ```javascript
   // Use dynamic imports for large components
   const ModelComparison = dynamic(() => import('./ModelComparison'), {
     loading: () => <div>Loading...</div>
   })
   ```

---

## 📊 Monitoring & Analytics

### **Hugging Face Spaces Analytics**

- Monitor Space usage in HF dashboard
- Track API calls and response times
- Monitor GPU usage (if using GPU)

### **Vercel Analytics**

```javascript
// Add to _app.tsx
import { Analytics } from '@vercel/analytics/react'

export default function App({ Component, pageProps }) {
  return (
    <>
      <Component {...pageProps} />
      <Analytics />
    </>
  )
}
```

### **Custom Analytics**

```javascript
// Track model usage
export function trackModelUsage(modelName, inputType) {
  if (typeof window !== 'undefined' && window.gtag) {
    window.gtag('event', 'model_prediction', {
      model_name: modelName,
      input_type: inputType,
      timestamp: new Date().toISOString()
    })
  }
}
```

---

## 💰 Cost Analysis

### **Current Setup (FREE)**

- **Hugging Face Spaces**: $0/month (Community GPU)
- **Vercel**: $0/month (Hobby plan)
- **Total**: $0/month

### **Scaling Options**

#### **Hugging Face Spaces Pro** ($9/month)
- Persistent storage
- Always-on inference
- Better GPU access
- Custom domains

#### **Vercel Pro** ($20/month)
- Custom domains
- Advanced analytics
- Increased bandwidth
- Team collaboration

### **Traffic Projections**

- **Current**: 1K-10K requests/month (Free tier sufficient)
- **Growth**: 100K+ requests/month (Consider paid tiers)

---

## 🚀 Production Checklist

### **Pre-Launch**

- [ ] ✅ All models tested and working
- [ ] ✅ Error handling implemented
- [ ] ✅ Loading states and UX polished
- [ ] ✅ Mobile responsive design verified
- [ ] ✅ SEO meta tags configured
- [ ] ✅ Analytics tracking setup
- [ ] ✅ Performance optimization completed

### **Post-Launch**

- [ ] ✅ Monitor error rates and performance
- [ ] ✅ Collect user feedback
- [ ] ✅ A/B test different UI layouts
- [ ] ✅ Plan Phase 1, Run 2 improvements
- [ ] ✅ Document lessons learned

---

## 🎯 Success Metrics

### **Technical Metrics**
- **Uptime**: >99.5%
- **Response Time**: <2 seconds
- **Error Rate**: <1%
- **Mobile Usage**: >40%

### **User Engagement**
- **Model Usage**: Track which models are most popular
- **Input Types**: Monitor text vs image vs multimodal usage
- **Session Duration**: Average time spent exploring
- **Return Visits**: User retention rate

---

## 🔮 Next Steps (Phase 1, Run 2)

### **Backend Enhancements**
1. **Model Optimization**: Hyperparameter tuning
2. **New Architectures**: Vision Transformers integration
3. **Larger Dataset**: Full CelebA (202K+ samples)
4. **Real-time Training**: Continuous learning pipeline

### **Frontend Improvements**
1. **Advanced Analytics**: Detailed performance dashboards
2. **User Accounts**: Save predictions and history
3. **Batch Processing**: Multiple file uploads
4. **Comparison Tools**: Side-by-side model comparison

### **Infrastructure Scaling**
1. **CDN Integration**: Global content delivery
2. **Database**: User data and analytics storage
3. **API Rate Limiting**: Prevent abuse
4. **Monitoring**: Advanced error tracking

---

**🎉 Congratulations!** You now have a production-ready multimodal sentiment analysis platform showcasing your research with 90%+ accuracy results, deployed on industry-standard infrastructure at zero cost.

Your platform demonstrates:
- ✅ **5 Advanced AI Models** with comprehensive performance comparison
- ✅ **Professional UI** with modern design and smooth interactions  
- ✅ **Live Demo Interface** for real-time sentiment analysis
- ✅ **Research Documentation** with complete Phase 1, Run 1 results
- ✅ **Scalable Architecture** ready for future enhancements

**Next**: Start collecting user feedback and planning Phase 1, Run 2 improvements! 🚀
