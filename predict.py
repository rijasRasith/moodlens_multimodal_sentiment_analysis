"""
Production Prediction Interface - Multimodal Sentiment Analysis
==============================================================

Author: Rasith Novfal S
Description: Production-ready prediction interface for CelebA-trained
multimodal sentiment analysis models with face-aware processing.

Features:
- Uses trained models from train_celeba_colab.py
- Supports all 5 model variants
- CelebA dataset compatible
- Google Drive model loading
- Face-aware processing
"""

import torch
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np
import argparse
import os
from transformers import DistilBertTokenizer
import sys

# Import current model architecture
from src.models.text_model import LightweightTextModel
from src.models.enhanced_image_model import EnhancedImageModel
from src.models.enhanced_multimodal_model import (
    EnhancedMultimodalModel, 
    TwoStageMultimodalModel,
    create_enhanced_multimodal_models
)
from src.preprocessing.face_detection import detect_face_in_image

class CelebAPredictor:
    def __init__(self, model_dir='celeba_training_output/models', model_name='with_gating', device='auto'):
        """
        Initialize CelebA-trained multimodal predictor
        
        Args:
            model_dir: Directory containing trained models
            model_name: Model variant to use ('basic_fusion', 'with_gating', 'with_attention', 'full_enhanced', 'two_stage')
            device: Device to use ('auto', 'cuda', 'cpu')
        """
        # Device setup
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
            
        self.sentiment_labels = {0: "Negative 😞", 1: "Neutral 😐", 2: "Positive 😊"}
        self.model_name = model_name
        
        # Check for Google Drive path first (Colab environment)
        self.model_dir = model_dir
        if not os.path.exists(model_dir):
            colab_path = '/content/drive/MyDrive/celeba_training_output/models'
            if os.path.exists(colab_path):
                self.model_dir = colab_path
                print(f"🔗 Using Google Drive models: {colab_path}")
            else:
                print(f"⚠️ Model directory not found: {model_dir}")
                print("💡 Please run training first: !python train_celeba_colab.py")
        
        # Initialize base models
        self.text_model = LightweightTextModel(num_classes=3, is_for_multimodal=True)
        self.image_model = EnhancedImageModel(num_classes=3, is_for_multimodal=True, face_aware=True)
        
        # Create all model variants
        self.models = create_enhanced_multimodal_models(self.text_model, self.image_model, 3)
        
        # Load the specified model
        self.load_model(model_name)
        
        # Initialize tokenizer and transforms
        self.tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
        self.image_transforms = self._get_image_transforms()
    
    def _get_image_transforms(self):
        """Get image transforms compatible with current implementation"""
        import torchvision.transforms as transforms
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
    
    def load_model(self, model_name):
        """Load a specific trained model"""
        model_path = os.path.join(self.model_dir, f'{model_name}_best.pth')
        
        if not os.path.exists(model_path):
            print(f"❌ Model file not found: {model_path}")
            print("Available models:")
            if os.path.exists(self.model_dir):
                for file in os.listdir(self.model_dir):
                    if file.endswith('_best.pth'):
                        print(f"   - {file.replace('_best.pth', '')}")
            return False
            
        try:
            self.current_model = self.models[model_name]
            state_dict = torch.load(model_path, map_location=self.device)
            self.current_model.load_state_dict(state_dict)
            self.current_model.to(self.device)
            self.current_model.eval()
            print(f"✅ Model loaded: {model_name} from {model_path}")
            return True
        except Exception as e:
            print(f"❌ Error loading model {model_name}: {e}")
            return False
    
    def predict_multimodal(self, text, image_path):
        """Predict sentiment using both text and image with face detection"""
        # Encode text
        encoded = self.tokenizer(
            text, padding=True, truncation=True, max_length=128, return_tensors='pt'
        )
        input_ids = encoded['input_ids'].to(self.device)
        attention_mask = encoded['attention_mask'].to(self.device)
        
        # Load and preprocess image
        image = Image.open(image_path).convert('RGB')
        image_tensor = self.image_transforms(image).unsqueeze(0).to(self.device)
        
        # Detect face in image
        has_face = detect_face_in_image(np.array(image))
        has_face_tensor = torch.tensor([has_face], dtype=torch.bool).to(self.device)
        
        with torch.no_grad():
            if hasattr(self.current_model, 'forward'):
                outputs = self.current_model(input_ids, attention_mask, image_tensor, has_face_tensor)
                
                # Handle different output formats
                if isinstance(outputs, dict):
                    logits = outputs['logits']
                else:
                    logits = outputs
                    
                probabilities = torch.softmax(logits, dim=1)
                probabilities = probabilities.cpu().numpy()[0]
                predicted_class = np.argmax(probabilities)
            else:
                print("❌ Model not properly loaded")
                return None, None
        
        return predicted_class, probabilities
    
    def predict_text_only(self, text):
        """Predict sentiment using only text (for comparison)"""
        standalone_text_model = LightweightTextModel(num_classes=3, is_for_multimodal=False)
        standalone_text_model.to(self.device)
        standalone_text_model.eval()
        
        # Encode text
        encoded = self.tokenizer(
            text, padding=True, truncation=True, max_length=128, return_tensors='pt'
        )
        input_ids = encoded['input_ids'].to(self.device)
        attention_mask = encoded['attention_mask'].to(self.device)
        
        with torch.no_grad():
            outputs = standalone_text_model(input_ids, attention_mask)
            probabilities = torch.softmax(outputs, dim=1)
            probabilities = probabilities.cpu().numpy()[0]
            predicted_class = np.argmax(probabilities)
        
        return predicted_class, probabilities
    
    def predict_image_only(self, image_path):
        """Predict sentiment using only image (for comparison)"""
        standalone_image_model = EnhancedImageModel(num_classes=3, is_for_multimodal=False, face_aware=True)
        standalone_image_model.to(self.device)
        standalone_image_model.eval()
        
        # Load and preprocess image
        image = Image.open(image_path).convert('RGB')
        image_tensor = self.image_transforms(image).unsqueeze(0).to(self.device)
        
        # Detect face in image
        has_face = detect_face_in_image(np.array(image))
        has_face_tensor = torch.tensor([has_face], dtype=torch.bool).to(self.device)
        
        with torch.no_grad():
            outputs = standalone_image_model(image_tensor, has_face_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            probabilities = probabilities.cpu().numpy()[0]
            predicted_class = np.argmax(probabilities)
        
        return predicted_class, probabilities
    
    def predict_single(self, text, image_path):
        """Simple prediction interface - returns best prediction"""
        pred_class, probs = self.predict_multimodal(text, image_path)
        if pred_class is not None:
            confidence = probs[pred_class]
            sentiment = self.sentiment_labels[pred_class]
            return {
                'prediction': sentiment,
                'confidence': float(confidence),
                'class': int(pred_class),
                'probabilities': {
                    'negative': float(probs[0]),
                    'neutral': float(probs[1]), 
                    'positive': float(probs[2])
                },
                'model_used': self.model_name
            }
        return None
    
    def compare_models(self, text, image_path):
        """Compare all available model variants"""
        print(f"\n🔍 Comparing all models on:")
        print(f"   📝 Text: \"{text}\"")
        print(f"   🖼️ Image: {os.path.basename(image_path)}")
        print("=" * 60)
        
        results = {}
        
        # Test each model variant
        for model_name in ['basic_fusion', 'with_gating', 'with_attention', 'full_enhanced', 'two_stage']:
            if self.load_model(model_name):
                pred_class, probs = self.predict_multimodal(text, image_path)
                if pred_class is not None:
                    confidence = probs[pred_class]
                    sentiment = self.sentiment_labels[pred_class]
                    results[model_name] = {
                        'prediction': sentiment,
                        'confidence': confidence,
                        'class': pred_class
                    }
                    print(f"🤖 {model_name:15}: {sentiment} (conf: {confidence:.3f})")
        
        return results

def main():
    """Main command-line interface"""
    parser = argparse.ArgumentParser(description='CelebA Multimodal Sentiment Analysis Prediction')
    parser.add_argument('--text', '-t', type=str, required=True,
                        help='Text caption to analyze')
    parser.add_argument('--image', '-i', type=str, required=True,
                        help='Path to image file')
    parser.add_argument('--model', '-m', type=str, default='with_gating',
                        choices=['basic_fusion', 'with_gating', 'with_attention', 'full_enhanced', 'two_stage'],
                        help='Model variant to use (default: with_gating - best performing)')
    parser.add_argument('--model_dir', type=str, default='celeba_training_output/models',
                        help='Directory containing trained models')
    parser.add_argument('--device', type=str, default='auto',
                        choices=['auto', 'cuda', 'cpu'],
                        help='Device to use for inference')
    parser.add_argument('--compare', action='store_true',
                        help='Compare all model variants')
    
    args = parser.parse_args()
    
    # Validate inputs
    if not os.path.exists(args.image):
        print(f"❌ Image file not found: {args.image}")
        return
    
    print("🎭 CelebA Multimodal Sentiment Analysis")
    print("="*60)
    print(f"📝 Text: \"{args.text}\"")
    print(f"🖼️ Image: {args.image}")
    print(f"🤖 Model: {args.model}")
    print("="*60)
    
    try:
        # Initialize predictor
        predictor = CelebAPredictor(
            model_dir=args.model_dir,
            model_name=args.model,
            device=args.device
        )
        
        if args.compare:
            # Compare all models
            predictor.compare_models(args.text, args.image)
        else:
            # Single prediction
            result = predictor.predict_single(args.text, args.image)
            
            if result:
                print(f"\n🎯 PREDICTION RESULT:")
                print(f"   Sentiment: {result['prediction']}")
                print(f"   Confidence: {result['confidence']:.3f}")
                print(f"   Model Used: {result['model_used']}")
                print(f"\n📊 Probability Breakdown:")
                for sentiment, prob in result['probabilities'].items():
                    print(f"   {sentiment.title()}: {prob:.3f}")
            else:
                print("❌ Prediction failed")
                
    except Exception as e:
        print(f"❌ Error during prediction: {e}")
        print("\n💡 Troubleshooting:")
        print("1. Ensure models are trained: !python train_celeba_colab.py")
        print("2. Check model directory path")
        print("3. Verify image file exists and is readable")

def demo():
    """Quick demo with sample data"""
    print("🎭 CelebA Prediction Demo")
    print("="*50)
    
    # Sample data
    sample_texts = [
        "A beautiful woman smiling brightly",
        "This person looks sad and depressed",
        "A neutral portrait photo"
    ]
    
    # Check for CelebA sample images
    celeba_dir = "data/celeba/sample_images"
    if os.path.exists(celeba_dir):
        images = [f for f in os.listdir(celeba_dir) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
        if images:
            sample_image = os.path.join(celeba_dir, images[0])
            
            try:
                predictor = CelebAPredictor()
                
                for text in sample_texts:
                    print(f"\n📝 Testing: \"{text}\"")
                    result = predictor.predict_single(text, sample_image)
                    if result:
                        print(f"   🎯 Prediction: {result['prediction']} (conf: {result['confidence']:.3f})")
                    
            except Exception as e:
                print(f"❌ Demo failed: {e}")
                print("💡 Run training first: !python train_celeba_colab.py")
        else:
            print("❌ No sample images found")
    else:
        print("❌ CelebA sample directory not found")
        print(f"💡 Expected: {celeba_dir}")

if __name__ == "__main__":
    if len(sys.argv) == 1:
        # No arguments - run demo
        demo()
    else:
        # Arguments provided - run main CLI
        main()
