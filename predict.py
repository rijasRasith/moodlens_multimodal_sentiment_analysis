"""
Prediction Demo - Multimodal Sentiment Analysis
==============================================

Author: Rasith Novfal S
Description: Demo script that compares text-only, image-only, and
multimodal sentiment predictions to demonstrate fusion benefits.
"""

import torch
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np
from transformers import DistilBertTokenizer

# Import our models
from src.models.text_model import LightweightTextModel
from src.models.image_model import LightweightImageModel, get_image_transforms
from src.models.multimodal_model import LightweightMultimodalModel

class MultimodalPredictor:
    def __init__(self, model_path='data/models/best_multimodal_model.pth', device='cpu'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.sentiment_labels = {0: "Negative 😞", 1: "Neutral 😐", 2: "Positive 😊"}
        
        # Initialize models
        self.text_model = LightweightTextModel(num_classes=3, is_for_multimodal=True)
        self.image_model = LightweightImageModel(num_classes=3, is_for_multimodal=True)
        self.multimodal_model = LightweightMultimodalModel(
            self.text_model, self.image_model, num_classes=3
        )
        
        # Load trained weights
        try:
            self.multimodal_model.load_state_dict(torch.load(model_path, map_location=self.device))
            self.multimodal_model.to(self.device)
            self.multimodal_model.eval()
            print(f"✅ Model loaded from {model_path}")
        except Exception as e:
            print(f"❌ Could not load model from {model_path}: {e}")
            print("💡 Please train the model first by running: python train_demo.py")
        
        # Initialize tokenizer and transforms
        self.tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
        self.image_transforms = get_image_transforms()
    
    def predict_text_only(self, text):
        """Predict sentiment using only text"""
        text_model = LightweightTextModel(num_classes=3, is_for_multimodal=False)
        
        # Encode text
        encoded = self.tokenizer(
            text, padding=True, truncation=True, max_length=128, return_tensors='pt'
        )
        input_ids = encoded['input_ids'].to(self.device)
        attention_mask = encoded['attention_mask'].to(self.device)
        
        with torch.no_grad():
            outputs = text_model(input_ids, attention_mask)
            probabilities = outputs.cpu().numpy()[0]
            predicted_class = np.argmax(probabilities)
        
        return predicted_class, probabilities
    
    def predict_image_only(self, image_path):
        """Predict sentiment using only image"""
        image_model = LightweightImageModel(num_classes=3, is_for_multimodal=False)
        
        # Load and preprocess image
        image = Image.open(image_path).convert('RGB')
        image_tensor = self.image_transforms(image).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            outputs = image_model(image_tensor)
            probabilities = outputs.cpu().numpy()[0]
            predicted_class = np.argmax(probabilities)
        
        return predicted_class, probabilities
    
    def predict_multimodal(self, text, image_path):
        """Predict sentiment using both text and image"""
        # Encode text
        encoded = self.tokenizer(
            text, padding=True, truncation=True, max_length=128, return_tensors='pt'
        )
        input_ids = encoded['input_ids'].to(self.device)
        attention_mask = encoded['attention_mask'].to(self.device)
        
        # Load and preprocess image
        image = Image.open(image_path).convert('RGB')
        image_tensor = self.image_transforms(image).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            outputs = self.multimodal_model(input_ids, attention_mask, image_tensor)
            probabilities = outputs.cpu().numpy()[0]
            predicted_class = np.argmax(probabilities)
        
        return predicted_class, probabilities
    
    def visualize_prediction(self, text, image_path):
        """Visualize predictions from all three approaches"""
        # Get predictions
        text_pred, text_probs = self.predict_text_only(text)
        image_pred, image_probs = self.predict_image_only(image_path)
        multimodal_pred, multimodal_probs = self.predict_multimodal(text, image_path)
        
        # Create visualization
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        
        # Display image
        image = Image.open(image_path)
        ax1.imshow(image)
        ax1.set_title('Input Image')
        ax1.axis('off')
        
        # Display text
        ax2.text(0.1, 0.5, f'Input Text:\n"{text}"', transform=ax2.transAxes, 
                fontsize=12, verticalalignment='center', wrap=True)
        ax2.set_title('Input Text')
        ax2.axis('off')
        
        # Probability comparison
        labels = ['Negative', 'Neutral', 'Positive']
        x = np.arange(len(labels))
        width = 0.25
        
        ax3.bar(x - width, text_probs, width, label='Text Only', alpha=0.8)
        ax3.bar(x, image_probs, width, label='Image Only', alpha=0.8)
        ax3.bar(x + width, multimodal_probs, width, label='Multimodal', alpha=0.8)
        
        ax3.set_xlabel('Sentiment')
        ax3.set_ylabel('Probability')
        ax3.set_title('Sentiment Predictions Comparison')
        ax3.set_xticks(x)
        ax3.set_xticklabels(labels)
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # Summary
        summary_text = f"""
Prediction Results:
        
Text Only: {self.sentiment_labels[text_pred]} 
(Confidence: {text_probs[text_pred]:.3f})

Image Only: {self.sentiment_labels[image_pred]} 
(Confidence: {image_probs[image_pred]:.3f})

Multimodal: {self.sentiment_labels[multimodal_pred]} 
(Confidence: {multimodal_probs[multimodal_pred]:.3f})
        """
        
        ax4.text(0.1, 0.5, summary_text, transform=ax4.transAxes, 
                fontsize=11, verticalalignment='center')
        ax4.set_title('Prediction Summary')
        ax4.axis('off')
        
        plt.tight_layout()
        plt.savefig('results/prediction_results.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return {
            'text_only': (text_pred, text_probs),
            'image_only': (image_pred, image_probs),
            'multimodal': (multimodal_pred, multimodal_probs)
        }

def demo_predictions():
    """Run demo predictions on sample data"""
    print("🎭 Multimodal Sentiment Analysis Demo")
    print("=" * 50)
    
    predictor = MultimodalPredictor()
    
    # Find a sample image from Flickr8k
    import os
    sample_dir = "data/flickr8k/images"
    if os.path.exists(sample_dir):
        images = [f for f in os.listdir(sample_dir) if f.endswith('.jpg')]
        if images:
            sample_image = os.path.join(sample_dir, images[0])
            sample_texts = [
                "A happy child playing in the park",
                "This looks really sad and depressing", 
                "Just a normal everyday scene"
            ]
            
            print(f"🖼️ Using sample image: {images[0]}")
            
            for i, text in enumerate(sample_texts):
                print(f"\n📝 Demo {i+1}: {text}")
                results = predictor.visualize_prediction(text, sample_image)
                
                print("Results:")
                for method, (pred, probs) in results.items():
                    confidence = probs[pred]
                    sentiment = predictor.sentiment_labels[pred]
                    print(f"   {method.title()}: {sentiment} ({confidence:.3f})")
        else:
            print("❌ No images found in Flickr8k directory")
    else:
        print("❌ Flickr8k directory not found")
        print("💡 Please ensure you have placed the Flickr8k data correctly")

if __name__ == "__main__":
    demo_predictions()
