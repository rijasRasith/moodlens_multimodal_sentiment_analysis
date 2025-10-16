"""
Multimodal Sentiment Analysis with Attention Fusion
====================================================

Author: Rasith Novfal S
Project: Modern Multimodal Sentiment Analysis using DistilBERT + MobileNetV2

This project implements multimodal sentiment analysis using attention fusion
to combine text and image features for enhanced sentiment prediction.

Architecture:
- Text Processing: DistilBERT (pre-trained transformer)
- Image Processing: MobileNetV2 (pre-trained CNN)
- Fusion: Multi-head attention mechanism
- Dataset: Flickr8k with synthetic sentiment labels

Key Innovation: Attention-based fusion that dynamically weights the importance
of text vs image features for each prediction.
"""

import torch
from flask import Flask, request, jsonify
from flask_cors import CORS
import base64
from io import BytesIO
from PIL import Image
import json
import os

from src.models.text_model import LightweightTextModel
from src.models.enhanced_image_model import EnhancedImageModel, get_enhanced_image_transforms
from src.models.enhanced_multimodal_model import EnhancedMultimodalModel
from transformers import DistilBertTokenizer

# Initialize Flask app
app = Flask(__name__)
CORS(app)

# Global variables
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
MODEL_PATH = 'celeba_training_output/models/full_enhanced_best.pth'  # Updated for CelebA models
sentiment_labels = {0: "negative", 1: "neutral", 2: "positive"}

# Initialize models and tokenizer
print("🚀 Initializing CelebA-Trained Multimodal Sentiment Analysis Demo")
print(f"📱 Device: {DEVICE}")
print(f"🎭 Optimized for face-centric sentiment analysis (CelebA-trained)")

tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
image_transforms = get_enhanced_image_transforms()

# Initialize enhanced models for CelebA
text_model = LightweightTextModel(num_classes=3, is_for_multimodal=True)
image_model = EnhancedImageModel(num_classes=3, is_for_multimodal=True, face_aware=True) 
multimodal_model = EnhancedMultimodalModel(text_model, image_model, num_classes=3)

# Load trained weights if available
try:
    multimodal_model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    multimodal_model.to(DEVICE)
    multimodal_model.eval()
    print(f"✅ Loaded trained model from {MODEL_PATH}")
    model_trained = True
except Exception as e:
    print(f"⚠️ Could not load trained model: {e}")
    print("💡 Using untrained model for demo purposes")
    multimodal_model.to(DEVICE)
    model_trained = False

# Initialize standalone models for individual predictions
text_model_standalone = LightweightTextModel(num_classes=3, is_for_multimodal=False).to(DEVICE)
image_model_standalone = EnhancedImageModel(num_classes=3, is_for_multimodal=False, face_aware=True).to(DEVICE)

print("🎯 Demo server ready!")

def predict_text_sentiment(text):
    """Predict sentiment from text only"""
    encoded = tokenizer(
        text, padding=True, truncation=True, max_length=128, return_tensors='pt'
    )
    input_ids = encoded['input_ids'].to(DEVICE)
    attention_mask = encoded['attention_mask'].to(DEVICE)
    
    with torch.no_grad():
        outputs = text_model_standalone(input_ids, attention_mask)
        probabilities = outputs.cpu().numpy()[0]
        
    return {
        'negative': float(probabilities[0]),
        'neutral': float(probabilities[1]), 
        'positive': float(probabilities[2]),
        'predicted_class': sentiment_labels[probabilities.argmax()]
    }

def predict_image_sentiment(image):
    """Predict sentiment from image only"""
    image_tensor = image_transforms(image).unsqueeze(0).to(DEVICE)
    
    with torch.no_grad():
        outputs = image_model_standalone(image_tensor)
        probabilities = outputs.cpu().numpy()[0]
        
    return {
        'negative': float(probabilities[0]),
        'neutral': float(probabilities[1]),
        'positive': float(probabilities[2]),
        'predicted_class': sentiment_labels[probabilities.argmax()]
    }

def predict_multimodal_sentiment(text, image):
    """Predict sentiment from both text and image"""
    # Encode text
    encoded = tokenizer(
        text, padding=True, truncation=True, max_length=128, return_tensors='pt'
    )
    input_ids = encoded['input_ids'].to(DEVICE)
    attention_mask = encoded['attention_mask'].to(DEVICE)
    
    # Process image
    image_tensor = image_transforms(image).unsqueeze(0).to(DEVICE)
    
    with torch.no_grad():
        outputs = multimodal_model(input_ids, attention_mask, image_tensor)
        probabilities = outputs.cpu().numpy()[0]
        
    return {
        'negative': float(probabilities[0]),
        'neutral': float(probabilities[1]),
        'positive': float(probabilities[2]),
        'predicted_class': sentiment_labels[probabilities.argmax()]
    }

@app.route("/", methods=['GET'])
def home():
    """API documentation endpoint"""
    return jsonify({
        'message': 'Multimodal Sentiment Analysis Demo API',
        'model_trained': model_trained,
        'device': str(DEVICE),
        'endpoints': {
            '/text': 'POST - Text-only sentiment analysis',
            '/image': 'POST - Image-only sentiment analysis', 
            '/multimodal': 'POST - Multimodal sentiment analysis',
            '/health': 'GET - Health check'
        },
        'example_usage': {
            'text': {
                'method': 'POST',
                'body': {'text': 'I love this beautiful day!'}
            },
            'multimodal': {
                'method': 'POST', 
                'body': {
                    'text': 'Amazing sunset!',
                    'image': 'base64_encoded_image_data'
                }
            }
        }
    })

@app.route("/health", methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model_trained,
        'device': str(DEVICE)
    })

@app.route("/text", methods=['POST'])
def text_analysis():
    """Text-only sentiment analysis"""
    try:
        data = request.get_json()
        text = data.get('text', '')
        
        if not text:
            return jsonify({'error': 'No text provided'}), 400
            
        result = predict_text_sentiment(text)
        
        return jsonify({
            'success': True,
            'input': {'text': text},
            'prediction': result,
            'method': 'text_only'
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route("/image", methods=['POST'])
def image_analysis():
    """Image-only sentiment analysis"""
    try:
        data = request.get_json()
        image_data = data.get('image', '')
        
        if not image_data:
            return jsonify({'error': 'No image provided'}), 400
        
        # Decode base64 image
        try:
            decoded_file = base64.b64decode(image_data)
            image = Image.open(BytesIO(decoded_file)).convert('RGB')
        except Exception as e:
            return jsonify({'error': f'Invalid image data: {str(e)}'}), 400
        
        result = predict_image_sentiment(image)
        
        return jsonify({
            'success': True,
            'input': {'image_size': image.size},
            'prediction': result,
            'method': 'image_only'
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route("/multimodal", methods=['POST'])
def multimodal_analysis():
    """Multimodal sentiment analysis"""
    try:
        data = request.get_json()
        text = data.get('text', '')
        image_data = data.get('image', '')
        
        if not text or not image_data:
            return jsonify({'error': 'Both text and image are required'}), 400
        
        # Decode base64 image
        try:
            decoded_file = base64.b64decode(image_data)
            image = Image.open(BytesIO(decoded_file)).convert('RGB')
        except Exception as e:
            return jsonify({'error': f'Invalid image data: {str(e)}'}), 400
        
        # Get predictions from all methods
        text_result = predict_text_sentiment(text)
        image_result = predict_image_sentiment(image)
        multimodal_result = predict_multimodal_sentiment(text, image)
        
        return jsonify({
            'success': True,
            'input': {
                'text': text,
                'image_size': image.size
            },
            'predictions': {
                'text_only': text_result,
                'image_only': image_result,
                'multimodal': multimodal_result
            },
            'method': 'multimodal'
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route("/demo", methods=['GET'])
def demo_page():
    """Simple demo page"""
    html = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Multimodal Sentiment Analysis Demo</title>
        <style>
            body { font-family: Arial, sans-serif; margin: 40px; }
            .container { max-width: 800px; }
            .section { margin: 20px 0; padding: 20px; border: 1px solid #ddd; border-radius: 5px; }
            input, textarea, button { margin: 10px 0; padding: 10px; }
            button { background: #007bff; color: white; border: none; cursor: pointer; }
            .result { background: #f8f9fa; padding: 15px; margin: 10px 0; border-radius: 5px; }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>🎭 Multimodal Sentiment Analysis Demo</h1>
            
            <div class="section">
                <h2>📝 Text-Only Analysis</h2>
                <textarea id="textInput" placeholder="Enter text here..." rows="3" style="width: 100%;"></textarea>
                <br><button onclick="analyzeText()">Analyze Text</button>
                <div id="textResult" class="result" style="display:none;"></div>
            </div>
            
            <div class="section">
                <h2>📊 API Endpoints</h2>
                <ul>
                    <li><strong>POST /text</strong> - Text-only analysis</li>
                    <li><strong>POST /image</strong> - Image-only analysis</li>
                    <li><strong>POST /multimodal</strong> - Combined analysis</li>
                    <li><strong>GET /health</strong> - Health check</li>
                </ul>
            </div>
            
            <div class="section">
                <h2>🔧 Model Information</h2>
                <p><strong>Model Status:</strong> """ + ("Trained" if model_trained else "Demo Mode") + """</p>
                <p><strong>Device:</strong> """ + str(DEVICE) + """</p>
                <p><strong>Architecture:</strong> DistilBERT + MobileNetV2 + Attention Fusion</p>
            </div>
        </div>
        
        <script>
            async function analyzeText() {
                const text = document.getElementById('textInput').value;
                if (!text) { alert('Please enter some text'); return; }
                
                try {
                    const response = await fetch('/text', {
                        method: 'POST',
                        headers: {'Content-Type': 'application/json'},
                        body: JSON.stringify({text: text})
                    });
                    const result = await response.json();
                    
                    document.getElementById('textResult').style.display = 'block';
                    document.getElementById('textResult').innerHTML = 
                        '<h3>Result:</h3>' +
                        '<p><strong>Prediction:</strong> ' + result.prediction.predicted_class + '</p>' +
                        '<p><strong>Confidence:</strong></p>' +
                        '<ul>' +
                        '<li>Negative: ' + (result.prediction.negative * 100).toFixed(2) + '%</li>' +
                        '<li>Neutral: ' + (result.prediction.neutral * 100).toFixed(2) + '%</li>' +
                        '<li>Positive: ' + (result.prediction.positive * 100).toFixed(2) + '%</li>' +
                        '</ul>';
                } catch (error) {
                    alert('Error: ' + error);
                }
            }
        </script>
    </body>
    </html>
    """
    return html

if __name__ == "__main__":
    print("\n🌐 Starting Flask API server...")
    print("📱 Available endpoints:")
    print("   - http://127.0.0.1:5000/demo (Demo page)")
    print("   - http://127.0.0.1:5000/ (API documentation)")
    print("   - http://127.0.0.1:5000/health (Health check)")
    print("\n✨ Server starting...")
    
    app.run(host='127.0.0.1', port=5000, debug=False)
