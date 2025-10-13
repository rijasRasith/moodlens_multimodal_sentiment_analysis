"""
Training Script - Multimodal Sentiment Analysis
==============================================

Author: Rasith Novfal S
Description: Training pipeline for multimodal sentiment analysis using
Flickr8k dataset with synthetic sentiment labels.

Features:
- Fast training (5-10 minutes)
- Automatic model saving
- Performance visualization
- Synthetic sentiment label generation
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import matplotlib.pyplot as plt
import numpy as np
import os
from sklearn.metrics import confusion_matrix
import time
from PIL import Image
import pandas as pd

# Import models
from src.models.text_model import LightweightTextModel
from src.models.image_model import LightweightImageModel
from src.models.multimodal_model import LightweightMultimodalModel

# Simple dataset without NLTK dependencies
class SimpleFlickrDataset(Dataset):
    def __init__(self, flickr_path, max_samples=500):
        self.flickr_path = flickr_path
        self.max_samples = max_samples
        
        # Load captions
        captions_file = os.path.join(flickr_path, 'captions.txt')
        self.df = pd.read_csv(captions_file)
        
        # Take first caption per image and limit samples
        self.df = self.df.groupby('image').first().reset_index()
        if len(self.df) > max_samples:
            self.df = self.df.sample(n=max_samples, random_state=42).reset_index(drop=True)
        
        # Simple rule-based sentiment assignment
        self.df['sentiment'] = self.df['caption'].apply(self._assign_sentiment)
        
        # Image transforms
        from torchvision import transforms
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        # Initialize tokenizer
        from transformers import DistilBertTokenizer
        self.tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
        
        print(f"✅ Simple dataset loaded: {len(self.df)} samples")
        print(f"Sentiment distribution: {self.df['sentiment'].value_counts().to_dict()}")
    
    def _assign_sentiment(self, caption):
        """Simple sentiment assignment based on keywords"""
        caption_lower = caption.lower()
        
        positive_words = ['happy', 'smile', 'fun', 'play', 'beautiful', 'sunny', 'bright', 'colorful']
        negative_words = ['sad', 'dark', 'alone', 'broken', 'dirty', 'old', 'fight']
        
        pos_count = sum(1 for word in positive_words if word in caption_lower)
        neg_count = sum(1 for word in negative_words if word in caption_lower)
        
        if pos_count > neg_count:
            return 2  # positive
        elif neg_count > pos_count:
            return 0  # negative
        else:
            return 1  # neutral
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        
        # Load image
        image_path = os.path.join(self.flickr_path, 'Images', row['image'])
        try:
            image = Image.open(image_path).convert('RGB')
            image = self.transform(image)
        except:
            image = torch.zeros(3, 224, 224)  # Fallback
        
        # Process text
        caption = str(row['caption'])
        encoded = self.tokenizer(
            caption,
            padding='max_length',
            truncation=True,
            max_length=128,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoded['input_ids'].squeeze(0),
            'attention_mask': encoded['attention_mask'].squeeze(0),
            'image': image,
            'label': torch.tensor(row['sentiment'], dtype=torch.long)
        }

def train_model():
    print("🚀 Starting Simple Training Demo")
    print("=" * 50)
    
    # Configuration  
    flickr_path = "data/flickr8k"
    batch_size = 8  # Reduced for compatibility
    epochs = 3     # Reduced for demo
    max_samples = 200  # Very small for quick demo
    
    # Check data
    if not os.path.exists(flickr_path):
        print(f"❌ Flickr8k data not found at {flickr_path}")
        return
    
    # Create dataset
    print("📁 Loading simple dataset...")
    dataset = SimpleFlickrDataset(flickr_path, max_samples=max_samples)
    
    # Split dataset
    from torch.utils.data import random_split
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
    
    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    print(f"✅ Training samples: {len(train_dataset)}")
    print(f"✅ Validation samples: {len(val_dataset)}")
    
    # Initialize models
    print("\n🤖 Initializing models...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    text_model = LightweightTextModel(num_classes=3, is_for_multimodal=True)
    image_model = LightweightImageModel(num_classes=3, is_for_multimodal=True)
    multimodal_model = LightweightMultimodalModel(text_model, image_model, num_classes=3)
    multimodal_model.to(device)
    
    print(f"✅ Models initialized on {device}")
    
    # Training setup
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(multimodal_model.parameters(), lr=0.001)
    
    # Training loop
    print(f"\n🎯 Starting training for {epochs} epochs...")
    
    train_losses = []
    train_accuracies = []
    
    for epoch in range(epochs):
        print(f"\n📅 Epoch {epoch+1}/{epochs}")
        
        # Training
        multimodal_model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for batch_idx, batch in enumerate(train_loader):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            images = batch['image'].to(device)
            labels = batch['label'].to(device)
            
            optimizer.zero_grad()
            outputs = multimodal_model(input_ids, attention_mask, images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            if batch_idx % 5 == 0:
                print(f'  Batch {batch_idx}/{len(train_loader)}, Loss: {loss.item():.4f}')
        
        epoch_loss = running_loss / len(train_loader)
        epoch_acc = correct / total
        
        train_losses.append(epoch_loss)
        train_accuracies.append(epoch_acc)
        
        print(f"  📊 Epoch {epoch+1} - Loss: {epoch_loss:.4f}, Accuracy: {epoch_acc:.4f}")
    
    # Save model
    os.makedirs('data/models', exist_ok=True)
    torch.save(multimodal_model.state_dict(), 'data/models/simple_multimodal_model.pth')
    print(f"\n💾 Model saved to data/models/simple_multimodal_model.pth")
    
    # Plot results
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(range(1, epochs+1), train_losses, 'b-', label='Training Loss')
    plt.title('Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    
    plt.subplot(1, 2, 2)
    plt.plot(range(1, epochs+1), train_accuracies, 'r-', label='Training Accuracy')
    plt.title('Training Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    os.makedirs('results', exist_ok=True)
    plt.savefig('results/simple_training_results.png')
    plt.show()
    
    print(f"\n🎉 Training completed!")
    print(f"📊 Final accuracy: {train_accuracies[-1]:.4f}")
    print(f"📈 Results saved to results/simple_training_results.png")

if __name__ == "__main__":
    train_model()
