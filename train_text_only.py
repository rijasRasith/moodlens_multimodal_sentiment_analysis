"""
Text-Only Training Script
=========================

Author: Rasith Novfal S
Description: Train text-only sentiment analysis model for comparison
with multimodal approach.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import os
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import time

from src.models.text_model import LightweightTextModel
from src.dataset_generators.text_dataset import create_text_dataloaders

class TextOnlyTrainer:
    def __init__(self, device='cpu'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        print(f"🔥 Using device: {self.device}")
        
        self.train_losses = []
        self.train_accuracies = []
        self.val_losses = []
        self.val_accuracies = []
    
    def train_epoch(self, model, train_loader, optimizer, criterion):
        model.train()
        running_loss = 0.0
        correct_predictions = 0
        total_predictions = 0
        
        for batch_idx, batch in enumerate(train_loader):
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            labels = batch['label'].to(self.device)
            
            optimizer.zero_grad()
            
            # Forward pass
            outputs = model(input_ids, attention_mask)
            loss = criterion(outputs, labels)
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            # Statistics
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total_predictions += labels.size(0)
            correct_predictions += (predicted == labels).sum().item()
            
            if batch_idx % 10 == 0:
                print(f'Batch {batch_idx}/{len(train_loader)}, Loss: {loss.item():.4f}')
        
        epoch_loss = running_loss / len(train_loader)
        epoch_acc = correct_predictions / total_predictions
        
        return epoch_loss, epoch_acc
    
    def validate_epoch(self, model, val_loader, criterion):
        model.eval()
        running_loss = 0.0
        correct_predictions = 0
        total_predictions = 0
        all_predictions = []
        all_labels = []
        
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['label'].to(self.device)
                
                outputs = model(input_ids, attention_mask)
                loss = criterion(outputs, labels)
                
                running_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total_predictions += labels.size(0)
                correct_predictions += (predicted == labels).sum().item()
                
                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        epoch_loss = running_loss / len(val_loader)
        epoch_acc = correct_predictions / total_predictions
        
        return epoch_loss, epoch_acc, all_predictions, all_labels
    
    def train(self, model, train_loader, val_loader, epochs=5, lr=0.001):
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=lr)
        
        print(f"🚀 Starting text-only training for {epochs} epochs...")
        
        best_val_acc = 0.0
        
        for epoch in range(epochs):
            print(f"\n📅 Epoch {epoch+1}/{epochs}")
            print("-" * 50)
            
            # Training
            start_time = time.time()
            train_loss, train_acc = self.train_epoch(model, train_loader, optimizer, criterion)
            
            # Validation
            val_loss, val_acc, val_predictions, val_labels = self.validate_epoch(model, val_loader, criterion)
            
            epoch_time = time.time() - start_time
            
            # Store metrics
            self.train_losses.append(train_loss)
            self.train_accuracies.append(train_acc)
            self.val_losses.append(val_loss)
            self.val_accuracies.append(val_acc)
            
            print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
            print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
            print(f"Time: {epoch_time:.2f}s")
            
            # Save best model
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                self.save_model(model, 'best_text_only_model.pth')
                print(f"💾 New best text-only model saved! Accuracy: {best_val_acc:.4f}")
        
        print(f"\n🎉 Text-only training completed! Best validation accuracy: {best_val_acc:.4f}")
        
        # Generate results
        self.plot_training_curves('text_only')
        self.plot_confusion_matrix(val_labels, val_predictions, 'text_only')
        
        return best_val_acc
    
    def save_model(self, model, filename):
        os.makedirs('data/models', exist_ok=True)
        torch.save(model.state_dict(), f'data/models/{filename}')
    
    def plot_training_curves(self, model_type):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        
        # Accuracy plot
        epochs = range(1, len(self.train_accuracies) + 1)
        ax1.plot(epochs, self.train_accuracies, 'b-', label='Training Accuracy')
        ax1.plot(epochs, self.val_accuracies, 'r-', label='Validation Accuracy')
        ax1.set_title(f'{model_type.title()} Model Accuracy')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Accuracy')
        ax1.legend()
        ax1.grid(True)
        
        # Loss plot
        ax2.plot(epochs, self.train_losses, 'b-', label='Training Loss')
        ax2.plot(epochs, self.val_losses, 'r-', label='Validation Loss')
        ax2.set_title(f'{model_type.title()} Model Loss')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.legend()
        ax2.grid(True)
        
        plt.tight_layout()
        os.makedirs('results', exist_ok=True)
        plt.savefig(f'results/{model_type}_training_curves.png', dpi=300, bbox_inches='tight')
        plt.show()
        print(f"📊 {model_type} training curves saved to results/{model_type}_training_curves.png")
    
    def plot_confusion_matrix(self, true_labels, predictions, model_type):
        cm = confusion_matrix(true_labels, predictions)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Negative', 'Neutral', 'Positive'],
                   yticklabels=['Negative', 'Neutral', 'Positive'])
        plt.title(f'{model_type.title()} Model - Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.tight_layout()
        plt.savefig(f'results/{model_type}_confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Print classification report
        print(f"\n📈 {model_type.title()} Classification Report:")
        print(classification_report(true_labels, predictions, 
                                  target_names=['Negative', 'Neutral', 'Positive']))

def main():
    print("🚀 Starting Text-Only Sentiment Analysis Training")
    print("=" * 60)
    
    # Configuration
    flickr_path = "data/flickr8k"
    batch_size = 16
    epochs = 5
    learning_rate = 0.001
    max_samples = 500
    
    # Check if data exists
    if not os.path.exists(flickr_path):
        print(f"❌ Flickr8k data not found at {flickr_path}")
        return
    
    # Create dataloaders
    print("📁 Loading text-only dataset...")
    train_loader, val_loader, dataset = create_text_dataloaders(
        flickr_path, batch_size=batch_size, max_samples=max_samples
    )
    
    print(f"✅ Dataset loaded successfully!")
    print(f"   - Training samples: {len(train_loader.dataset)}")
    print(f"   - Validation samples: {len(val_loader.dataset)}")
    
    # Initialize model
    print("\n🤖 Initializing text-only model...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Text-only model (not for multimodal)
    text_model = LightweightTextModel(num_classes=3, is_for_multimodal=False)
    text_model.to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in text_model.parameters())
    trainable_params = sum(p.numel() for p in text_model.parameters() if p.requires_grad)
    
    print(f"   - Total parameters: {total_params:,}")
    print(f"   - Trainable parameters: {trainable_params:,}")
    
    # Train model
    print(f"\n🎯 Training configuration:")
    print(f"   - Device: {device}")
    print(f"   - Epochs: {epochs}")
    print(f"   - Batch size: {batch_size}")
    print(f"   - Learning rate: {learning_rate}")
    
    trainer = TextOnlyTrainer(device)
    best_accuracy = trainer.train(text_model, train_loader, val_loader, epochs, learning_rate)
    
    print(f"\n🎉 Text-only training completed successfully!")
    print(f"📊 Best validation accuracy: {best_accuracy:.4f}")
    print(f"💾 Best model saved to: data/models/best_text_only_model.pth")

if __name__ == "__main__":
    main()
