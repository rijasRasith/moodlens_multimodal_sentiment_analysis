"""
Enhanced Training Script - Multimodal Sentiment Analysis
=======================================================

Author: Enhanced by AI Assistant
Description: Comprehensive training pipeline with face detection preprocessing,
two-stage training, advanced models, and detailed evaluation.

Features:
- Face detection preprocessing
- Two-stage training (text-only → multimodal)
- Enhanced models (ResNet50, Gating, Attention)
- Comprehensive evaluation
- Class balancing and augmentation
- Advanced metrics and visualization
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import os
import time
import json
import matplotlib.pyplot as plt
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Import our enhanced modules
from src.preprocessing.face_detection import FaceDetectionPreprocessor, create_filtered_dataset
from src.dataset_generators.enhanced_multimodal_dataset import create_enhanced_dataloaders
from src.models.text_model import LightweightTextModel
from src.models.enhanced_image_model import EnhancedImageModel
from src.models.enhanced_multimodal_model import (
    EnhancedMultimodalModel, TwoStageMultimodalModel, 
    create_enhanced_multimodal_models
)
from src.evaluation.comprehensive_evaluation import ComprehensiveEvaluator

class EnhancedTrainer:
    def __init__(self, config):
        """
        Initialize enhanced trainer with configuration
        
        Args:
            config: training configuration dictionary
        """
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Create output directories
        os.makedirs(config['output_dir'], exist_ok=True)
        os.makedirs(config['model_save_dir'], exist_ok=True)
        os.makedirs(config['results_dir'], exist_ok=True)
        
        # Initialize evaluator
        self.evaluator = ComprehensiveEvaluator()
        
        print(f"🚀 Enhanced Trainer initialized on {self.device}")
        print(f"📁 Output directory: {config['output_dir']}")
    
    def run_face_detection_preprocessing(self):
        """Run face detection preprocessing if needed"""
        
        print("\n" + "="*60)
        print("STEP 1: FACE DETECTION PREPROCESSING")
        print("="*60)
        
        face_results_file = os.path.join(self.config['data_path'], 'face_detection_results.json')
        
        if os.path.exists(face_results_file) and not self.config.get('force_face_detection', False):
            print("✅ Face detection results already exist. Skipping preprocessing.")
            print(f"   (Use force_face_detection=True to rerun)")
            return
        
        # Initialize face detection preprocessor
        preprocessor = FaceDetectionPreprocessor(
            device=self.device,
            confidence_threshold=self.config.get('face_confidence_threshold', 0.9)
        )
        
        # Process dataset
        stats, results = preprocessor.process_dataset(
            self.config['data_path'],
            sample_limit=self.config.get('face_detection_limit', None)
        )
        
        # Create filtered datasets
        face_df, no_face_df = create_filtered_dataset(self.config['data_path'])
        
        print(f"✅ Face detection preprocessing completed!")
        print(f"📊 Face detection rate: {stats['face_detection_rate']:.1%}")
        
        return stats
    
    def create_datasets_and_loaders(self):
        """Create enhanced datasets and data loaders"""
        
        print("\n" + "="*60)
        print("STEP 2: DATASET CREATION AND LOADING")
        print("="*60)
        
        # Create enhanced dataloaders
        train_loader, test_loader, dataset = create_enhanced_dataloaders(
            flickr_path=self.config['data_path'],
            batch_size=self.config['batch_size'],
            test_split=self.config['test_split'],
            max_samples=self.config.get('max_samples', None),
            use_face_filtering=self.config.get('use_face_filtering', True),
            balance_classes=self.config.get('balance_classes', True)
        )
        
        return train_loader, test_loader, dataset
    
    def create_models(self):
        """Create enhanced models"""
        
        print("\n" + "="*60)
        print("STEP 3: MODEL CREATION")
        print("="*60)
        
        # Create text model
        text_model = LightweightTextModel(
            num_classes=self.config['num_classes'],
            is_for_multimodal=True
        )
        
        # Create enhanced image model (ResNet50)
        image_model = EnhancedImageModel(
            num_classes=self.config['num_classes'],
            is_for_multimodal=True,
            face_aware=self.config.get('use_face_aware_image_model', True)
        )
        
        # Create enhanced multimodal models
        models = create_enhanced_multimodal_models(text_model, image_model, self.config['num_classes'])
        
        print(f"✅ Created {len(models)} model variants:")
        for name in models.keys():
            print(f"   - {name}")
        
        return models, text_model, image_model
    
    def train_text_baseline(self, train_loader, test_loader, text_model):
        """Stage 1: Train text-only baseline"""
        
        print("\n" + "="*60)
        print("STAGE 1: TEXT-ONLY BASELINE TRAINING")
        print("="*60)
        
        # Create standalone text model for baseline
        text_standalone = LightweightTextModel(
            num_classes=self.config['num_classes'],
            is_for_multimodal=False
        ).to(self.device)
        
        # Setup training
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.AdamW(
            text_standalone.parameters(),
            lr=self.config['text_lr'],
            weight_decay=self.config.get('weight_decay', 1e-4)
        )
        
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='max', patience=3, factor=0.5
        )
        
        best_f1 = 0
        train_losses = []
        train_accuracies = []
        
        print(f"🎯 Training text baseline for {self.config['text_epochs']} epochs...")
        
        for epoch in range(self.config['text_epochs']):
            # Training phase
            text_standalone.train()
            epoch_loss = 0
            correct = 0
            total = 0
            
            for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['label'].to(self.device)
                
                optimizer.zero_grad()
                outputs = text_standalone(input_ids, attention_mask)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                
                epoch_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
            
            avg_loss = epoch_loss / len(train_loader)
            accuracy = correct / total
            
            train_losses.append(avg_loss)
            train_accuracies.append(accuracy)
            
            # Validation
            val_results = self.evaluate_model(text_standalone, test_loader, "Text-Only Validation")
            val_f1 = val_results['overall_metrics']['f1_macro']
            
            scheduler.step(val_f1)
            
            print(f"Epoch {epoch+1}: Loss={avg_loss:.4f}, Acc={accuracy:.4f}, Val-F1={val_f1:.4f}")
            
            # Save best model
            if val_f1 > best_f1:
                best_f1 = val_f1
                torch.save(text_standalone.state_dict(), 
                          os.path.join(self.config['model_save_dir'], 'text_baseline_best.pth'))
        
        print(f"✅ Text baseline training completed! Best F1: {best_f1:.4f}")
        
        # Final evaluation
        text_standalone.load_state_dict(torch.load(
            os.path.join(self.config['model_save_dir'], 'text_baseline_best.pth')))
        final_results = self.evaluator.evaluate_model(
            text_standalone, test_loader, self.device, "Text-Only Baseline"
        )
        
        return text_standalone, final_results
    
    def train_multimodal_models(self, models, train_loader, test_loader):
        """Stage 2: Train multimodal models"""
        
        print("\n" + "="*60)
        print("STAGE 2: MULTIMODAL MODEL TRAINING")
        print("="*60)
        
        results = {}
        
        for model_name, model in models.items():
            print(f"\n🤖 Training {model_name}...")
            
            model = model.to(self.device)
            
            # Setup training
            if self.config.get('use_class_weights', True):
                # Use class weights for imbalanced data
                sample_weights = torch.ones(3)  # Will be updated with actual weights
                criterion = nn.CrossEntropyLoss(weight=sample_weights.to(self.device))
            else:
                criterion = nn.CrossEntropyLoss()
            
            optimizer = optim.AdamW(
                model.parameters(),
                lr=self.config['multimodal_lr'],
                weight_decay=self.config.get('weight_decay', 1e-4)
            )
            
            scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
                optimizer, T_0=10, T_mult=2, eta_min=1e-6
            )
            
            # Training loop
            best_f1 = 0
            train_history = {'losses': [], 'accuracies': []}
            
            for epoch in range(self.config['multimodal_epochs']):
                # Training phase
                model.train()
                epoch_loss = 0
                correct = 0
                total = 0
                
                for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
                    input_ids = batch['input_ids'].to(self.device)
                    attention_mask = batch['attention_mask'].to(self.device)
                    images = batch['image'].to(self.device)
                    labels = batch['label'].to(self.device)
                    has_face = batch.get('has_face', None)
                    
                    optimizer.zero_grad()
                    
                    # Handle different model types
                    if isinstance(model, TwoStageMultimodalModel):
                        if model.stage == 'text_only':
                            model.switch_to_multimodal()
                        outputs = model(input_ids, attention_mask, images, has_face)
                    else:
                        outputs = model(input_ids, attention_mask, images, has_face)
                    
                    # Extract logits
                    if isinstance(outputs, dict):
                        logits = outputs['logits']
                    else:
                        logits = outputs
                    
                    loss = criterion(logits, labels)
                    loss.backward()
                    
                    # Gradient clipping
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    
                    optimizer.step()
                    scheduler.step()
                    
                    epoch_loss += loss.item()
                    _, predicted = torch.max(logits.data, 1)
                    total += labels.size(0)
                    correct += (predicted == labels).sum().item()
                
                avg_loss = epoch_loss / len(train_loader)
                accuracy = correct / total
                
                train_history['losses'].append(avg_loss)
                train_history['accuracies'].append(accuracy)
                
                # Validation
                val_results = self.evaluate_model(model, test_loader, f"{model_name} Validation")
                val_f1 = val_results['overall_metrics']['f1_macro']
                
                print(f"Epoch {epoch+1}: Loss={avg_loss:.4f}, Acc={accuracy:.4f}, Val-F1={val_f1:.4f}")
                
                # Save best model
                if val_f1 > best_f1:
                    best_f1 = val_f1
                    torch.save(model.state_dict(), 
                              os.path.join(self.config['model_save_dir'], f'{model_name}_best.pth'))
            
            print(f"✅ {model_name} training completed! Best F1: {best_f1:.4f}")
            
            # Final evaluation
            model.load_state_dict(torch.load(
                os.path.join(self.config['model_save_dir'], f'{model_name}_best.pth')))
            final_results = self.evaluator.evaluate_model(
                model, test_loader, self.device, model_name
            )
            
            results[model_name] = {
                'model': model,
                'results': final_results,
                'train_history': train_history,
                'best_f1': best_f1
            }
        
        return results
    
    def evaluate_model(self, model, dataloader, model_name):
        """Evaluate a single model"""
        return self.evaluator.evaluate_model(model, dataloader, self.device, model_name)
    
    def generate_comprehensive_report(self, text_results, multimodal_results):
        """Generate comprehensive training report"""
        
        print("\n" + "="*80)
        print("COMPREHENSIVE TRAINING REPORT")
        print("="*80)
        
        # Individual model reports
        print("\n📊 TEXT-ONLY BASELINE:")
        self.evaluator.generate_report("Text-Only Baseline")
        
        for model_name in multimodal_results.keys():
            print(f"\n📊 {model_name.upper()}:")
            self.evaluator.generate_report(model_name)
        
        # Model comparison
        print("\n📈 MODEL COMPARISON:")
        comparison_df = self.evaluator.compare_models()
        
        # Save results
        results_summary = {
            'text_baseline': text_results,
            'multimodal_models': {name: info['results'] for name, info in multimodal_results.items()},
            'best_model': None,
            'training_config': self.config
        }
        
        # Find best model
        best_f1 = 0
        best_model_name = None
        for name, info in multimodal_results.items():
            f1 = info['results']['overall_metrics']['f1_macro']
            if f1 > best_f1:
                best_f1 = f1
                best_model_name = name
        
        results_summary['best_model'] = {
            'name': best_model_name,
            'f1_score': best_f1
        }
        
        # Save to JSON
        with open(os.path.join(self.config['results_dir'], 'training_results.json'), 'w') as f:
            json.dump(results_summary, f, indent=2, default=str)
        
        print(f"\n🏆 BEST MODEL: {best_model_name} (F1: {best_f1:.4f})")
        print(f"📁 Results saved to: {self.config['results_dir']}")
        
        return results_summary
    
    def create_visualizations(self, multimodal_results):
        """Create comprehensive visualizations"""
        
        print("\n" + "="*60)
        print("CREATING VISUALIZATIONS")
        print("="*60)
        
        # Generate visualizations for each model
        for model_name in multimodal_results.keys():
            print(f"📊 Creating visualizations for {model_name}...")
            self.evaluator.visualize_results(
                model_name, 
                save_path=os.path.join(self.config['results_dir'], 'evaluation')
            )
        
        # Create training history plots
        self._plot_training_histories(multimodal_results)
        
        print("✅ All visualizations created!")
    
    def _plot_training_histories(self, multimodal_results):
        """Plot training histories for all models"""
        
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        fig.suptitle('Training Histories Comparison', fontsize=16, fontweight='bold')
        
        for model_name, info in multimodal_results.items():
            history = info['train_history']
            epochs = range(1, len(history['losses']) + 1)
            
            axes[0].plot(epochs, history['losses'], label=model_name, marker='o', markersize=3)
            axes[1].plot(epochs, history['accuracies'], label=model_name, marker='o', markersize=3)
        
        axes[0].set_title('Training Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        axes[1].set_title('Training Accuracy')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Accuracy')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.config['results_dir'], 'training_histories.png'), 
                   dpi=300, bbox_inches='tight')
        plt.show()
    
    def run_complete_training(self):
        """Run the complete enhanced training pipeline"""
        
        print("🚀 Starting Enhanced Multimodal Sentiment Analysis Training")
        print("="*80)
        
        start_time = time.time()
        
        # Step 1: Face detection preprocessing
        if self.config.get('run_face_detection', True):
            self.run_face_detection_preprocessing()
        
        # Step 2: Create datasets
        train_loader, test_loader, dataset = self.create_datasets_and_loaders()
        
        # Step 3: Create models
        models, text_model, image_model = self.create_models()
        
        # Step 4: Train text baseline
        text_baseline, text_results = self.train_text_baseline(
            train_loader, test_loader, text_model
        )
        
        # Step 5: Train multimodal models
        multimodal_results = self.train_multimodal_models(
            models, train_loader, test_loader
        )
        
        # Step 6: Generate comprehensive report
        results_summary = self.generate_comprehensive_report(
            text_results, multimodal_results
        )
        
        # Step 7: Create visualizations
        self.create_visualizations(multimodal_results)
        
        total_time = time.time() - start_time
        
        print(f"\n🎉 TRAINING COMPLETED!")
        print(f"⏱️ Total training time: {total_time/3600:.2f} hours")
        print(f"🏆 Best model: {results_summary['best_model']['name']}")
        print(f"📊 Best F1-score: {results_summary['best_model']['f1_score']:.4f}")
        
        return results_summary

def create_default_config():
    """Create default training configuration"""
    return {
        # Data settings
        'data_path': 'data/flickr8k',
        'max_samples': 1000,  # Set to None for full dataset
        'batch_size': 16,
        'test_split': 0.2,
        'num_classes': 3,
        
        # Face detection settings
        'run_face_detection': True,
        'force_face_detection': False,
        'face_confidence_threshold': 0.9,
        'face_detection_limit': None,  # Limit for testing
        'use_face_filtering': True,
        'use_face_aware_image_model': True,
        
        # Training settings
        'text_epochs': 10,
        'multimodal_epochs': 15,
        'text_lr': 2e-5,
        'multimodal_lr': 1e-4,
        'weight_decay': 1e-4,
        'use_class_weights': True,
        'balance_classes': True,
        
        # Output settings
        'output_dir': 'enhanced_training_output',
        'model_save_dir': 'enhanced_training_output/models',
        'results_dir': 'enhanced_training_output/results'
    }

def main():
    """Main training function"""
    
    # Create configuration
    config = create_default_config()
    
    # Initialize trainer
    trainer = EnhancedTrainer(config)
    
    # Run complete training pipeline
    results = trainer.run_complete_training()
    
    return results

if __name__ == "__main__":
    results = main()
