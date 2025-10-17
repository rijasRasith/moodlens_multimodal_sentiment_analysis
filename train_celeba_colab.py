"""
CelebA Training Script for Google Colab
=======================================

Author: Enhanced for CelebA dataset
Description: Training script optimized for CelebA dataset in Google Colab environment.
This script assumes:
- CelebA images are uploaded to /content/img_align_celeba/
- Caption file is in the project data/celeba/ folder
- All 202,599 images contain faces (no face detection needed)

Usage in Colab:
    python train_celeba_colab.py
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
from src.dataset_generators.enhanced_multimodal_dataset import create_enhanced_dataloaders
from src.models.text_model import LightweightTextModel
from src.models.enhanced_image_model import EnhancedImageModel
from src.utils.device_utils import DeviceManager, mark_step_if_tpu
from src.utils.logging_utils import MultimodalLogger, create_logger, setup_reproducibility
from src.models.enhanced_multimodal_model import (
    EnhancedMultimodalModel, TwoStageMultimodalModel, 
    create_enhanced_multimodal_models
)
from src.evaluation.comprehensive_evaluation import ComprehensiveEvaluator

class CelebATrainer:
    def __init__(self, config):
        """
        Initialize CelebA trainer for Colab environment
        
        Args:
            config: training configuration dictionary
        """
        self.config = config
        
        # Initialize comprehensive logging system for Colab
        log_dir = os.path.join(config['output_dir'], 'logs')
        self.logger = create_logger(
            experiment_name=config.get('experiment_name', 'celeba_colab_training'),
            log_dir=log_dir,
            log_level=config.get('log_level', 'INFO')
        )
        
        # Setup reproducibility
        seed = config.get('random_seed', 42)
        setup_reproducibility(seed, self.logger)
        
        # Log experiment configuration
        self.logger.log_config(config)
        
        # Advanced TPU/GPU detection optimized for Colab
        self.device_manager = DeviceManager(
            prefer_tpu=True,  # Always prefer TPU in Colab
            verbose=False  # Use logger instead
        )
        self.device = self.device_manager.device
        
        # Log device information
        self.logger.log_device_info(self.device_manager)
        
        # Create output directories
        os.makedirs(config['output_dir'], exist_ok=True)
        os.makedirs(config['model_save_dir'], exist_ok=True)
        os.makedirs(config['results_dir'], exist_ok=True)
        
        # Initialize evaluator
        self.evaluator = ComprehensiveEvaluator()
        
        # Update config with device-optimized settings
        self._update_config_for_device()
        
        self.logger.info("🚀 CelebA Trainer initialized for Google Colab")
        self.logger.info(f"📁 Output directory: {config['output_dir']}")
        self.logger.info(f"🎯 Dataset: CelebA (202,599 face images)")
        
        # Check if CelebA images are available in Colab
        self._check_colab_setup()
    
    def _update_config_for_device(self):
        """Update configuration for TPU/GPU optimization in Colab"""
        
        # Optimize batch size for device
        original_batch_size = self.config.get('batch_size', 32)
        optimal_batch_size = self.device_manager.get_optimal_batch_size(original_batch_size)
        
        if optimal_batch_size != original_batch_size:
            self.logger.info(f"📈 Colab batch size optimization: {original_batch_size} → {optimal_batch_size}")
            self.config['batch_size'] = optimal_batch_size
        
        # TPU-specific optimizations
        if self.device_manager.device_type == 'tpu':
            self.logger.info("🚀 TPU detected! Applying Colab TPU optimizations:")
            self.logger.info("   - Scaling learning rate for TPU efficiency")
            self.logger.info("   - Enabling larger batch processing")
            self.logger.info("   - Optimizing for XLA compilation")
            
            # TPU optimizations
            original_lr = self.config.get('multimodal_lr', 1e-4)
            self.config['multimodal_lr'] = original_lr * 1.5  # Scale learning rate for TPU
            self.config['epochs'] = min(15, self.config.get('epochs', 20))  # TPU trains faster
            
            self.logger.info(f"   - Learning rate: {original_lr} → {self.config['multimodal_lr']}")
            self.logger.info(f"   - Epochs optimized: {self.config['epochs']}")
            
        elif self.device_manager.device_type == 'cuda':
            self.logger.info("🚀 GPU detected! Applying Colab GPU optimizations:")
            self.logger.info("   - Enabling mixed precision training")
            self.logger.info("   - Optimizing CUDA operations")
            
            self.config['use_mixed_precision'] = True
    
    def _check_colab_setup(self):
        """Check if CelebA dataset is properly set up in Colab"""
        
        print("\n" + "="*60)
        
        # Check if we're in Colab environment
        try:
            import google.colab
            self.logger.info("✅ Running in Google Colab environment")
        except ImportError:
            self.logger.warning("Not running in Google Colab environment - make sure colab_mode=False in config")
        
        # Check CelebA images path
        celeba_path = '/content/img_align_celeba'
        if os.path.exists(celeba_path):
            image_count = len([f for f in os.listdir(celeba_path) if f.endswith('.jpg')])
            self.logger.info(f"✅ CelebA images found: {image_count} images in {celeba_path}")
        else:
            self.logger.warning(f"❌ CelebA images not found at {celeba_path}")
            self.logger.info("   Please upload CelebA images to /content/img_align_celeba/")
        
        # Check captions file
        captions_path = os.path.join(self.config['data_path'], 'celeba_captions.txt')
        if os.path.exists(captions_path):
            self.logger.info(f"✅ CelebA captions found: {captions_path}")
        else:
            self.logger.warning(f"❌ CelebA captions not found: {captions_path}")
    
    def create_datasets_and_loaders(self):
        """Create CelebA datasets and data loaders with logging"""
        
        self.logger.info("\n" + "="*60)
        self.logger.info("STEP 1: CELEBA DATASET LOADING FOR COLAB")
        self.logger.info("="*60)
        
        try:
            self.logger.info("📂 Loading CelebA dataset in Colab environment...")
            
            # Create enhanced dataloaders for CelebA
            train_loader, test_loader, dataset = create_enhanced_dataloaders(
                dataset_path=self.config['data_path'],
                batch_size=self.config['batch_size'],
                test_split=self.config['test_split'],
                max_samples=self.config.get('max_samples', None),
                use_face_filtering=False,  # Disabled for CelebA
                balance_classes=self.config.get('balance_classes', True),
                colab_mode=True  # Always True for this script
            )
            
            # Log dataset information
            self.logger.log_dataset_info(dataset, train_loader, test_loader)
            
            self.logger.info(f"📊 Training samples: {len(train_loader.dataset)}")
            self.logger.info(f"📊 Test samples: {len(test_loader.dataset)}")
            self.logger.info("👤 All samples contain faces (CelebA advantage)")
            self.logger.info("✅ Dataset loading completed successfully")
        
        except Exception as e:
            self.logger.error("Dataset loading failed in Colab", error=e)
            raise
        
        return train_loader, test_loader, dataset
    
    def create_models(self):
        """Create enhanced models optimized for face-centric data with logging"""
        
        self.logger.info("\n" + "="*60)
        self.logger.info("STEP 2: FACE-OPTIMIZED MODEL CREATION")
        self.logger.info("="*60)
        
        try:
            self.logger.info("🤖 Creating face-aware model components...")
            
            # Create text model
            text_model = LightweightTextModel(
                num_classes=self.config['num_classes'],
                is_for_multimodal=True
            )
            
            # Create enhanced image model with face-aware processing
            image_model = EnhancedImageModel(
                num_classes=self.config['num_classes'],
                is_for_multimodal=True,
                face_aware=True  # Enabled since all CelebA images have faces
            )
        
            # Create enhanced multimodal models
            models = create_enhanced_multimodal_models(text_model, image_model, self.config['num_classes'])
            
            # Log model information
            self.logger.log_model_info(models)
            
            self.logger.info(f"✅ Created {len(models)} model variants:")
            for name in models.keys():
                self.logger.info(f"   - {name}")
            self.logger.info("🎭 All models optimized for face-centric sentiment analysis")
            
        except Exception as e:
            self.logger.error("Model creation failed", error=e)
            raise
        
        return models, text_model, image_model
    
    def train_multimodal_models(self, models, train_loader, test_loader):
        """Train multimodal models on CelebA dataset"""
        
        self.logger.info("\n" + "="*60)
        self.logger.info("STEP 3: CELEBA MULTIMODAL TRAINING")
        self.logger.info("="*60)
        
        results = {}
        
        for model_name, model in models.items():
            self.logger.info(f"\n🎭 Training {model_name} on CelebA dataset...")
            
            try:
                # Apply device-specific optimizations
                model = self.device_manager.optimize_model_for_device(model)
                
                # Log training start
                optimizer_info = {
                    'learning_rate': self.config['multimodal_lr'],
                    'weight_decay': self.config.get('weight_decay', 1e-4),
                    'optimizer_type': 'AdamW',
                    'scheduler_type': 'CosineAnnealingWarmRestarts',
                    'epochs': self.config['epochs']
                }
                
                self.logger.log_training_start(model_name, optimizer_info)
                
                # Setup training with class balancing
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
                
                for epoch in range(self.config['epochs']):
                    # Training phase
                    model.train()
                    epoch_loss = 0
                    correct = 0
                    total = 0
                    
                    progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{self.config['epochs']}")
                
                    batch_count = len(train_loader)
                    for batch_idx, batch in enumerate(progress_bar):
                        input_ids = batch['input_ids'].to(self.device)
                        attention_mask = batch['attention_mask'].to(self.device)
                        images = batch['image'].to(self.device)
                        labels = batch['label'].to(self.device)
                        has_face = batch['has_face']  # All True for CelebA
                        
                        optimizer.zero_grad()
                        
                        # Forward pass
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
                        
                        # TPU step marking for proper synchronization
                        mark_step_if_tpu(self.device_manager)
                        
                        # Log batch metrics periodically
                        _, predicted = torch.max(logits.data, 1)
                        if batch_idx % 50 == 0:
                            batch_accuracy = (predicted == labels).float().mean().item()
                            self.logger.log_batch_metrics(
                                batch_idx, batch_count, loss.item(),
                                accuracy=batch_accuracy,
                                learning_rate=optimizer.param_groups[0]['lr']
                            )
                        
                        epoch_loss += loss.item()
                        total += labels.size(0)
                        correct += (predicted == labels).sum().item()
                        
                        # Update progress bar
                        progress_bar.set_postfix({
                            'Loss': f'{loss.item():.4f}',
                            'Acc': f'{100.*correct/total:.2f}%'
                        })
                    
                    avg_loss = epoch_loss / len(train_loader)
                    accuracy = correct / total
                    
                    train_history['losses'].append(avg_loss)
                    train_history['accuracies'].append(accuracy)
                    
                    # Validation
                    val_results = self.evaluate_model(model, test_loader, f"{model_name} Validation")
                    val_f1 = val_results['overall_metrics']['f1_macro']
                    
                    # Log epoch completion
                    current_lr = optimizer.param_groups[0]['lr']
                    self.logger.log_epoch_end(
                        epoch, avg_loss, accuracy,
                        val_results['overall_metrics']['accuracy'], val_f1,
                        learning_rate=current_lr
                    )
                    
                    self.logger.info(f"Epoch {epoch+1}: Loss={avg_loss:.4f}, Acc={accuracy:.4f}, Val-F1={val_f1:.4f}")
                    
                    # Save best model
                    if val_f1 > best_f1:
                        best_f1 = val_f1
                        model_path = os.path.join(self.config['model_save_dir'], f'{model_name}_best.pth')
                        try:
                            torch.save(model.state_dict(), model_path)
                            self.logger.info(f"💾 Saved best model for {model_name} (F1: {val_f1:.4f}) to {model_path}")
                        except Exception as save_error:
                            self.logger.error(f"Failed to save model {model_name}: {save_error}")
                
                self.logger.info(f"✅ {model_name} training completed! Best F1: {best_f1:.4f}")
                
                # Final evaluation with logging
                self.logger.info(f"📈 Performing final evaluation for {model_name}...")
                
                # Check if best model file exists before loading
                model_path = os.path.join(self.config['model_save_dir'], f'{model_name}_best.pth')
                if os.path.exists(model_path):
                    self.logger.info(f"📂 Loading best model from {model_path}")
                    model.load_state_dict(torch.load(model_path, map_location=self.device))
                else:
                    self.logger.warning(f"⚠️ Best model file not found at {model_path}. Using current model state for evaluation.")
                    self.logger.info(f"📁 Available files in {self.config['model_save_dir']}: {os.listdir(self.config['model_save_dir']) if os.path.exists(self.config['model_save_dir']) else 'Directory not found'}")
                
                final_results = self.evaluator.evaluate_model(
                    model, test_loader, self.device, model_name
                )
                
                # Log evaluation results
                self.logger.log_evaluation_results(model_name, final_results)
                
                # Save evaluation results to files
                try:
                    saved_paths = self.evaluator.save_results(
                        model_name, 
                        self.config['results_dir'], 
                        save_visualizations=True
                    )
                    self.logger.info(f"📁 Results saved for {model_name}: {saved_paths}")
                except Exception as save_error:
                    self.logger.error(f"Failed to save results for {model_name}: {save_error}")
                
            except Exception as e:
                self.logger.error(f"Training failed for model {model_name}", error=e)
                print(f"🚨 DETAILED ERROR for {model_name}:")
                print(f"Error type: {type(e).__name__}")
                print(f"Error message: {str(e)}")
                import traceback
                print("Full traceback:")
                traceback.print_exc()
                print("-" * 50)
                continue
            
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
    
    def run_training(self):
        """Run the complete CelebA training pipeline"""
        
        self.logger.info("🎭 Starting CelebA Multimodal Sentiment Analysis Training")
        self.logger.info("="*80)
        
        start_time = time.time()
        
        # Step 1: Create datasets
        train_loader, test_loader, dataset = self.create_datasets_and_loaders()
        
        # Step 2: Create models
        models, text_model, image_model = self.create_models()
        
        # Step 3: Train multimodal models
        results = self.train_multimodal_models(models, train_loader, test_loader)
        
        # Step 4: Generate results summary
        best_f1 = 0
        best_model_name = None
        for name, info in results.items():
            f1 = info['results']['overall_metrics']['f1_macro']
            if f1 > best_f1:
                best_f1 = f1
                best_model_name = name
        
        total_time = time.time() - start_time
        
        # Log training completion
        self.logger.log_training_complete(best_model_name, best_f1, total_time)
        
        # Save comprehensive results summary for all models
        try:
            self.logger.info("📊 Saving comprehensive results summary...")
            summary_paths = self.evaluator.save_all_results(
                self.config['results_dir'], 
                save_visualizations=True
            )
            self.logger.info(f"📁 All results saved to: {self.config['results_dir']}")
            
            # Create final summary report
            summary_file = os.path.join(self.config['results_dir'], 'training_summary.json')
            training_summary = {
                'experiment_info': {
                    'best_model': best_model_name,
                    'best_f1_score': best_f1,
                    'total_training_time_hours': total_time / 3600,
                    'total_models_trained': len(results),
                    'models_evaluated': list(results.keys())
                },
                'model_results': {name: info['results'] for name, info in results.items()},
                'training_config': self.config,
                'saved_files': summary_paths
            }
            
            with open(summary_file, 'w') as f:
                import json
                json.dump(training_summary, f, indent=2, default=str)
            
            self.logger.info(f"📄 Training summary saved: {summary_file}")
            
        except Exception as save_error:
            self.logger.error(f"Failed to save comprehensive results summary: {save_error}")
        
        self.logger.info(f"\n🎉 CELEBA COLAB TRAINING COMPLETED!")
        self.logger.info(f"⏱️ Total training time: {total_time/3600:.2f} hours")
        self.logger.info(f"🏆 Best model: {best_model_name}")
        self.logger.info(f"📄 Best F1-score: {best_f1:.4f}")
        self.logger.info("👤 Face-aware processing: 100% utilized (all CelebA images have faces)")
        self.logger.info(f"📂 Results directory: {self.config['results_dir']}")
        
        return results

def create_celeba_config():
    """Create CelebA-optimized training configuration for Colab with logging"""
    
    # Detect if running in Google Colab and set appropriate output paths
    try:
        import google.colab
        # Running in Colab - use Google Drive for persistent storage
        base_output_dir = '/content/drive/MyDrive/celeba_training_output'
        print("🔗 Google Colab detected - saving results to Google Drive")
        print(f"📁 Output directory: {base_output_dir}")
    except ImportError:
        # Not in Colab - use local directory
        base_output_dir = 'celeba_training_output'
        print("💻 Local environment detected - saving results locally")
    
    return {
        # Experiment settings
        'experiment_name': 'celeba_colab_training',
        'random_seed': 42,
        'log_level': 'INFO',
        
        # Data settings
        'data_path': 'data/celeba',
        'max_samples': 15000,  # Increased for TPU efficiency
        'batch_size': 64,  # Large batch size for TPU/GPU
        'test_split': 0.2,
        'num_classes': 3,
        'colab_mode': True,
        
        # Training settings
        'epochs': 20,  # Combined epochs (no separate text/multimodal phases)
        'multimodal_lr': 1e-4,
        'weight_decay': 1e-4,
        'use_class_weights': True,
        'balance_classes': True,
        
        # Output settings - automatically uses Google Drive in Colab
        'output_dir': base_output_dir,
        'model_save_dir': f'{base_output_dir}/models',
        'results_dir': f'{base_output_dir}/results'
    }

def main():
    """Main CelebA training function for Colab"""
    
    print("🎭 CelebA Multimodal Sentiment Analysis")
    print("🚀 Optimized for Google Colab with 100% face coverage")
    print("="*60)
    
    # Create configuration
    config = create_celeba_config()
    
    # Initialize trainer
    trainer = CelebATrainer(config)
    
    # Run training pipeline
    results = trainer.run_training()
    
    return results

if __name__ == "__main__":
    results = main()
