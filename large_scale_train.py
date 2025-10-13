"""
Large-Scale Training Script for TPU/GPU Optimization
==================================================

Optimized training pipeline for CelebA, FaceForensics, and combined datasets
with TPU v5e-1 and T4 GPU support.

Features:
- TPU/GPU optimized training loops
- Mixed precision training
- Gradient accumulation and checkpointing
- Advanced optimization strategies
- Distributed training support
- Memory-efficient data loading
- Comprehensive monitoring and logging
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast
import numpy as np
import os
import time
import json
import logging
from typing import Dict, List, Optional, Tuple
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# TPU imports
try:
    import torch_xla
    import torch_xla.core.xla_model as xm
    import torch_xla.distributed.parallel_loader as pl
    import torch_xla.utils.utils as xu
    TPU_AVAILABLE = True
except ImportError:
    TPU_AVAILABLE = False

# Distributed training imports
try:
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    DISTRIBUTED_AVAILABLE = True
except ImportError:
    DISTRIBUTED_AVAILABLE = False

# Monitoring imports
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

# Our modules
from src.config.large_scale_config import LargeScaleConfig
from src.dataset_generators.large_scale_dataset import create_large_scale_dataloaders
from src.models.enhanced_multimodal_model import create_enhanced_multimodal_models
from src.models.text_model import LightweightTextModel
from src.models.enhanced_image_model import EnhancedImageModel
from src.evaluation.comprehensive_evaluation import ComprehensiveEvaluator

class LargeScaleTrainer:
    """
    Large-scale trainer with TPU/GPU optimization
    """
    
    def __init__(self, config: LargeScaleConfig):
        """
        Initialize large-scale trainer
        
        Args:
            config: Large-scale configuration object
        """
        self.config = config.get_config()
        self.accelerator_type = config.accelerator_type
        
        # Setup device and distributed training
        self._setup_device_and_distributed()
        
        # Setup directories
        self._setup_directories()
        
        # Setup logging
        self._setup_logging()
        
        # Initialize components
        self.scaler = None
        if self.config['performance']['mixed_precision'] and self.device.type == 'cuda':
            self.scaler = GradScaler()
        
        self.evaluator = ComprehensiveEvaluator()
        
        print(f"🚀 Large-scale trainer initialized on {self.device}")
        print(f"📊 Accelerator: {self.accelerator_type}")
        if TPU_AVAILABLE and self.accelerator_type == 'tpu':
            print(f"🔧 TPU cores: {xm.xrt_world_size()}")
    
    def _setup_device_and_distributed(self):
        """Setup device and distributed training"""
        
        if self.accelerator_type == 'tpu' and TPU_AVAILABLE:
            self.device = xm.xla_device()
            self.world_size = xm.xrt_world_size()
            self.rank = xm.get_ordinal()
            self.is_master = self.rank == 0
            print(f"🔧 TPU setup - Rank: {self.rank}, World size: {self.world_size}")
        
        elif self.accelerator_type == 'gpu':
            if torch.cuda.is_available():
                if DISTRIBUTED_AVAILABLE and 'WORLD_SIZE' in os.environ:
                    # Distributed GPU training
                    self.rank = int(os.environ['RANK'])
                    self.world_size = int(os.environ['WORLD_SIZE'])
                    local_rank = int(os.environ['LOCAL_RANK'])
                    
                    torch.cuda.set_device(local_rank)
                    self.device = torch.device(f'cuda:{local_rank}')
                    
                    dist.init_process_group(backend='nccl')
                    self.is_master = self.rank == 0
                    
                    print(f"🔧 Distributed GPU setup - Rank: {self.rank}/{self.world_size}")
                else:
                    # Single GPU training
                    self.device = torch.device('cuda:0')
                    self.world_size = 1
                    self.rank = 0
                    self.is_master = True
                    print("🔧 Single GPU setup")
            else:
                self.device = torch.device('cpu')
                self.world_size = 1
                self.rank = 0
                self.is_master = True
                print("⚠️ No GPU available, using CPU")
        
        else:
            raise ValueError(f"Unsupported accelerator type: {self.accelerator_type}")
    
    def _setup_directories(self):
        """Setup output directories"""
        self.output_dir = f"large_scale_output_{self.accelerator_type}"
        self.model_dir = os.path.join(self.output_dir, "models")
        self.results_dir = os.path.join(self.output_dir, "results")
        self.logs_dir = os.path.join(self.output_dir, "logs")
        
        if self.is_master:
            os.makedirs(self.output_dir, exist_ok=True)
            os.makedirs(self.model_dir, exist_ok=True)
            os.makedirs(self.results_dir, exist_ok=True)
            os.makedirs(self.logs_dir, exist_ok=True)
    
    def _setup_logging(self):
        """Setup logging and monitoring"""
        
        if self.is_master:
            # Setup file logging
            logging.basicConfig(
                level=logging.INFO,
                format='%(asctime)s - %(levelname)s - %(message)s',
                handlers=[
                    logging.FileHandler(os.path.join(self.logs_dir, 'training.log')),
                    logging.StreamHandler()
                ]
            )
            self.logger = logging.getLogger(__name__)
            
            # Setup Weights & Biases
            if WANDB_AVAILABLE and self.config['logging']['use_wandb']:
                wandb.init(
                    project=f"multimodal-sentiment-{self.accelerator_type}",
                    name=f"large-scale-{self.accelerator_type}-{int(time.time())}",
                    config=self.config
                )
                self.use_wandb = True
            else:
                self.use_wandb = False
        else:
            self.logger = None
            self.use_wandb = False
    
    def _log(self, message: str, level: str = 'info'):
        """Log message if master process"""
        if self.is_master and self.logger:
            getattr(self.logger, level)(message)
    
    def create_dataloaders(self) -> Tuple[DataLoader, DataLoader, DataLoader]:
        """Create optimized dataloaders"""
        
        self._log("📊 Creating large-scale dataloaders...")
        
        # Create dataloaders
        train_loader, val_loader, test_loader = create_large_scale_dataloaders(self.config)
        
        # TPU optimization
        if self.accelerator_type == 'tpu' and TPU_AVAILABLE:
            train_loader = pl.MpDeviceLoader(train_loader, self.device)
            if val_loader:
                val_loader = pl.MpDeviceLoader(val_loader, self.device)
            if test_loader:
                test_loader = pl.MpDeviceLoader(test_loader, self.device)
        
        return train_loader, val_loader, test_loader
    
    def create_models(self) -> Dict[str, nn.Module]:
        """Create and setup models"""
        
        self._log("🤖 Creating enhanced models...")
        
        # Create base models
        text_model = LightweightTextModel(
            num_classes=self.config['model']['num_classes'],
            is_for_multimodal=True
        )
        
        image_model = EnhancedImageModel(
            num_classes=self.config['model']['num_classes'],
            is_for_multimodal=True,
            face_aware=True,
            dropout_rate=self.config['model']['dropout_rate']
        )
        
        # Create multimodal models
        models = create_enhanced_multimodal_models(
            text_model, image_model, 
            self.config['model']['num_classes']
        )
        
        # Setup for distributed training
        optimized_models = {}
        for name, model in models.items():
            model = model.to(self.device)
            
            # Model compilation (PyTorch 2.0+)
            if self.config['performance']['compile_model'] and hasattr(torch, 'compile'):
                model = torch.compile(model)
            
            # Distributed wrapping
            if self.accelerator_type == 'gpu' and self.world_size > 1:
                model = DDP(model, device_ids=[self.device.index], output_device=self.device.index)
            
            optimized_models[name] = model
        
        self._log(f"✅ Created {len(optimized_models)} model variants")
        
        return optimized_models
    
    def create_optimizer(self, model: nn.Module) -> Tuple[optim.Optimizer, optim.lr_scheduler._LRScheduler]:
        """Create optimizer and scheduler"""
        
        # Separate parameter groups for different components
        param_groups = []
        
        # Text model parameters (lower learning rate)
        text_params = []
        image_params = []
        fusion_params = []
        
        for name, param in model.named_parameters():
            if 'text_model' in name:
                text_params.append(param)
            elif 'image_model' in name:
                image_params.append(param)
            else:
                fusion_params.append(param)
        
        optimizer_config = self.config['learning_rate']
        
        if text_params:
            param_groups.append({'params': text_params, 'lr': optimizer_config['text_lr']})
        if image_params:
            param_groups.append({'params': image_params, 'lr': optimizer_config['image_lr']})
        if fusion_params:
            param_groups.append({'params': fusion_params, 'lr': optimizer_config['multimodal_lr']})
        
        # Create optimizer
        optimizer = optim.AdamW(
            param_groups,
            weight_decay=self.config.get('weight_decay', 1e-4),
            eps=1e-8
        )
        
        # Create scheduler
        if optimizer_config['lr_scheduler'] == 'cosine_with_restarts':
            scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
                optimizer, 
                T_0=self.config['epochs'] // 4,
                T_mult=2,
                eta_min=1e-6
            )
        elif optimizer_config['lr_scheduler'] == 'linear_warmup':
            def lr_lambda(step):
                if step < optimizer_config['warmup_steps']:
                    return step / optimizer_config['warmup_steps']
                return 1.0
            scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        else:
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
        
        return optimizer, scheduler
    
    def train_epoch(self, model: nn.Module, dataloader: DataLoader, 
                   optimizer: optim.Optimizer, criterion: nn.Module, 
                   epoch: int) -> Dict[str, float]:
        """Train single epoch"""
        
        model.train()
        total_loss = 0.0
        correct_predictions = 0
        total_samples = 0
        
        # Progress bar
        if self.is_master:
            pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}")
        else:
            pbar = dataloader
        
        for batch_idx, batch in enumerate(pbar):
            # Move batch to device
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            images = batch['image'].to(self.device)
            labels = batch['label'].to(self.device)
            has_face = batch.get('has_face', torch.ones_like(labels, dtype=torch.bool)).to(self.device)
            
            # Forward pass with mixed precision
            if self.scaler:
                with autocast():
                    outputs = model(input_ids, attention_mask, images, has_face)
                    logits = outputs['logits'] if isinstance(outputs, dict) else outputs
                    loss = criterion(logits, labels)
                    
                    # Scale loss for gradient accumulation
                    loss = loss / self.config['gradient_accumulation_steps']
            else:
                outputs = model(input_ids, attention_mask, images, has_face)
                logits = outputs['logits'] if isinstance(outputs, dict) else outputs
                loss = criterion(logits, labels)
                loss = loss / self.config['gradient_accumulation_steps']
            
            # Backward pass
            if self.scaler:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()
            
            # Update weights
            if (batch_idx + 1) % self.config['gradient_accumulation_steps'] == 0:
                if self.scaler:
                    self.scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    self.scaler.step(optimizer)
                    self.scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
                
                optimizer.zero_grad()
                
                # TPU step
                if self.accelerator_type == 'tpu':
                    xm.mark_step()
            
            # Statistics
            total_loss += loss.item() * self.config['gradient_accumulation_steps']
            _, predicted = torch.max(logits, 1)
            correct_predictions += (predicted == labels).sum().item()
            total_samples += labels.size(0)
            
            # Update progress bar
            if self.is_master:
                pbar.set_postfix({
                    'loss': f"{total_loss/(batch_idx+1):.4f}",
                    'acc': f"{correct_predictions/total_samples:.4f}"
                })
            
            # Logging
            if self.is_master and batch_idx % self.config['logging']['log_interval'] == 0:
                if self.use_wandb:
                    wandb.log({
                        'train/batch_loss': loss.item(),
                        'train/batch_accuracy': (predicted == labels).float().mean().item(),
                        'epoch': epoch,
                        'step': epoch * len(dataloader) + batch_idx
                    })
        
        # Calculate epoch metrics
        avg_loss = total_loss / len(dataloader)
        accuracy = correct_predictions / total_samples
        
        return {
            'loss': avg_loss,
            'accuracy': accuracy
        }
    
    def validate(self, model: nn.Module, dataloader: DataLoader, criterion: nn.Module) -> Dict[str, float]:
        """Validation loop"""
        
        model.eval()
        total_loss = 0.0
        correct_predictions = 0
        total_samples = 0
        
        with torch.no_grad():
            for batch in dataloader:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                images = batch['image'].to(self.device)
                labels = batch['label'].to(self.device)
                has_face = batch.get('has_face', torch.ones_like(labels, dtype=torch.bool)).to(self.device)
                
                outputs = model(input_ids, attention_mask, images, has_face)
                logits = outputs['logits'] if isinstance(outputs, dict) else outputs
                loss = criterion(logits, labels)
                
                total_loss += loss.item()
                _, predicted = torch.max(logits, 1)
                correct_predictions += (predicted == labels).sum().item()
                total_samples += labels.size(0)
        
        avg_loss = total_loss / len(dataloader)
        accuracy = correct_predictions / total_samples
        
        return {
            'loss': avg_loss,
            'accuracy': accuracy
        }
    
    def train_model(self, model_name: str, model: nn.Module, 
                   train_loader: DataLoader, val_loader: DataLoader) -> Dict:
        """Train a single model"""
        
        self._log(f"🚀 Training {model_name}...")
        
        # Setup training components
        criterion = nn.CrossEntropyLoss()
        optimizer, scheduler = self.create_optimizer(model)
        
        # Training state
        best_val_accuracy = 0.0
        train_history = {'losses': [], 'accuracies': []}
        val_history = {'losses': [], 'accuracies': []}
        
        # Training loop
        for epoch in range(self.config['epochs']):
            start_time = time.time()
            
            # Training
            train_metrics = self.train_epoch(model, train_loader, optimizer, criterion, epoch)
            train_history['losses'].append(train_metrics['loss'])
            train_history['accuracies'].append(train_metrics['accuracy'])
            
            # Validation
            if val_loader:
                val_metrics = self.validate(model, val_loader, criterion)
                val_history['losses'].append(val_metrics['loss'])
                val_history['accuracies'].append(val_metrics['accuracy'])
            else:
                val_metrics = train_metrics  # Fallback if no validation set
            
            # Scheduler step
            if isinstance(scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_metrics['accuracy'])
            else:
                scheduler.step()
            
            epoch_time = time.time() - start_time
            
            # Logging
            if self.is_master:
                self._log(f"Epoch {epoch+1}/{self.config['epochs']}: "
                         f"Train Loss: {train_metrics['loss']:.4f}, "
                         f"Train Acc: {train_metrics['accuracy']:.4f}, "
                         f"Val Loss: {val_metrics['loss']:.4f}, "
                         f"Val Acc: {val_metrics['accuracy']:.4f}, "
                         f"Time: {epoch_time:.2f}s")
                
                if self.use_wandb:
                    wandb.log({
                        f'{model_name}/train_loss': train_metrics['loss'],
                        f'{model_name}/train_accuracy': train_metrics['accuracy'],
                        f'{model_name}/val_loss': val_metrics['loss'],
                        f'{model_name}/val_accuracy': val_metrics['accuracy'],
                        f'{model_name}/learning_rate': optimizer.param_groups[0]['lr'],
                        'epoch': epoch + 1
                    })
            
            # Save best model
            if val_metrics['accuracy'] > best_val_accuracy:
                best_val_accuracy = val_metrics['accuracy']
                
                if self.is_master:
                    # Save model state
                    save_path = os.path.join(self.model_dir, f'{model_name}_best.pth')
                    if hasattr(model, 'module'):  # DDP wrapper
                        torch.save(model.module.state_dict(), save_path)
                    else:
                        torch.save(model.state_dict(), save_path)
        
        self._log(f"✅ {model_name} training completed! Best Val Acc: {best_val_accuracy:.4f}")
        
        return {
            'best_accuracy': best_val_accuracy,
            'train_history': train_history,
            'val_history': val_history
        }
    
    def run_training(self):
        """Run complete training pipeline"""
        
        self._log("🎯 Starting large-scale multimodal training...")
        start_time = time.time()
        
        try:
            # Create dataloaders
            train_loader, val_loader, test_loader = self.create_dataloaders()
            
            # Create models
            models = self.create_models()
            
            # Train each model variant
            results = {}
            for model_name, model in models.items():
                model_results = self.train_model(model_name, model, train_loader, val_loader)
                results[model_name] = model_results
                
                # Optional: early stopping for less promising models
                if len(results) > 1 and model_results['best_accuracy'] < 0.6:
                    self._log(f"⚠️ {model_name} showing poor performance, consider stopping")
            
            # Save results
            if self.is_master:
                results_file = os.path.join(self.results_dir, 'training_results.json')
                with open(results_file, 'w') as f:
                    json.dump(results, f, indent=2, default=str)
                
                self._log(f"💾 Results saved to {results_file}")
            
            total_time = time.time() - start_time
            self._log(f"🎉 Training completed in {total_time/3600:.2f} hours!")
            
            # Find best model
            best_model = max(results.items(), key=lambda x: x[1]['best_accuracy'])
            self._log(f"🏆 Best model: {best_model[0]} (Acc: {best_model[1]['best_accuracy']:.4f})")
            
            return results
            
        except Exception as e:
            self._log(f"❌ Training failed: {str(e)}", level='error')
            raise
        
        finally:
            # Cleanup
            if self.use_wandb:
                wandb.finish()

def main():
    """Main training function"""
    
    # Parse arguments (simplified for example)
    import argparse
    parser = argparse.ArgumentParser(description='Large-Scale Multimodal Training')
    parser.add_argument('--accelerator', type=str, choices=['tpu', 'gpu'], default='gpu',
                      help='Accelerator type')
    parser.add_argument('--dataset_scale', type=str, choices=['large', 'medium'], default='large',
                      help='Dataset scale')
    
    args = parser.parse_args()
    
    # Create configuration
    config = LargeScaleConfig(
        accelerator_type=args.accelerator,
        dataset_scale=args.dataset_scale
    )
    
    # Initialize trainer
    trainer = LargeScaleTrainer(config)
    
    # Run training
    results = trainer.run_training()
    
    return results

if __name__ == "__main__":
    results = main()
