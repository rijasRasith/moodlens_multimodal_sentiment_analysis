"""
Comprehensive Logging System for Multimodal Sentiment Analysis
==============================================================

Author: Enhanced Logging Implementation
Description: Advanced logging system that captures all aspects of training:
- Data loading and preprocessing
- Model initialization and configuration
- Training progress and metrics
- Evaluation results and analysis
- Errors and warnings
- Hyperparameter tracking
- Reproducibility information

Features:
- Multi-level logging (DEBUG, INFO, WARNING, ERROR)
- Structured logging with JSON format
- File and console output
- Training metrics tracking
- Configuration logging
- Performance monitoring
- Reproducibility tracking
"""

import logging
import json
import os
import time
import datetime
from typing import Dict, Any, Optional, Union
import torch
import numpy as np
import pandas as pd
from pathlib import Path
import traceback
import sys

class MultimodalLogger:
    def __init__(self, 
                 experiment_name: str = "multimodal_sentiment_analysis",
                 log_dir: str = "logs",
                 log_level: str = "INFO",
                 console_output: bool = True,
                 json_logging: bool = True):
        """
        Initialize comprehensive logging system
        
        Args:
            experiment_name: Name of the experiment/run
            log_dir: Directory to store log files
            log_level: Logging level (DEBUG, INFO, WARNING, ERROR)
            console_output: Whether to output to console
            json_logging: Whether to include structured JSON logging
        """
        
        self.experiment_name = experiment_name
        self.log_dir = Path(log_dir)
        self.json_logging = json_logging
        
        # Create log directory
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # Generate unique run ID with timestamp
        self.run_id = f"{experiment_name}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        # Setup logging
        self.logger = self._setup_logger(log_level, console_output)
        
        # Initialize tracking dictionaries
        self.config = {}
        self.metrics = {}
        self.training_history = {
            'train_losses': [],
            'train_accuracies': [],
            'val_losses': [],
            'val_accuracies': [],
            'learning_rates': [],
            'epochs': [],
            'batch_times': [],
            'memory_usage': []
        }
        self.model_info = {}
        self.device_info = {}
        self.dataset_info = {}
        
        # Start timing
        self.start_time = time.time()
        self.epoch_start_time = None
        self.batch_start_time = None
        
        self.info("🚀 Multimodal Logger initialized")
        self.info(f"📁 Run ID: {self.run_id}")
        self.info(f"📂 Log directory: {self.log_dir}")
    
    def _setup_logger(self, log_level: str, console_output: bool) -> logging.Logger:
        """Setup logger with file and console handlers"""
        
        logger = logging.getLogger(self.run_id)
        logger.setLevel(getattr(logging, log_level.upper()))
        
        # Clear existing handlers
        logger.handlers.clear()
        
        # Create formatters
        detailed_formatter = logging.Formatter(
            '%(asctime)s | %(levelname)-8s | %(name)s | %(funcName)s:%(lineno)d | %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        
        simple_formatter = logging.Formatter(
            '%(asctime)s | %(levelname)-8s | %(message)s',
            datefmt='%H:%M:%S'
        )
        
        # File handler for detailed logs
        file_handler = logging.FileHandler(
            self.log_dir / f"{self.run_id}_detailed.log",
            encoding='utf-8'
        )
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(detailed_formatter)
        logger.addHandler(file_handler)
        
        # File handler for main training log
        training_handler = logging.FileHandler(
            self.log_dir / f"{self.run_id}_training.log",
            encoding='utf-8'
        )
        training_handler.setLevel(logging.INFO)
        training_handler.setFormatter(simple_formatter)
        logger.addHandler(training_handler)
        
        # Console handler
        if console_output:
            console_handler = logging.StreamHandler(sys.stdout)
            console_handler.setLevel(logging.INFO)
            console_handler.setFormatter(simple_formatter)
            logger.addHandler(console_handler)
        
        return logger
    
    def _log_json(self, event_type: str, data: Dict[str, Any]):
        """Log structured JSON data"""
        
        if not self.json_logging:
            return
            
        json_entry = {
            'timestamp': datetime.datetime.now().isoformat(),
            'run_id': self.run_id,
            'event_type': event_type,
            'data': data
        }
        
        # Save to JSON log file
        json_file = self.log_dir / f"{self.run_id}_events.jsonl"
        with open(json_file, 'a', encoding='utf-8') as f:
            f.write(json.dumps(json_entry, default=str) + '\n')
    
    def debug(self, message: str, **kwargs):
        """Log debug message"""
        self.logger.debug(message)
        if kwargs:
            self._log_json('debug', {'message': message, **kwargs})
    
    def info(self, message: str, **kwargs):
        """Log info message"""
        self.logger.info(message)
        if kwargs:
            self._log_json('info', {'message': message, **kwargs})
    
    def warning(self, message: str, **kwargs):
        """Log warning message"""
        self.logger.warning(message)
        self._log_json('warning', {'message': message, **kwargs})
    
    def error(self, message: str, error: Optional[Exception] = None, **kwargs):
        """Log error message"""
        self.logger.error(message)
        
        error_data = {'message': message, **kwargs}
        if error:
            error_data['error_type'] = type(error).__name__
            error_data['error_message'] = str(error)
            error_data['traceback'] = traceback.format_exc()
        
        self._log_json('error', error_data)
    
    def log_config(self, config: Dict[str, Any]):
        """Log experiment configuration"""
        
        self.config = config.copy()
        
        self.info("📋 EXPERIMENT CONFIGURATION")
        self.info("=" * 50)
        
        # Log basic config
        for key, value in config.items():
            self.info(f"   {key}: {value}")
        
        # Add system info
        system_info = {
            'python_version': sys.version.split()[0],
            'torch_version': torch.__version__,
            'numpy_version': np.__version__,
            'pandas_version': pd.__version__
        }
        
        self.info("\n🔧 SYSTEM INFORMATION")
        for key, value in system_info.items():
            self.info(f"   {key}: {value}")
        
        # Log to JSON
        self._log_json('configuration', {
            'experiment_config': config,
            'system_info': system_info
        })
    
    def log_device_info(self, device_manager):
        """Log device and hardware information"""
        
        device_info = {
            'device': str(device_manager.device),
            'device_type': device_manager.device_type,
            'optimal_batch_size': device_manager.get_optimal_batch_size(),
            'optimal_workers': device_manager.get_optimal_workers()
        }
        
        # Get memory info
        memory_info = device_manager.get_memory_info()
        device_info.update(memory_info)
        
        # TPU specific info
        if device_manager.device_type == 'tpu' and device_manager.xm:
            device_info.update({
                'tpu_cores': device_manager.xm.xrt_world_size(),
                'tpu_ordinal': device_manager.xm.get_ordinal()
            })
        
        # GPU specific info
        elif device_manager.device_type == 'cuda':
            device_info.update({
                'gpu_name': torch.cuda.get_device_name(),
                'gpu_count': torch.cuda.device_count(),
                'cuda_version': torch.version.cuda
            })
        
        self.device_info = device_info
        
        self.info("💻 DEVICE INFORMATION")
        self.info("=" * 50)
        for key, value in device_info.items():
            if isinstance(value, float):
                self.info(f"   {key}: {value:.2f}")
            else:
                self.info(f"   {key}: {value}")
        
        self._log_json('device_info', device_info)
    
    def log_dataset_info(self, dataset, train_loader, test_loader):
        """Log dataset information and statistics"""
        
        dataset_info = {
            'total_samples': len(dataset),
            'train_samples': len(train_loader.dataset),
            'test_samples': len(test_loader.dataset),
            'batch_size': train_loader.batch_size,
            'num_workers': train_loader.num_workers
        }
        
        # Get class distribution if available
        if hasattr(dataset, 'df') and 'sentiment' in dataset.df.columns:
            class_distribution = dataset.df['sentiment'].value_counts().to_dict()
            dataset_info['class_distribution'] = class_distribution
        
        # Get dataset mode info
        if hasattr(dataset, 'mode'):
            dataset_info['dataset_mode'] = dataset.mode
        
        self.dataset_info = dataset_info
        
        self.info("📊 DATASET INFORMATION")
        self.info("=" * 50)
        for key, value in dataset_info.items():
            self.info(f"   {key}: {value}")
        
        self._log_json('dataset_info', dataset_info)
    
    def log_model_info(self, models: Dict[str, torch.nn.Module]):
        """Log model architecture and parameter information"""
        
        model_info = {}
        
        self.info("🤖 MODEL INFORMATION")
        self.info("=" * 50)
        
        for name, model in models.items():
            # Count parameters
            total_params = sum(p.numel() for p in model.parameters())
            trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            
            info = {
                'total_parameters': total_params,
                'trainable_parameters': trainable_params,
                'model_size_mb': total_params * 4 / (1024 * 1024),  # Assuming float32
                'architecture': str(model.__class__.__name__)
            }
            
            model_info[name] = info
            
            self.info(f"\n📋 Model: {name}")
            self.info(f"   Architecture: {info['architecture']}")
            self.info(f"   Total parameters: {total_params:,}")
            self.info(f"   Trainable parameters: {trainable_params:,}")
            self.info(f"   Model size: {info['model_size_mb']:.1f} MB")
        
        self.model_info = model_info
        self._log_json('model_info', model_info)
    
    def log_training_start(self, model_name: str, optimizer_info: Dict[str, Any]):
        """Log training start for a specific model"""
        
        self.info(f"\n🚀 STARTING TRAINING: {model_name}")
        self.info("=" * 60)
        
        # Log optimizer info
        self.info("🔧 Optimizer Configuration:")
        for key, value in optimizer_info.items():
            self.info(f"   {key}: {value}")
        
        # Log reproducibility info
        seed_info = {
            'torch_seed': torch.initial_seed(),
            'numpy_seed': np.random.get_state()[1][0] if hasattr(np.random, 'get_state') else 'unknown'
        }
        
        self.info("🎲 Reproducibility Information:")
        for key, value in seed_info.items():
            self.info(f"   {key}: {value}")
        
        self.epoch_start_time = time.time()
        
        training_start_data = {
            'model_name': model_name,
            'optimizer_info': optimizer_info,
            'seed_info': seed_info,
            'start_time': datetime.datetime.now().isoformat()
        }
        
        self._log_json('training_start', training_start_data)
    
    def log_epoch_start(self, epoch: int, total_epochs: int):
        """Log epoch start"""
        self.epoch_start_time = time.time()
        self.info(f"\n📅 Epoch {epoch + 1}/{total_epochs}")
        self.info("-" * 40)
    
    def log_batch_metrics(self, batch_idx: int, total_batches: int, 
                         loss: float, accuracy: float = None, 
                         learning_rate: float = None, **kwargs):
        """Log batch-level metrics"""
        
        if batch_idx % 50 == 0:  # Log every 50 batches to avoid spam
            message = f"Batch {batch_idx}/{total_batches} | Loss: {loss:.4f}"
            
            if accuracy is not None:
                message += f" | Acc: {accuracy:.4f}"
            
            if learning_rate is not None:
                message += f" | LR: {learning_rate:.2e}"
            
            self.debug(message)
            
            # Log memory usage if available
            if hasattr(self, 'device_info') and 'gpu_total' in self.device_info:
                if torch.cuda.is_available():
                    gpu_memory = torch.cuda.memory_allocated() / 1e9
                    message += f" | GPU: {gpu_memory:.1f}GB"
    
    def log_epoch_end(self, epoch: int, train_loss: float, train_acc: float,
                     val_loss: float, val_acc: float, learning_rate: float = None,
                     **kwargs):
        """Log epoch completion with metrics"""
        
        epoch_time = time.time() - self.epoch_start_time if self.epoch_start_time else 0
        
        # Store metrics
        self.training_history['epochs'].append(epoch)
        self.training_history['train_losses'].append(train_loss)
        self.training_history['train_accuracies'].append(train_acc)
        self.training_history['val_losses'].append(val_loss)
        self.training_history['val_accuracies'].append(val_acc)
        
        if learning_rate:
            self.training_history['learning_rates'].append(learning_rate)
        
        # Log epoch summary
        self.info(f"✅ Epoch {epoch + 1} completed in {epoch_time:.1f}s")
        self.info(f"   Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
        self.info(f"   Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")
        
        if learning_rate:
            self.info(f"   Learning Rate: {learning_rate:.2e}")
        
        # Log additional metrics
        for key, value in kwargs.items():
            self.info(f"   {key}: {value:.4f}")
        
        epoch_data = {
            'epoch': epoch,
            'train_loss': train_loss,
            'train_accuracy': train_acc,
            'val_loss': val_loss,
            'val_accuracy': val_acc,
            'epoch_time': epoch_time,
            'learning_rate': learning_rate,
            **kwargs
        }
        
        self._log_json('epoch_end', epoch_data)
    
    def log_evaluation_results(self, model_name: str, results: Dict[str, Any]):
        """Log comprehensive evaluation results"""
        
        self.info(f"\n📊 EVALUATION RESULTS: {model_name}")
        self.info("=" * 60)
        
        # Log overall metrics
        if 'overall_metrics' in results:
            self.info("🎯 Overall Performance:")
            for metric, value in results['overall_metrics'].items():
                if isinstance(value, (int, float)):
                    self.info(f"   {metric}: {value:.4f}")
                else:
                    self.info(f"   {metric}: {value}")
        
        # Log class-specific metrics
        if 'class_metrics' in results:
            self.info("\n📋 Class-wise Performance:")
            for class_name, metrics in results['class_metrics'].items():
                self.info(f"   {class_name}:")
                # Handle case where metrics might be a float (accuracy, macro avg, etc.)
                if isinstance(metrics, (int, float)):
                    self.info(f"     value: {metrics:.4f}")
                elif isinstance(metrics, dict):
                    for metric, value in metrics.items():
                        if isinstance(value, (int, float)):
                            self.info(f"     {metric}: {value:.4f}")
                        else:
                            self.info(f"     {metric}: {value}")
                else:
                    self.info(f"     {metrics}")
        
        # Log face analysis if available
        if 'face_analysis' in results:
            self.info("\n👤 Face Analysis:")
            for metric, value in results['face_analysis'].items():
                if isinstance(value, (int, float)):
                    self.info(f"   {metric}: {value:.4f}")
                else:
                    self.info(f"   {metric}: {value}")
        
        self._log_json('evaluation_results', {
            'model_name': model_name,
            'results': results
        })
    
    def log_training_complete(self, best_model: str, best_f1: float, 
                            total_time: float):
        """Log training completion summary"""
        
        self.info("\n🎉 TRAINING COMPLETED!")
        self.info("=" * 60)
        self.info(f"⏱️ Total training time: {total_time/3600:.2f} hours")
        self.info(f"🏆 Best model: {best_model}")
        self.info(f"📊 Best F1-score: {best_f1:.4f}")
        
        completion_data = {
            'best_model': best_model,
            'best_f1_score': best_f1,
            'total_time_hours': total_time / 3600,
            'training_history': self.training_history
        }
        
        self._log_json('training_complete', completion_data)
        
        # Save final summary
        self._save_experiment_summary()
    
    def _save_experiment_summary(self):
        """Save comprehensive experiment summary"""
        
        summary = {
            'experiment_info': {
                'run_id': self.run_id,
                'experiment_name': self.experiment_name,
                'start_time': datetime.datetime.fromtimestamp(self.start_time).isoformat(),
                'end_time': datetime.datetime.now().isoformat(),
                'duration_hours': (time.time() - self.start_time) / 3600
            },
            'configuration': self.config,
            'device_info': self.device_info,
            'dataset_info': self.dataset_info,
            'model_info': self.model_info,
            'training_history': self.training_history,
            'metrics': self.metrics
        }
        
        # Save to JSON file
        summary_file = self.log_dir / f"{self.run_id}_summary.json"
        with open(summary_file, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, default=str)
        
        self.info(f"📄 Experiment summary saved: {summary_file}")
    
    def log_error_and_exit(self, error: Exception, context: str = ""):
        """Log error and prepare for graceful exit"""
        
        self.error(f"FATAL ERROR {context}: {str(error)}", error=error)
        
        # Save partial results
        self._save_experiment_summary()
        
        self.info("💾 Partial results saved due to error")

# Convenience functions for backward compatibility
def create_logger(experiment_name: str = "multimodal_sentiment", 
                 log_dir: str = "logs",
                 **kwargs) -> MultimodalLogger:
    """Create a multimodal logger instance"""
    return MultimodalLogger(experiment_name=experiment_name, log_dir=log_dir, **kwargs)

def setup_reproducibility(seed: int = 42, logger: MultimodalLogger = None):
    """Setup reproducible training environment"""
    
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    
    # For reproducible behavior
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    if logger:
        logger.info(f"🎲 Reproducibility set up with seed: {seed}")
        logger._log_json('reproducibility', {'seed': seed})
    
    return seed
