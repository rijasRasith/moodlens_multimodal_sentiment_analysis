"""
Large-Scale Configuration for TPU/GPU Training
============================================

Optimized configuration for training on CelebA/FaceForensics datasets
with TPU v5e-1 and T4 GPU resources.

Features:
- TPU-optimized batch sizes and settings
- Multi-dataset support
- Distributed training configurations
- Memory-efficient data loading
- Advanced augmentation strategies
"""

import os
from typing import Dict, Any

class LargeScaleConfig:
    """Configuration class for large-scale multimodal training"""
    
    def __init__(self, accelerator_type='tpu', dataset_scale='large'):
        self.accelerator_type = accelerator_type.lower()
        self.dataset_scale = dataset_scale.lower()
        
        # Base configuration
        self.base_config = self._get_base_config()
        
        # Accelerator-specific optimizations
        if self.accelerator_type == 'tpu':
            self.config = self._get_tpu_config()
        elif self.accelerator_type == 'gpu':
            self.config = self._get_gpu_config()
        else:
            raise ValueError(f"Unsupported accelerator: {accelerator_type}")
        
        # Dataset-specific optimizations
        self._apply_dataset_optimizations()
    
    def _get_base_config(self) -> Dict[str, Any]:
        """Base configuration applicable to all setups"""
        return {
            # Data settings
            'datasets': {
                'celeba': {
                    'path': 'data/celeba',
                    'image_dir': 'img_align_celeba',
                    'attr_file': 'list_attr_celeba.txt',
                    'bbox_file': 'list_bbox_celeba.txt',
                    'landmarks_file': 'list_landmarks_align_celeba.txt'
                },
                'faceforensics': {
                    'path': 'data/faceforensics',
                    'real_dir': 'original_sequences',
                    'fake_dir': 'manipulated_sequences',
                    'metadata_file': 'metadata.json'
                },
                'flickr8k': {
                    'path': 'data/flickr8k',
                    'image_dir': 'Images',
                    'captions_file': 'captions.txt'
                }
            },
            
            # Model architecture
            'model': {
                'text_model': 'distilbert-base-uncased',
                'image_backbone': 'resnet50',
                'fusion_strategy': 'full_enhanced',
                'num_classes': 3,
                'dropout_rate': 0.1,  # Reduced for large datasets
                'hidden_dim': 768,
                'fusion_dim': 512
            },
            
            # Advanced augmentation
            'augmentation': {
                'use_advanced_aug': True,
                'mixup_alpha': 0.2,
                'cutmix_alpha': 1.0,
                'randaugment_n': 2,
                'randaugment_m': 9,
                'face_crop_prob': 0.3,
                'face_blur_prob': 0.1
            },
            
            # Face detection optimizations
            'face_detection': {
                'detector': 'mtcnn',  # More accurate than haar for large datasets
                'min_face_size': 20,
                'confidence_threshold': 0.95,
                'batch_process': True,
                'cache_results': True,
                'use_gpu_acceleration': True
            },
            
            # Memory and performance
            'performance': {
                'pin_memory': True,
                'persistent_workers': True,
                'prefetch_factor': 4,
                'mixed_precision': True,
                'compile_model': True,  # PyTorch 2.0+ optimization
                'gradient_checkpointing': True
            },
            
            # Logging and monitoring
            'logging': {
                'use_wandb': True,
                'log_interval': 100,
                'save_checkpoint_interval': 1000,
                'validate_interval': 2000,
                'log_images': True,
                'max_images_to_log': 16
            }
        }
    
    def _get_tpu_config(self) -> Dict[str, Any]:
        """TPU v5e-1 optimized configuration"""
        config = self.base_config.copy()
        
        # TPU-specific optimizations
        config.update({
            'device': 'tpu',
            'use_tpu': True,
            'tpu_cores': 8,  # v5e-1 has 8 cores
            
            # Batch sizes optimized for TPU
            'batch_size': 128,  # Per core: 128 * 8 = 1024 global batch size
            'eval_batch_size': 256,
            'gradient_accumulation_steps': 1,  # TPUs handle large batches well
            
            # Learning rates scaled for large batch size
            'learning_rate': {
                'text_lr': 3e-4,    # Scaled up from 2e-5
                'image_lr': 1e-3,   # Scaled up from 1e-4
                'multimodal_lr': 5e-4,
                'warmup_steps': 2000,
                'lr_scheduler': 'cosine_with_restarts'
            },
            
            # Training settings
            'epochs': 50,  # Can afford more epochs with efficient TPU training
            'max_steps': 100000,
            'warmup_ratio': 0.1,
            
            # TPU-specific data loading
            'dataloader': {
                'num_workers': 8,  # Matches TPU cores
                'drop_last': True,  # Required for TPU
                'multiprocessing_context': 'spawn'
            },
            
            # Memory optimizations for TPU
            'memory': {
                'max_image_size': 384,  # Larger images for better quality
                'max_sequence_length': 256,  # Longer sequences for richer text
                'use_bfloat16': True,  # TPU-native precision
                'dynamic_padding': False  # Fixed padding for TPU efficiency
            }
        })
        
        return config
    
    def _get_gpu_config(self) -> Dict[str, Any]:
        """T4 GPU optimized configuration"""
        config = self.base_config.copy()
        
        # GPU-specific optimizations
        config.update({
            'device': 'cuda',
            'use_tpu': False,
            
            # Batch sizes for T4 GPU (16GB memory)
            'batch_size': 64,  # Balanced for T4 memory
            'eval_batch_size': 128,
            'gradient_accumulation_steps': 4,  # Effective batch size: 64*4=256
            
            # Learning rates
            'learning_rate': {
                'text_lr': 2e-4,
                'image_lr': 5e-4,
                'multimodal_lr': 3e-4,
                'warmup_steps': 1000,
                'lr_scheduler': 'cosine_with_restarts'
            },
            
            # Training settings
            'epochs': 30,
            'max_steps': 50000,
            'warmup_ratio': 0.1,
            
            # GPU-specific data loading
            'dataloader': {
                'num_workers': 4,  # Optimal for single GPU
                'drop_last': False,
                'multiprocessing_context': 'fork'
            },
            
            # Memory optimizations for GPU
            'memory': {
                'max_image_size': 224,  # Standard for GPU memory constraints
                'max_sequence_length': 128,
                'use_fp16': True,  # GPU-optimized precision
                'dynamic_padding': True,
                'cache_size': 1000  # Image cache for faster loading
            }
        })
        
        return config
    
    def _apply_dataset_optimizations(self):
        """Apply dataset-specific optimizations"""
        if self.dataset_scale == 'large':
            # Optimizations for CelebA (200K+) / FaceForensics (1M+) scale
            self.config['data_sampling'] = {
                'use_stratified_sampling': True,
                'face_ratio_target': 0.7,  # 70% face images for face-rich datasets
                'class_balance_method': 'weighted_sampler',
                'hard_negative_ratio': 0.2,
                'data_cache_size': 10000 if self.accelerator_type == 'tpu' else 5000
            }
            
            # Preprocessing pipeline optimizations
            self.config['preprocessing'] = {
                'use_parallel_processing': True,
                'preprocessing_workers': 16 if self.accelerator_type == 'tpu' else 8,
                'batch_face_detection': True,
                'face_detection_batch_size': 64,
                'precompute_features': False,  # Too large for precomputation
                'use_tfrecords': self.accelerator_type == 'tpu'  # TFRecords for TPU
            }
            
        elif self.dataset_scale == 'medium':
            # Optimizations for combined datasets (50K-200K)
            self.config['data_sampling'] = {
                'use_stratified_sampling': True,
                'face_ratio_target': 0.5,
                'class_balance_method': 'oversampling',
                'data_cache_size': 5000 if self.accelerator_type == 'tpu' else 2000
            }
    
    def get_config(self) -> Dict[str, Any]:
        """Get the complete configuration"""
        return self.config
    
    def get_dataloader_config(self) -> Dict[str, Any]:
        """Get dataloader-specific configuration"""
        return {
            'batch_size': self.config['batch_size'],
            'num_workers': self.config['dataloader']['num_workers'],
            'pin_memory': self.config['performance']['pin_memory'],
            'persistent_workers': self.config['performance']['persistent_workers'],
            'prefetch_factor': self.config['performance']['prefetch_factor'],
            'drop_last': self.config['dataloader']['drop_last']
        }
    
    def get_optimizer_config(self) -> Dict[str, Any]:
        """Get optimizer configuration"""
        return {
            'text_lr': self.config['learning_rate']['text_lr'],
            'image_lr': self.config['learning_rate']['image_lr'],
            'multimodal_lr': self.config['learning_rate']['multimodal_lr'],
            'warmup_steps': self.config['learning_rate']['warmup_steps'],
            'lr_scheduler': self.config['learning_rate']['lr_scheduler'],
            'gradient_accumulation_steps': self.config['gradient_accumulation_steps']
        }

# Factory functions for common configurations
def get_tpu_large_config():
    """Get TPU configuration for large-scale training"""
    return LargeScaleConfig(accelerator_type='tpu', dataset_scale='large')

def get_gpu_large_config():
    """Get GPU configuration for large-scale training"""
    return LargeScaleConfig(accelerator_type='gpu', dataset_scale='large')

def get_tpu_medium_config():
    """Get TPU configuration for medium-scale training"""
    return LargeScaleConfig(accelerator_type='tpu', dataset_scale='medium')

def get_gpu_medium_config():
    """Get GPU configuration for medium-scale training"""
    return LargeScaleConfig(accelerator_type='gpu', dataset_scale='medium')

# Example usage
if __name__ == "__main__":
    print("🔧 Large-Scale Configuration Examples:")
    
    # TPU configuration
    tpu_config = get_tpu_large_config()
    print(f"\n📊 TPU Config - Batch Size: {tpu_config.get_config()['batch_size']}")
    print(f"   Global Batch Size: {tpu_config.get_config()['batch_size'] * 8}")
    
    # GPU configuration  
    gpu_config = get_gpu_large_config()
    print(f"\n🎮 GPU Config - Batch Size: {gpu_config.get_config()['batch_size']}")
    print(f"   Effective Batch Size: {gpu_config.get_config()['batch_size'] * gpu_config.get_config()['gradient_accumulation_steps']}")
