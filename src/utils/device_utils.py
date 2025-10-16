"""
Advanced Device Detection and Optimization Utilities
====================================================

Author: Enhanced for TPU/GPU support
Description: Comprehensive device detection and optimization for:
- Google Colab TPU v2/v3/v4/v5
- CUDA GPUs (single/multi)
- CPU fallback
- Memory optimization
- Model compilation for TPU

Features:
- TPU detection and setup
- Multi-GPU support
- Memory monitoring
- Performance optimization
- Device-specific batch sizing
"""

import torch
import os
import psutil
from typing import Tuple, Optional, Dict, Any
import warnings

class DeviceManager:
    def __init__(self, prefer_tpu: bool = True, verbose: bool = True):
        """
        Initialize device manager with TPU/GPU detection
        
        Args:
            prefer_tpu: Whether to prefer TPU over GPU if both available
            verbose: Whether to print detailed device information
        """
        self.prefer_tpu = prefer_tpu
        self.verbose = verbose
        self.device = None
        self.device_type = None
        self.tpu_available = False
        self.xm = None
        
        # Detect and setup device
        self._detect_and_setup_device()
    
    def _detect_and_setup_device(self):
        """Detect and setup the best available device"""
        
        if self.verbose:
            print("🔍 ADVANCED DEVICE DETECTION")
            print("=" * 50)
        
        # 1. Try TPU first (if preferred and available)
        if self.prefer_tpu:
            tpu_device = self._setup_tpu()
            if tpu_device is not None:
                self.device = tpu_device
                self.device_type = 'tpu'
                return
        
        # 2. Try CUDA GPU
        gpu_device = self._setup_gpu()
        if gpu_device is not None:
            self.device = gpu_device
            self.device_type = 'cuda'
            return
        
        # 3. Fallback to CPU
        self.device = torch.device('cpu')
        self.device_type = 'cpu'
        
        if self.verbose:
            print(f"⚠️ Using CPU fallback")
    
    def _setup_tpu(self) -> Optional[torch.device]:
        """Setup TPU device if available"""
        
        try:
            # Check if we're in Colab with TPU runtime
            import torch_xla
            import torch_xla.core.xla_model as xm
            import torch_xla.distributed.parallel_loader as pl
            
            self.xm = xm
            self.tpu_available = True
            
            # Get TPU device
            device = xm.xla_device()
            
            if self.verbose:
                print("✅ TPU detected and configured!")
                print(f"   Device: {device}")
                print(f"   TPU cores: {xm.xrt_world_size()}")
                print(f"   Current ordinal: {xm.get_ordinal()}")
                
                # TPU version detection
                try:
                    tpu_env = os.environ.get('TPU_NAME', 'Unknown')
                    print(f"   TPU Name: {tpu_env}")
                except:
                    pass
            
            return device
            
        except ImportError:
            if self.verbose:
                print("⚠️ torch_xla not available (not in TPU environment)")
            return None
        except Exception as e:
            if self.verbose:
                print(f"⚠️ TPU setup failed: {e}")
            return None
    
    def _setup_gpu(self) -> Optional[torch.device]:
        """Setup GPU device if available"""
        
        if not torch.cuda.is_available():
            if self.verbose:
                print("⚠️ CUDA not available")
            return None
        
        # Get GPU info
        gpu_count = torch.cuda.device_count()
        current_gpu = torch.cuda.current_device()
        gpu_name = torch.cuda.get_device_name(current_gpu)
        gpu_memory = torch.cuda.get_device_properties(current_gpu).total_memory / 1e9
        
        if self.verbose:
            print("✅ GPU detected and configured!")
            print(f"   Device: cuda:{current_gpu}")
            print(f"   GPU Name: {gpu_name}")
            print(f"   GPU Memory: {gpu_memory:.1f} GB")
            print(f"   Available GPUs: {gpu_count}")
            
            # Show memory usage
            if torch.cuda.is_available():
                allocated = torch.cuda.memory_allocated(current_gpu) / 1e9
                reserved = torch.cuda.memory_reserved(current_gpu) / 1e9
                print(f"   Memory - Allocated: {allocated:.2f} GB, Reserved: {reserved:.2f} GB")
        
        return torch.device(f'cuda:{current_gpu}')
    
    def get_optimal_batch_size(self, base_batch_size: int = 16) -> int:
        """Get optimal batch size based on device capabilities"""
        
        if self.device_type == 'tpu':
            # TPU performs best with larger batch sizes (multiples of 8)
            optimal_size = max(32, base_batch_size)
            # Ensure multiple of 8 for TPU efficiency
            optimal_size = ((optimal_size + 7) // 8) * 8
            return optimal_size
            
        elif self.device_type == 'cuda':
            # GPU batch size based on memory
            gpu_memory = torch.cuda.get_device_properties(self.device).total_memory / 1e9
            
            if gpu_memory >= 16:  # High-end GPU
                return base_batch_size * 2
            elif gpu_memory >= 8:   # Mid-range GPU
                return base_batch_size
            else:                   # Low-end GPU
                return max(8, base_batch_size // 2)
                
        else:  # CPU
            # CPU - smaller batch size
            cpu_count = psutil.cpu_count()
            return max(4, min(base_batch_size // 2, cpu_count))
    
    def get_optimal_workers(self) -> int:
        """Get optimal number of data loader workers"""
        
        if self.device_type == 'tpu':
            # TPU - minimal workers (TPU handles parallelism)
            return 0
        elif self.device_type == 'cuda':
            # GPU - moderate workers
            return min(8, psutil.cpu_count())
        else:  # CPU
            # CPU - more workers for parallel processing
            return psutil.cpu_count()
    
    def optimize_model_for_device(self, model: torch.nn.Module) -> torch.nn.Module:
        """Optimize model for specific device"""
        
        model = model.to(self.device)
        
        if self.device_type == 'tpu':
            if self.verbose:
                print("🚀 Applying TPU optimizations...")
            
            # TPU-specific optimizations
            # Note: Model compilation happens during training, not here
            return model
            
        elif self.device_type == 'cuda':
            if self.verbose:
                print("🚀 Applying GPU optimizations...")
            
            # Enable GPU optimizations
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.deterministic = False
            
            # Multi-GPU support if available
            if torch.cuda.device_count() > 1:
                if self.verbose:
                    print(f"   Using {torch.cuda.device_count()} GPUs with DataParallel")
                model = torch.nn.DataParallel(model)
            
            return model
        
        else:  # CPU
            if self.verbose:
                print("🚀 Applying CPU optimizations...")
            
            # CPU optimizations
            torch.set_num_threads(psutil.cpu_count())
            return model
    
    def clear_cache(self):
        """Clear device cache"""
        
        if self.device_type == 'cuda':
            torch.cuda.empty_cache()
            if self.verbose:
                print("🧹 GPU cache cleared")
                
        elif self.device_type == 'tpu' and self.xm is not None:
            # TPU cache management
            try:
                self.xm.mark_step()
                if self.verbose:
                    print("🧹 TPU step marked")
            except:
                pass
    
    def get_memory_info(self) -> Dict[str, float]:
        """Get current memory usage information"""
        
        info = {}
        
        if self.device_type == 'cuda':
            info['gpu_allocated'] = torch.cuda.memory_allocated(self.device) / 1e9
            info['gpu_reserved'] = torch.cuda.memory_reserved(self.device) / 1e9
            info['gpu_total'] = torch.cuda.get_device_properties(self.device).total_memory / 1e9
            
        # System memory
        memory = psutil.virtual_memory()
        info['system_total'] = memory.total / 1e9
        info['system_available'] = memory.available / 1e9
        info['system_used'] = memory.used / 1e9
        
        return info
    
    def print_device_info(self):
        """Print comprehensive device information"""
        
        print("\n📊 DEVICE INFORMATION")
        print("=" * 50)
        print(f"Selected Device: {self.device}")
        print(f"Device Type: {self.device_type.upper()}")
        
        if self.device_type == 'tpu':
            print(f"TPU Cores: {self.xm.xrt_world_size()}")
            print(f"Current Ordinal: {self.xm.get_ordinal()}")
            
        elif self.device_type == 'cuda':
            gpu_name = torch.cuda.get_device_name(self.device)
            gpu_memory = torch.cuda.get_device_properties(self.device).total_memory / 1e9
            print(f"GPU: {gpu_name}")
            print(f"GPU Memory: {gpu_memory:.1f} GB")
            print(f"GPU Count: {torch.cuda.device_count()}")
            
        # Memory info
        memory_info = self.get_memory_info()
        print(f"System Memory: {memory_info['system_used']:.1f}/{memory_info['system_total']:.1f} GB")
        
        # Optimization recommendations
        print(f"Optimal Batch Size: {self.get_optimal_batch_size()}")
        print(f"Optimal Workers: {self.get_optimal_workers()}")

# Convenience functions for backward compatibility
def get_device(prefer_tpu: bool = True) -> torch.device:
    """Get the best available device"""
    manager = DeviceManager(prefer_tpu=prefer_tpu, verbose=False)
    return manager.device

def get_device_manager(prefer_tpu: bool = True, verbose: bool = True) -> DeviceManager:
    """Get device manager instance"""
    return DeviceManager(prefer_tpu=prefer_tpu, verbose=verbose)

# TPU-specific utilities
def is_tpu_available() -> bool:
    """Check if TPU is available"""
    try:
        import torch_xla
        return True
    except ImportError:
        return False

def mark_step_if_tpu(device_manager: DeviceManager):
    """Mark step for TPU if using TPU device"""
    if device_manager.device_type == 'tpu' and device_manager.xm is not None:
        device_manager.xm.mark_step()
