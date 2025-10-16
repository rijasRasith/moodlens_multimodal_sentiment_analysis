"""
Google Colab Setup Script for CelebA Training
=============================================

This script handles the dependency installation issues by:
1. Using Colab's pre-installed packages where possible
2. Installing only essential additional packages
3. Avoiding version conflicts with Google Cloud packages
"""

import subprocess
import sys
import os

def install_package(package):
    """Install a package safely"""
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", package])
        print(f"✅ Successfully installed {package}")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to install {package}: {e}")
        return False

def check_colab_environment():
    """Check if running in Google Colab"""
    try:
        import google.colab
        print("✅ Running in Google Colab")
        return True
    except ImportError:
        print("⚠️ Not running in Google Colab")
        return False

def setup_colab_dependencies():
    """Setup dependencies for Colab environment"""
    
    print("🚀 Setting up CelebA Training Dependencies for Google Colab")
    print("=" * 60)
    
    # Check environment
    is_colab = check_colab_environment()
    
    # Essential packages that don't conflict
    essential_packages = [
        "transformers>=4.20.0",
        "psutil>=5.9.0", 
        "albumentations>=1.3.0",
        "tensorboard>=2.10.0",
        "ipywidgets>=7.6.0"
    ]
    
    print("\n📦 Installing essential packages...")
    for package in essential_packages:
        install_package(package)
    
    # TPU-specific setup
    if is_colab:
        print("\n🔧 Checking TPU environment...")
        try:
            import torch_xla
            print("✅ torch_xla already available (TPU runtime)")
        except ImportError:
            print("⚠️ torch_xla not available - make sure you're using TPU runtime")
    
    print("\n🎯 Checking core packages...")
    
    # Check essential imports
    try:
        import torch
        import torchvision  
        import numpy
        import pandas
        import matplotlib
        import sklearn
        import cv2  # opencv
        print("✅ All core packages available")
    except ImportError as e:
        print(f"❌ Missing core package: {e}")
    
    print("\n✅ Colab setup completed!")
    print("📋 Next steps:")
    print("   1. Upload CelebA images to /content/img_align_celeba/")
    print("   2. Run: python train_celeba_colab.py")

def restart_runtime_warning():
    """Display runtime restart warning"""
    print("\n" + "="*60)
    print("⚠️  IMPORTANT: RESTART RUNTIME")
    print("="*60)
    print("Due to package version changes, you need to:")
    print("1. Go to Runtime → Restart Runtime")
    print("2. Re-run this setup script")
    print("3. Then run your training script")
    print("="*60)

if __name__ == "__main__":
    setup_colab_dependencies()
    restart_runtime_warning()
