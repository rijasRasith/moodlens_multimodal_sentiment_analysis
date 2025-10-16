"""
Google Drive Mount Helper
=========================

Helper script to mount Google Drive in Colab and verify the setup.
Run this before training to ensure persistent storage works.
"""

def mount_google_drive():
    """Mount Google Drive in Colab environment"""
    try:
        import google.colab
        from google.colab import drive
        
        print("🔗 Mounting Google Drive...")
        drive.mount('/content/drive')
        print("✅ Google Drive mounted successfully!")
        
        # Verify mount point exists
        import os
        if os.path.exists('/content/drive/MyDrive'):
            print("✅ MyDrive accessible")
        else:
            print("❌ MyDrive not accessible")
            return False
            
        # Create the output directory if it doesn't exist
        output_dir = '/content/drive/MyDrive/celeba_training_output'
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(f'{output_dir}/models', exist_ok=True)
        os.makedirs(f'{output_dir}/results', exist_ok=True)
        os.makedirs(f'{output_dir}/logs', exist_ok=True)
        
        print(f"📁 Created output directories in: {output_dir}")
        print("🚀 Ready for training with persistent storage!")
        return True
        
    except ImportError:
        print("❌ Not running in Google Colab - no need to mount drive")
        return False
    except Exception as e:
        print(f"❌ Error mounting drive: {e}")
        return False

def check_storage_setup():
    """Check if storage setup is ready for training"""
    try:
        import google.colab
        print("🔍 Checking Google Colab storage setup...")
        
        import os
        
        # Check if drive is mounted
        if not os.path.exists('/content/drive/MyDrive'):
            print("❌ Google Drive not mounted!")
            print("💡 Run: mount_google_drive() first")
            return False
            
        # Check available space
        import shutil
        total, used, free = shutil.disk_usage('/content/drive/MyDrive')
        free_gb = free // (1024**3)
        
        print(f"💾 Google Drive free space: {free_gb} GB")
        
        if free_gb < 1:
            print("⚠️ Warning: Less than 1GB free space available")
        else:
            print("✅ Sufficient storage space available")
            
        # Check if output directory exists
        output_dir = '/content/drive/MyDrive/celeba_training_output'
        if os.path.exists(output_dir):
            print(f"✅ Output directory exists: {output_dir}")
        else:
            print(f"📁 Creating output directory: {output_dir}")
            os.makedirs(output_dir, exist_ok=True)
            
        print("🚀 Storage setup ready for training!")
        return True
        
    except ImportError:
        print("💻 Running locally - using local storage")
        return True
    except Exception as e:
        print(f"❌ Storage check failed: {e}")
        return False

if __name__ == "__main__":
    print("Google Drive Helper for CelebA Training")
    print("="*50)
    
    # First mount the drive
    mount_success = mount_google_drive()
    
    if mount_success:
        # Then check the setup
        check_storage_setup()
        
        print("\n🎯 Next steps:")
        print("1. Run: !python train_celeba_colab.py")
        print("2. Results will be saved to Google Drive permanently")
        print("3. Access results anytime at: /content/drive/MyDrive/celeba_training_output")
    else:
        print("\n💡 If running locally, no setup needed!")
        print("Results will be saved to: ./celeba_training_output")
