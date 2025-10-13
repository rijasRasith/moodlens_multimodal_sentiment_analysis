"""
Training Progress Monitor
========================

Simple script to monitor the enhanced training progress
"""

import os
import json
import time

def monitor_progress():
    """Monitor training progress"""
    
    print("🔍 Enhanced Training Progress Monitor")
    print("=" * 50)
    
    stages = [
        ("Face Detection", "data/flickr8k/face_detection_results.json"),
        ("Dataset Creation", "data/flickr8k/face_dataset.csv"), 
        ("Text Training", "enhanced_training_output/models/text_baseline_best.pth"),
        ("Multimodal Training", "enhanced_training_output/models/full_enhanced_best.pth"),
        ("Final Results", "enhanced_training_output/results/training_results.json")
    ]
    
    while True:
        os.system('cls' if os.name == 'nt' else 'clear')
        
        print("🚀 Enhanced Training Progress Monitor")
        print("=" * 50)
        print(f"⏰ {time.strftime('%Y-%m-%d %H:%M:%S')}")
        print()
        
        all_complete = True
        
        for stage, file_path in stages:
            if os.path.exists(file_path):
                print(f"✅ {stage}")
                
                # Show additional details for face detection
                if "face_detection_results.json" in file_path:
                    try:
                        with open(file_path, 'r') as f:
                            data = json.load(f)
                            stats = data['statistics']
                            print(f"   📊 Processed: {stats['total_processed']}")
                            print(f"   👤 Faces: {stats['faces_detected']} ({stats['face_detection_rate']:.1%})")
                    except:
                        pass
                        
            else:
                print(f"⏳ {stage}")
                all_complete = False
        
        print()
        
        # Check if training directory exists
        if os.path.exists("enhanced_training_output"):
            print("📁 Training output directory exists")
            
            # List model files
            models_dir = "enhanced_training_output/models"
            if os.path.exists(models_dir):
                model_files = [f for f in os.listdir(models_dir) if f.endswith('.pth')]
                if model_files:
                    print(f"🤖 Saved models: {len(model_files)}")
                    for model in model_files[:3]:  # Show first 3
                        print(f"   - {model}")
                    if len(model_files) > 3:
                        print(f"   ... and {len(model_files) - 3} more")
        
        if all_complete:
            print("\n🎉 TRAINING COMPLETE!")
            
            # Show final results
            try:
                with open("enhanced_training_output/results/training_results.json", 'r') as f:
                    results = json.load(f)
                    best_model = results.get('best_model', {})
                    print(f"🏆 Best Model: {best_model.get('name', 'Unknown')}")
                    print(f"📊 Best F1-Score: {best_model.get('f1_score', 'Unknown'):.4f}")
            except:
                pass
            break
        else:
            print("\n⏳ Training in progress... (Press Ctrl+C to stop monitoring)")
        
        try:
            time.sleep(10)  # Update every 10 seconds
        except KeyboardInterrupt:
            print("\n\n👋 Monitoring stopped by user")
            break

if __name__ == "__main__":
    monitor_progress()
