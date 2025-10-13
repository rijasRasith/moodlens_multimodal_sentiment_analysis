"""
Installation Test Script
========================

Quick test to verify all components are working correctly
"""

import torch
import sys
import os

def test_dependencies():
    """Test all major dependencies"""
    print("🧪 Testing Dependencies...")
    
    try:
        import torch
        import torchvision
        import transformers
        import cv2
        import numpy as np
        import pandas as pd
        import matplotlib.pyplot as plt
        import seaborn as sns
        import sklearn
        print("✅ All basic dependencies imported successfully!")
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return False
    
    return True

def test_face_detection():
    """Test face detection functionality"""
    print("\n🔍 Testing Face Detection...")
    
    try:
        from src.preprocessing.face_detection import FaceDetectionPreprocessor
        
        # Initialize preprocessor
        preprocessor = FaceDetectionPreprocessor(confidence_threshold=0.7)
        print("✅ Face detection preprocessor initialized!")
        return True
        
    except Exception as e:
        print(f"❌ Face detection error: {e}")
        return False

def test_models():
    """Test model imports"""
    print("\n🤖 Testing Model Imports...")
    
    try:
        from src.models.text_model import LightweightTextModel
        from src.models.enhanced_image_model import EnhancedImageModel
        from src.models.enhanced_multimodal_model import EnhancedMultimodalModel
        
        # Create test models
        text_model = LightweightTextModel(num_classes=3, is_for_multimodal=True)
        image_model = EnhancedImageModel(num_classes=3, is_for_multimodal=True)
        multimodal_model = EnhancedMultimodalModel(text_model, image_model, num_classes=3)
        
        print("✅ All enhanced models imported and created successfully!")
        return True
        
    except Exception as e:
        print(f"❌ Model import error: {e}")
        return False

def test_dataset():
    """Test dataset functionality"""
    print("\n📊 Testing Dataset Functionality...")
    
    try:
        from src.dataset_generators.enhanced_multimodal_dataset import EnhancedMultimodalDataset
        print("✅ Enhanced dataset class imported successfully!")
        return True
        
    except Exception as e:
        print(f"❌ Dataset import error: {e}")
        return False

def test_evaluation():
    """Test evaluation system"""
    print("\n📈 Testing Evaluation System...")
    
    try:
        from src.evaluation.comprehensive_evaluation import ComprehensiveEvaluator
        evaluator = ComprehensiveEvaluator()
        print("✅ Comprehensive evaluator created successfully!")
        return True
        
    except Exception as e:
        print(f"❌ Evaluation system error: {e}")
        return False

def main():
    """Run all tests"""
    print("🚀 ENHANCED MULTIMODAL SENTIMENT ANALYSIS - INSTALLATION TEST")
    print("=" * 70)
    
    tests = [
        ("Dependencies", test_dependencies),
        ("Face Detection", test_face_detection),
        ("Models", test_models),
        ("Dataset", test_dataset),
        ("Evaluation", test_evaluation)
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        try:
            if test_func():
                passed += 1
        except Exception as e:
            print(f"❌ {test_name} test failed with exception: {e}")
    
    print("\n" + "=" * 70)
    print(f"📊 TEST RESULTS: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 ALL TESTS PASSED! Installation is complete and working.")
        print("\n🚀 You can now run the enhanced training pipeline:")
        print("   python enhanced_train.py")
    else:
        print(f"⚠️ {total - passed} tests failed. Please check the errors above.")
    
    print("\n📚 For detailed usage instructions, see: ENHANCED_USAGE_GUIDE.md")
    
    return passed == total

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
