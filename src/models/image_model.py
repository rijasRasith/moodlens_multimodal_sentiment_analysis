"""
Image Model - MobileNetV2-based Image Encoder
==============================================

Author: Rasith Novfal S
Description: Lightweight image encoder using pre-trained MobileNetV2
for multimodal sentiment analysis.
"""

import torch
import torch.nn as nn
import torchvision.models as models
from torchvision import transforms

class LightweightImageModel(nn.Module):
    def __init__(self, num_classes, IMG_SHAPE=224, is_for_multimodal=False):
        super(LightweightImageModel, self).__init__()
        
        self.NUM_CLASSES = num_classes
        self.IMG_SHAPE = IMG_SHAPE
        self.is_for_multimodal = is_for_multimodal
        
        # Use pre-trained MobileNetV2 as backbone
        self.backbone = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
        
        # Freeze early layers for faster training
        for i, param in enumerate(self.backbone.parameters()):
            if i < 100:  # Freeze first 100 parameters
                param.requires_grad = False
        
        # Replace classifier
        self.backbone.classifier = nn.Identity()  # Remove original classifier
        
        # Custom classifier layers
        self.feature_extractor = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
        )
        
        # Get the output features from MobileNet (1280 for mobilenet_v2)
        self.fc1 = nn.Linear(1280, 512)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.5)
        
        if not self.is_for_multimodal:
            self.fc2 = nn.Linear(512, num_classes)
            self.softmax = nn.Softmax(dim=1)

    def forward(self, x):
        # Extract features using MobileNet backbone
        features = self.backbone.features(x)
        
        # Global average pooling and flatten
        features = self.feature_extractor(features)
        
        # Custom layers
        x = self.fc1(features)
        x = self.relu(x)
        x = self.dropout(x)
        
        if not self.is_for_multimodal:
            x = self.fc2(x)
            x = self.softmax(x)
        
        return x

def get_image_transforms(img_size=224):
    """Get standard image preprocessing transforms"""
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
