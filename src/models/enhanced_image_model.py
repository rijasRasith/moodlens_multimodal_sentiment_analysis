"""
Enhanced Image Model with ResNet50 Architecture
=============================================

Author: Enhanced by AI Assistant
Description: Upgraded image encoder using ResNet50 instead of MobileNetV2
for better feature extraction and improved sentiment analysis performance.

Features:
- ResNet50 backbone with pretrained weights
- Better feature extraction capabilities
- Face-aware processing
- Configurable layer freezing
- Dropout and regularization
"""

import torch
import torch.nn as nn
import torchvision.models as models
from torchvision import transforms
import torch.nn.functional as F

class EnhancedImageModel(nn.Module):
    def __init__(self, num_classes, IMG_SHAPE=224, is_for_multimodal=False, 
                 dropout_rate=0.5, freeze_layers=True, face_aware=False):
        """
        Enhanced image model using ResNet50 backbone
        
        Args:
            num_classes: number of output classes
            IMG_SHAPE: input image size
            is_for_multimodal: whether this is part of multimodal model
            dropout_rate: dropout probability
            freeze_layers: whether to freeze early layers
            face_aware: whether to use face-aware processing
        """
        super(EnhancedImageModel, self).__init__()
        
        self.num_classes = num_classes
        self.IMG_SHAPE = IMG_SHAPE
        self.is_for_multimodal = is_for_multimodal
        self.face_aware = face_aware
        
        # Use ResNet50 as backbone (much better than MobileNetV2)
        self.backbone = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        
        # Freeze early layers for faster training and better transfer learning
        if freeze_layers:
            # Freeze conv1, bn1, and early residual blocks
            layers_to_freeze = [
                self.backbone.conv1,
                self.backbone.bn1,
                self.backbone.layer1,
                self.backbone.layer2
            ]
            
            for layer in layers_to_freeze:
                for param in layer.parameters():
                    param.requires_grad = False
            
            print("🔒 Frozen early ResNet50 layers for transfer learning")
        
        # Get the number of features from ResNet50 (2048 for ResNet50)
        self.backbone_features = self.backbone.fc.in_features
        
        # Remove the original fully connected layer
        self.backbone = nn.Sequential(*list(self.backbone.children())[:-1])
        
        # Enhanced feature processing
        self.feature_processor = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(self.backbone_features, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate / 2)
        )
        
        # Face-aware processing branch (optional)
        if self.face_aware:
            self.face_attention = nn.Sequential(
                nn.Linear(512, 256),
                nn.ReLU(inplace=True),
                nn.Linear(256, 512),
                nn.Sigmoid()
            )
        
        # Output layers (only for standalone model)
        if not self.is_for_multimodal:
            self.classifier = nn.Sequential(
                nn.Linear(512, 256),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout_rate / 2),
                nn.Linear(256, num_classes)
            )
            self.softmax = nn.Softmax(dim=1)
    
    def forward(self, x, has_face=None):
        """
        Forward pass with optional face awareness
        
        Args:
            x: input images
            has_face: tensor indicating which images have faces
            
        Returns:
            feature tensor or classification logits
        """
        batch_size = x.size(0)
        
        # Handle zero embeddings for no-face images in multimodal setting
        if self.is_for_multimodal and has_face is not None:
            # Create mask for images with faces and move to same device as x
            face_mask = has_face.float().view(batch_size, 1, 1, 1).to(x.device)
            x = x * face_mask  # Zero out images without faces
        
        # Extract features using ResNet50 backbone
        features = self.backbone(x)
        
        # Process features
        processed_features = self.feature_processor(features)
        
        # Apply face-aware attention if enabled
        if self.face_aware and has_face is not None:
            attention_weights = self.face_attention(processed_features)
            
            # Apply attention based on face presence
            face_attention = has_face.float().view(batch_size, 1).to(attention_weights.device).expand_as(attention_weights)
            attention_weights = attention_weights * face_attention + \
                              (1 - face_attention) * 0.5  # Neutral attention for no-face
            
            processed_features = processed_features * attention_weights
        
        # For multimodal: return feature vectors
        if self.is_for_multimodal:
            return processed_features
        
        # For standalone: return classification probabilities
        logits = self.classifier(processed_features)
        probabilities = self.softmax(logits)
        
        return probabilities
    
    def get_feature_dim(self):
        """Get the dimension of output features"""
        return 512

class ResNetImageEncoder(nn.Module):
    """
    Alternative ResNet-based image encoder with different architecture choices
    """
    def __init__(self, output_dim=512, resnet_variant='resnet50', pretrained=True):
        super(ResNetImageEncoder, self).__init__()
        
        # Choose ResNet variant
        if resnet_variant == 'resnet18':
            self.backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
            backbone_dim = 512
        elif resnet_variant == 'resnet34':
            self.backbone = models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None)
            backbone_dim = 512
        elif resnet_variant == 'resnet50':
            self.backbone = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
            backbone_dim = 2048
        elif resnet_variant == 'resnet101':
            self.backbone = models.resnet101(weights=models.ResNet101_Weights.IMAGENET1K_V2 if pretrained else None)
            backbone_dim = 2048
        else:
            raise ValueError(f"Unsupported ResNet variant: {resnet_variant}")
        
        # Remove classification layer
        self.backbone = nn.Sequential(*list(self.backbone.children())[:-1])
        
        # Add custom head
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(backbone_dim, output_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3)
        )
    
    def forward(self, x):
        features = self.backbone(x)
        return self.head(features)

def get_enhanced_image_transforms(img_size=224, augment=False):
    """
    Get enhanced image preprocessing transforms
    
    Args:
        img_size: target image size
        augment: whether to apply data augmentation
        
    Returns:
        transforms.Compose: image transforms
    """
    if augment:
        # Training transforms with augmentation
        return transforms.Compose([
            transforms.Resize((img_size + 32, img_size + 32)),
            transforms.RandomCrop((img_size, img_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(
                brightness=0.2,
                contrast=0.2,
                saturation=0.2,
                hue=0.1
            ),
            transforms.RandomAffine(
                degrees=0,
                translate=(0.1, 0.1),
                scale=(0.9, 1.1)
            ),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
            transforms.RandomErasing(p=0.1)  # Random erasing for regularization
        ])
    else:
        # Validation/test transforms
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

def create_image_model_variants(num_classes=3):
    """
    Create different variants of the enhanced image model for comparison
    
    Returns:
        dict: different model variants
    """
    models_dict = {
        'resnet50_standard': EnhancedImageModel(
            num_classes=num_classes,
            is_for_multimodal=False,
            face_aware=False
        ),
        'resnet50_face_aware': EnhancedImageModel(
            num_classes=num_classes,
            is_for_multimodal=False,
            face_aware=True
        ),
        'resnet50_multimodal': EnhancedImageModel(
            num_classes=num_classes,
            is_for_multimodal=True,
            face_aware=True
        ),
        'resnet18_lightweight': ResNetImageEncoder(
            output_dim=512,
            resnet_variant='resnet18'
        )
    }
    
    return models_dict

# Test function
def test_enhanced_image_model():
    """Test the enhanced image model"""
    print("🧪 Testing Enhanced Image Model...")
    
    # Create test input
    batch_size = 4
    test_images = torch.randn(batch_size, 3, 224, 224)
    test_faces = torch.tensor([True, False, True, False])
    
    # Test different model variants
    models = create_image_model_variants()
    
    for name, model in models.items():
        print(f"\n📊 Testing {name}:")
        model.eval()
        
        with torch.no_grad():
            if 'multimodal' in name:
                # Test multimodal version
                features = model(test_images, has_face=test_faces)
                print(f"   Feature shape: {features.shape}")
            else:
                # Test standalone version
                if hasattr(model, 'forward'):
                    if 'face_aware' in name:
                        outputs = model(test_images, has_face=test_faces)
                    else:
                        outputs = model(test_images)
                    print(f"   Output shape: {outputs.shape}")
                else:
                    # ResNet encoder
                    features = model(test_images)
                    print(f"   Feature shape: {features.shape}")
    
    print("\n✅ All model variants tested successfully!")

if __name__ == "__main__":
    test_enhanced_image_model()
