"""
Enhanced Multimodal Model with Advanced Fusion Mechanisms
========================================================

Author: Enhanced by AI Assistant
Description: Advanced multimodal architecture with gating mechanisms,
dynamic fusion, and face-aware processing for improved sentiment analysis.

Features:
- Multi-head attention fusion
- Gating mechanisms for modality control
- Face-aware processing
- Dynamic modality weighting
- Regularization and dropout
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class GatingMechanism(nn.Module):
    """
    Gating mechanism to dynamically control modality contributions
    """
    def __init__(self, text_dim, image_dim, hidden_dim=256):
        super(GatingMechanism, self).__init__()
        
        self.text_gate = nn.Sequential(
            nn.Linear(text_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )
        
        self.image_gate = nn.Sequential(
            nn.Linear(image_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )
        
        self.fusion_gate = nn.Sequential(
            nn.Linear(text_dim + image_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 2),
            nn.Softmax(dim=1)
        )
    
    def forward(self, text_features, image_features, has_face=None):
        """
        Apply gating to control modality contributions
        
        Args:
            text_features: text feature tensor
            image_features: image feature tensor
            has_face: tensor indicating face presence
            
        Returns:
            tuple: gated features and weights
        """
        # Individual modality gates
        text_gate = self.text_gate(text_features)
        image_gate = self.image_gate(image_features)
        
        # Apply face awareness to image gate
        if has_face is not None:
            face_mask = has_face.float().view(-1, 1).to(image_gate.device)
            image_gate = image_gate * face_mask + (1 - face_mask) * 0.1  # Low weight for no-face
        
        # Fusion gate for relative importance
        combined_features = torch.cat([text_features, image_features], dim=1)
        fusion_weights = self.fusion_gate(combined_features)
        
        # Apply gates
        gated_text = text_features * text_gate * fusion_weights[:, 0:1]
        gated_image = image_features * image_gate * fusion_weights[:, 1:2]
        
        return gated_text, gated_image, {
            'text_gate': text_gate,
            'image_gate': image_gate,
            'fusion_weights': fusion_weights
        }

class CrossModalAttention(nn.Module):
    """
    Cross-modal attention mechanism for text-image interaction
    """
    def __init__(self, text_dim, image_dim, num_heads=8, dropout=0.1):
        super(CrossModalAttention, self).__init__()
        
        self.num_heads = num_heads
        self.head_dim = max(text_dim, image_dim) // num_heads
        self.scale = math.sqrt(self.head_dim)
        
        # Project features to common dimension
        common_dim = self.head_dim * num_heads
        self.text_proj = nn.Linear(text_dim, common_dim)
        self.image_proj = nn.Linear(image_dim, common_dim)
        
        # Attention layers
        self.text_to_image_attn = nn.MultiheadAttention(
            embed_dim=common_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        self.image_to_text_attn = nn.MultiheadAttention(
            embed_dim=common_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        # Output projections
        self.text_out = nn.Linear(common_dim, text_dim)
        self.image_out = nn.Linear(common_dim, image_dim)
        
        self.dropout = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(common_dim)
        self.norm2 = nn.LayerNorm(common_dim)
    
    def forward(self, text_features, image_features):
        """
        Apply cross-modal attention
        
        Args:
            text_features: text feature tensor [batch, text_dim]
            image_features: image feature tensor [batch, image_dim]
            
        Returns:
            tuple: attended text and image features
        """
        batch_size = text_features.size(0)
        
        # Project to common dimension
        text_proj = self.text_proj(text_features).unsqueeze(1)  # [batch, 1, common_dim]
        image_proj = self.image_proj(image_features).unsqueeze(1)  # [batch, 1, common_dim]
        
        # Text attending to image
        text_attended, _ = self.text_to_image_attn(
            query=text_proj,
            key=image_proj,
            value=image_proj
        )
        text_attended = self.norm1(text_attended + text_proj)
        text_attended = self.dropout(text_attended).squeeze(1)
        
        # Image attending to text
        image_attended, _ = self.image_to_text_attn(
            query=image_proj,
            key=text_proj,
            value=text_proj
        )
        image_attended = self.norm2(image_attended + image_proj)
        image_attended = self.dropout(image_attended).squeeze(1)
        
        # Project back to original dimensions
        text_out = self.text_out(text_attended)
        image_out = self.image_out(image_attended)
        
        return text_out, image_out

class EnhancedMultimodalModel(nn.Module):
    """
    Enhanced multimodal model with advanced fusion mechanisms
    """
    def __init__(self, text_model, image_model, num_classes, 
                 use_gating=True, use_cross_attention=True, 
                 dropout_rate=0.3, fusion_dim=512):
        super(EnhancedMultimodalModel, self).__init__()
        
        self.text_model = text_model
        self.image_model = image_model
        self.num_classes = num_classes
        self.use_gating = use_gating
        self.use_cross_attention = use_cross_attention
        
        # Get feature dimensions
        self.text_dim = getattr(text_model, 'HIDDEN_SIZE', 100)  # DistilBERT output
        self.image_dim = getattr(image_model, 'get_feature_dim', lambda: 512)()
        
        # Cross-modal attention
        if use_cross_attention:
            self.cross_attention = CrossModalAttention(
                text_dim=self.text_dim,
                image_dim=self.image_dim,
                num_heads=8,
                dropout=dropout_rate
            )
        
        # Gating mechanism
        if use_gating:
            self.gating = GatingMechanism(
                text_dim=self.text_dim,
                image_dim=self.image_dim
            )
        
        # Fusion layers
        self.fusion_dim = fusion_dim
        self.text_projection = nn.Linear(self.text_dim, fusion_dim)
        self.image_projection = nn.Linear(self.image_dim, fusion_dim)
        
        # Enhanced fusion network
        self.fusion_network = nn.Sequential(
            nn.Linear(fusion_dim * 2, fusion_dim),
            nn.BatchNorm1d(fusion_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            
            nn.Linear(fusion_dim, fusion_dim // 2),
            nn.BatchNorm1d(fusion_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate / 2),
            
            nn.Linear(fusion_dim // 2, fusion_dim // 4),
            nn.ReLU(inplace=True)
        )
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim // 4, num_classes)
        )
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize model weights"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.BatchNorm1d):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)
    
    def forward(self, text_input_ids, text_attention_mask, images, has_face=None):
        """
        Enhanced forward pass with all fusion mechanisms
        
        Args:
            text_input_ids: tokenized text input
            text_attention_mask: text attention mask
            images: image tensor
            has_face: face presence indicator
            
        Returns:
            classification logits and attention weights
        """
        # Extract features from both modalities
        text_features = self.text_model(text_input_ids, text_attention_mask)
        
        if hasattr(self.image_model, 'forward'):
            # Enhanced image model with face awareness
            image_features = self.image_model(images, has_face=has_face)
        else:
            # Standard image model
            image_features = self.image_model(images)
        
        # Apply cross-modal attention
        if self.use_cross_attention:
            text_features, image_features = self.cross_attention(text_features, image_features)
        
        # Apply gating mechanism
        gating_info = {}
        if self.use_gating:
            text_features, image_features, gating_info = self.gating(
                text_features, image_features, has_face
            )
        
        # Project to common fusion dimension
        text_proj = self.text_projection(text_features)
        image_proj = self.image_projection(image_features)
        
        # Fusion
        fused_features = torch.cat([text_proj, image_proj], dim=1)
        fused_representation = self.fusion_network(fused_features)
        
        # Classification
        logits = self.classifier(fused_representation)
        
        # Return logits and attention information
        return {
            'logits': logits,
            'probabilities': F.softmax(logits, dim=1),
            'gating_info': gating_info,
            'text_features': text_features,
            'image_features': image_features,
            'fused_features': fused_representation
        }

class TwoStageMultimodalModel(nn.Module):
    """
    Two-stage training model: first text-only, then multimodal
    """
    def __init__(self, text_model, image_model, num_classes, stage='text_only'):
        super(TwoStageMultimodalModel, self).__init__()
        
        self.text_model = text_model
        self.image_model = image_model
        self.num_classes = num_classes
        self.stage = stage
        
        # Stage 1: Text-only classifier
        text_dim = getattr(text_model, 'HIDDEN_SIZE', 100)
        self.text_classifier = nn.Sequential(
            nn.Linear(text_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )
        
        # Stage 2: Full multimodal model
        self.multimodal_model = EnhancedMultimodalModel(
            text_model, image_model, num_classes
        )
    
    def forward(self, text_input_ids, text_attention_mask, images=None, has_face=None):
        """
        Forward pass based on current stage
        """
        if self.stage == 'text_only':
            # Stage 1: Text-only training
            text_features = self.text_model(text_input_ids, text_attention_mask)
            logits = self.text_classifier(text_features)
            return {'logits': logits, 'probabilities': F.softmax(logits, dim=1)}
        
        else:
            # Stage 2: Full multimodal training
            return self.multimodal_model(text_input_ids, text_attention_mask, images, has_face)
    
    def switch_to_multimodal(self):
        """Switch from text-only to multimodal stage"""
        self.stage = 'multimodal'
        print("🔄 Switched to multimodal training stage")

# Factory function for creating different model variants
def create_enhanced_multimodal_models(text_model, image_model, num_classes=3):
    """
    Create different variants of enhanced multimodal models
    
    Returns:
        dict: different model variants
    """
    models = {
        'basic_fusion': EnhancedMultimodalModel(
            text_model, image_model, num_classes,
            use_gating=False, use_cross_attention=False
        ),
        'with_gating': EnhancedMultimodalModel(
            text_model, image_model, num_classes,
            use_gating=True, use_cross_attention=False
        ),
        'with_attention': EnhancedMultimodalModel(
            text_model, image_model, num_classes,
            use_gating=False, use_cross_attention=True
        ),
        'full_enhanced': EnhancedMultimodalModel(
            text_model, image_model, num_classes,
            use_gating=True, use_cross_attention=True
        ),
        'two_stage': TwoStageMultimodalModel(
            text_model, image_model, num_classes
        )
    }
    
    return models

def test_enhanced_multimodal_model():
    """Test the enhanced multimodal model"""
    print("🧪 Testing Enhanced Multimodal Model...")
    
    # Mock models for testing
    class MockTextModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.HIDDEN_SIZE = 100
            self.linear = nn.Linear(128, 100)
        
        def forward(self, input_ids, attention_mask):
            return self.linear(input_ids.float().mean(dim=1))
    
    class MockImageModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(3*224*224, 512)
        
        def get_feature_dim(self):
            return 512
        
        def forward(self, images, has_face=None):
            return self.linear(images.view(images.size(0), -1))
    
    # Create test inputs
    batch_size = 4
    text_input_ids = torch.randint(0, 1000, (batch_size, 128))
    text_attention_mask = torch.ones(batch_size, 128)
    images = torch.randn(batch_size, 3, 224, 224)
    has_face = torch.tensor([True, False, True, False])
    
    # Test models
    text_model = MockTextModel()
    image_model = MockImageModel()
    
    models = create_enhanced_multimodal_models(text_model, image_model)
    
    for name, model in models.items():
        print(f"\n📊 Testing {name}:")
        model.eval()
        
        with torch.no_grad():
            if name == 'two_stage':
                # Test text-only stage
                output = model(text_input_ids, text_attention_mask)
                print(f"   Text-only output shape: {output['logits'].shape}")
                
                # Switch to multimodal
                model.switch_to_multimodal()
                output = model(text_input_ids, text_attention_mask, images, has_face)
                print(f"   Multimodal output shape: {output['logits'].shape}")
            else:
                output = model(text_input_ids, text_attention_mask, images, has_face)
                print(f"   Output shape: {output['logits'].shape}")
                if 'gating_info' in output:
                    print(f"   Gating weights available: {len(output['gating_info'])}")
    
    print("\n✅ All enhanced multimodal models tested successfully!")

if __name__ == "__main__":
    test_enhanced_multimodal_model()
