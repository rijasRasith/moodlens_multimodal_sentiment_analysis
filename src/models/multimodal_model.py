"""
Multimodal Model - Attention Fusion Architecture
===============================================

Author: Rasith Novfal S
Description: Core multimodal model that combines text and image features
using attention mechanisms for enhanced sentiment analysis.

Key Innovation: Multi-head attention fusion that dynamically weights
the importance of different modalities for each prediction.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class LightweightMultimodalModel(nn.Module):
    def __init__(self, text_model, image_model, num_classes):
        super(LightweightMultimodalModel, self).__init__()

        fused_representation_size = 512
        image_fused_representation_size = 512  
        text_fused_representation_size = 100   
        num_attention_heads = 4

        self.image_model = image_model
        self.text_model = text_model
        self.num_classes = num_classes

        # Attention mechanisms (same as original)
        self.image_attention = nn.MultiheadAttention(image_fused_representation_size, num_attention_heads)
        self.image_attention_Linear = nn.Linear(image_fused_representation_size, fused_representation_size)
        self.text_attention = nn.MultiheadAttention(text_fused_representation_size, num_attention_heads)
        self.text_attention_Linear = nn.Linear(text_fused_representation_size, fused_representation_size)
        
        # Fusion layer (combining 512 image + 100 text features)
        self.fusion_layer = nn.Linear(512 + 100, fused_representation_size)
        self.nonlinear_layer = nn.Linear(fused_representation_size, fused_representation_size)
        self.classification_layer = nn.Linear(fused_representation_size, num_classes)

    def forward(self, text_input_ids, text_attention_mask, image_inputs):
        # Extract features from both modalities
        image_features = self.image_model(image_inputs)
        text_features = self.text_model(text_input_ids, text_attention_mask)

        # Ensure proper dimensions for attention
        if len(image_features.shape) == 2:
            image_features = image_features.unsqueeze(1)  # [batch, 1, features]
        if len(text_features.shape) == 2:
            text_features = text_features.unsqueeze(1)    # [batch, 1, features]

        # Attention weights (same mechanism as original)
        image_attention_weights, _ = self.image_attention(
            image_features.transpose(0, 1), 
            image_features.transpose(0, 1), 
            image_features.transpose(0, 1)
        )
        text_attention_weights, _ = self.text_attention(
            text_features.transpose(0, 1), 
            text_features.transpose(0, 1), 
            text_features.transpose(0, 1)
        )

        # Transpose back and apply linear transformations
        image_attention_weights = image_attention_weights.transpose(0, 1).squeeze(1)
        text_attention_weights = text_attention_weights.transpose(0, 1).squeeze(1)
        
        image_attention_weights = self.image_attention_Linear(image_attention_weights)
        text_attention_weights = self.text_attention_Linear(text_attention_weights)

        # Softmax attention weights
        image_attention_weights = F.softmax(image_attention_weights, dim=1)
        text_attention_weights = F.softmax(text_attention_weights, dim=1)

        # Fusion representation of the modalities
        image_features_flat = image_features.squeeze(1) if len(image_features.shape) == 3 else image_features
        text_features_flat = text_features.squeeze(1) if len(text_features.shape) == 3 else text_features
        
        fused_features = torch.cat((image_features_flat, text_features_flat), dim=1)
        fused_features = self.fusion_layer(fused_features)
        fused_features = F.relu(self.nonlinear_layer(fused_features))

        # Weighted sum of fused features using attention weights
        weighted_features = image_attention_weights * fused_features + text_attention_weights * fused_features

        # Classification
        output = self.classification_layer(weighted_features)
        probabilities = F.softmax(output, dim=-1)

        return probabilities
