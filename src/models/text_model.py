"""
Text Model - DistilBERT-based Text Encoder
==========================================

Author: Rasith Novfal S
Description: Lightweight text encoder using pre-trained DistilBERT
for multimodal sentiment analysis.
"""

import torch
from torch import nn
from transformers import DistilBertModel, DistilBertTokenizer
import os

class LightweightTextModel(nn.Module):
    def __init__(self, num_classes, is_for_multimodal=False):
        super(LightweightTextModel, self).__init__()
        
        self.is_for_multimodal = is_for_multimodal
        self.HIDDEN_SIZE = 100  # DistilBERT output size is 768, we reduce to 100
        
        # Initialize DistilBERT
        self.bert = DistilBertModel.from_pretrained('distilbert-base-uncased')
        self.tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
        
        # Freeze BERT parameters for faster training
        for param in self.bert.parameters():
            param.requires_grad = False
            
        # Add projection layer to reduce dimensionality
        self.projection = nn.Linear(768, self.HIDDEN_SIZE)
        self.dropout = nn.Dropout(0.5)
        
        if not self.is_for_multimodal:
            self.fc = nn.Linear(self.HIDDEN_SIZE, num_classes)
            self.softmax = nn.Softmax(dim=1)

    def forward(self, input_ids, attention_mask=None):
        # Get BERT embeddings
        with torch.no_grad():
            outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        
        # Use [CLS] token representation
        cls_output = outputs.last_hidden_state[:, 0, :]  # [CLS] token
        
        # Project to lower dimension
        projected = self.projection(cls_output)
        projected = self.dropout(projected)
        
        if self.is_for_multimodal:
            return projected
        
        logits = self.fc(projected)
        logits = self.softmax(logits)
        return logits
    
    def encode_text(self, text_list, max_length=128):
        """Helper function to encode text for input"""
        if isinstance(text_list, str):
            text_list = [text_list]
            
        encoded = self.tokenizer(
            text_list,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors='pt'
        )
        return encoded['input_ids'], encoded['attention_mask']
