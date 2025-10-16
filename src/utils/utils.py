"""
General utility functions for multimodal sentiment analysis
===========================================================

Common utility functions used across the project for:
- Text processing and cleaning
- Image transformations and preprocessing  
- File I/O operations
- Data validation and formatting
"""

import os
import re
import string
import pickle
from typing import Dict, List, Tuple, Optional, Any
import numpy as np
from PIL import Image
import torch

def clean_text(text: str) -> str:
    """
    Clean and normalize text data
    
    Args:
        text: Raw text string
        
    Returns:
        Cleaned text string
    """
    if not isinstance(text, str):
        return ""
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text.strip())
    
    # Remove special characters but keep basic punctuation
    text = re.sub(r'[^\w\s.,!?-]', '', text)
    
    return text

def validate_image_path(image_path: str) -> bool:
    """
    Validate if image path exists and has valid extension
    
    Args:
        image_path: Path to image file
        
    Returns:
        True if valid image path, False otherwise
    """
    if not os.path.exists(image_path):
        return False
    
    valid_extensions = {'.jpg', '.jpeg', '.png', '.gif', '.bmp'}
    _, ext = os.path.splitext(image_path.lower())
    
    return ext in valid_extensions

def load_pickle_file(file_path: str) -> Any:
    """
    Safely load pickle file
    
    Args:
        file_path: Path to pickle file
        
    Returns:
        Loaded pickle data or None if failed
    """
    try:
        with open(file_path, 'rb') as f:
            return pickle.load(f)
    except Exception as e:
        print(f"Error loading pickle file {file_path}: {e}")
        return None

def save_pickle_file(data: Any, file_path: str) -> bool:
    """
    Safely save data to pickle file
    
    Args:
        data: Data to save
        file_path: Output file path
        
    Returns:
        True if successful, False otherwise
    """
    try:
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        with open(file_path, 'wb') as f:
            pickle.dump(data, f)
        return True
    except Exception as e:
        print(f"Error saving pickle file {file_path}: {e}")
        return False

def ensure_dir(directory: str) -> None:
    """
    Create directory if it doesn't exist
    
    Args:
        directory: Directory path to create
    """
    os.makedirs(directory, exist_ok=True)

def count_parameters(model: torch.nn.Module) -> Tuple[int, int]:
    """
    Count model parameters
    
    Args:
        model: PyTorch model
        
    Returns:
        Tuple of (total_params, trainable_params)
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    return total_params, trainable_params

def format_model_size(num_params: int) -> str:
    """
    Format model parameter count in human readable format
    
    Args:
        num_params: Number of parameters
        
    Returns:
        Formatted string (e.g., "1.2M", "345K")
    """
    if num_params >= 1_000_000:
        return f"{num_params / 1_000_000:.1f}M"
    elif num_params >= 1_000:
        return f"{num_params / 1_000:.1f}K"
    else:
        return str(num_params)

def get_model_memory_usage(model: torch.nn.Module) -> float:
    """
    Calculate approximate model memory usage in MB
    
    Args:
        model: PyTorch model
        
    Returns:
        Memory usage in MB
    """
    total_params, _ = count_parameters(model)
    # Assume 4 bytes per parameter (float32)
    memory_mb = (total_params * 4) / (1024 * 1024)
    return memory_mb

def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    """
    Safely divide two numbers, avoiding division by zero
    
    Args:
        numerator: Numerator value
        denominator: Denominator value  
        default: Default value if division by zero
        
    Returns:
        Division result or default value
    """
    return numerator / denominator if denominator != 0 else default

def truncate_text(text: str, max_length: int = 100, suffix: str = "...") -> str:
    """
    Truncate text to maximum length
    
    Args:
        text: Input text
        max_length: Maximum length
        suffix: Suffix to add if truncated
        
    Returns:
        Truncated text
    """
    if len(text) <= max_length:
        return text
    
    return text[:max_length - len(suffix)] + suffix

def load_emoji_dict(dict_path: str = None) -> Dict[str, str]:
    """
    Load emoji dictionary for text processing
    
    Args:
        dict_path: Path to emoji dictionary pickle file
        
    Returns:
        Emoji dictionary mapping
    """
    if dict_path is None:
        # Use default path
        current_dir = os.path.dirname(__file__)
        dict_path = os.path.join(current_dir, 'Emoji_Dict.p')
    
    emoji_dict = load_pickle_file(dict_path)
    return emoji_dict if emoji_dict is not None else {}

# Common constants
SUPPORTED_IMAGE_FORMATS = ['.jpg', '.jpeg', '.png', '.gif', '.bmp', '.tiff']
DEFAULT_IMAGE_SIZE = (224, 224)
MAX_TEXT_LENGTH = 512

# Export commonly used functions
__all__ = [
    'clean_text',
    'validate_image_path', 
    'load_pickle_file',
    'save_pickle_file',
    'ensure_dir',
    'count_parameters',
    'format_model_size',
    'get_model_memory_usage',
    'safe_divide',
    'truncate_text',
    'load_emoji_dict',
    'SUPPORTED_IMAGE_FORMATS',
    'DEFAULT_IMAGE_SIZE',
    'MAX_TEXT_LENGTH'
]
