"""
Image Dataset Generator
=======================

Author: Rasith Novfal S
Description: Dataset generator for image-only sentiment analysis.
Used for training image-only models and comparison with multimodal approach.
"""

import pandas as pd
import torch
from torch.utils.data import Dataset
from PIL import Image
import os
import torchvision.transforms as transforms

class ImageOnlyDataset(Dataset):
    def __init__(self, flickr_path, max_samples=1000, image_size=224):
        """
        Image-only dataset for sentiment analysis
        
        Args:
            flickr_path: path to flickr8k folder containing images/ and captions.txt
            max_samples: maximum number of samples to use
            image_size: size to resize images
        """
        
        self.flickr_path = flickr_path
        self.image_size = image_size
        
        # Load Flickr8k captions for image file names
        captions_file = os.path.join(flickr_path, 'captions.txt')
        self.df = pd.read_csv(captions_file)
        
        # Take only first caption per image and limit samples
        self.df = self.df.groupby('image').first().reset_index()
        if max_samples and len(self.df) > max_samples:
            self.df = self.df.sample(n=max_samples, random_state=42).reset_index(drop=True)
        
        # Generate synthetic sentiment labels based on keywords
        self.df['sentiment'] = self.df['caption'].apply(self._assign_sentiment)
        
        # Image transforms
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        print(f"✅ Image-only dataset loaded: {len(self.df)} samples")
        print(f"Sentiment distribution: {self.df['sentiment'].value_counts().to_dict()}")
    
    def _assign_sentiment(self, caption):
        """
        Assign sentiment based on keywords in caption
        Note: We use caption text to assign labels, but only use images for training
        """
        caption_lower = caption.lower()
        
        # Positive keywords
        positive_words = ['happy', 'smile', 'smiling', 'joy', 'fun', 'play', 'playing', 
                         'beautiful', 'sunny', 'bright', 'colorful', 'laughing', 'jumping',
                         'running', 'children', 'child', 'dog', 'dogs', 'playing']
        
        # Negative keywords  
        negative_words = ['sad', 'crying', 'dark', 'alone', 'empty', 'broken', 'dirty',
                         'old', 'abandoned', 'fight', 'fighting', 'angry', 'storm']
        
        # Count positive and negative words
        pos_count = sum(1 for word in positive_words if word in caption_lower)
        neg_count = sum(1 for word in negative_words if word in caption_lower)
        
        if pos_count > neg_count:
            return 2  # positive
        elif neg_count > pos_count:
            return 0  # negative
        else:
            return 1  # neutral
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        
        # Load image only
        image_path = os.path.join(self.flickr_path, 'images', row['image'])
        try:
            image = Image.open(image_path).convert('RGB')
            image = self.transform(image)
        except Exception as e:
            print(f"Error loading image {image_path}: {e}")
            # Return a blank image if loading fails
            image = torch.zeros(3, self.image_size, self.image_size)
        
        # Get label
        label = torch.tensor(row['sentiment'], dtype=torch.long)
        
        return {
            'image': image,
            'label': label,
            'image_name': row['image']  # For debugging/visualization
        }

def create_image_dataloaders(flickr_path, batch_size=16, test_split=0.2, max_samples=1000):
    """
    Create train and test dataloaders for image-only training
    """
    from torch.utils.data import DataLoader, random_split
    
    # Create full dataset
    dataset = ImageOnlyDataset(flickr_path, max_samples=max_samples)
    
    # Split into train/test
    total_size = len(dataset)
    test_size = int(total_size * test_split)
    train_size = total_size - test_size
    
    train_dataset, test_dataset = random_split(
        dataset, 
        [train_size, test_size],
        generator=torch.Generator().manual_seed(42)
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        num_workers=0
    )
    
    test_loader = DataLoader(
        test_dataset, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=0
    )
    
    return train_loader, test_loader, dataset
