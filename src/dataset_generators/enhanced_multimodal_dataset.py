"""
Enhanced Multimodal Dataset with Face Detection Integration
==========================================================

Author: Enhanced by AI Assistant
Description: Advanced dataset generator that handles face-filtered data,
text preprocessing, and balanced sampling for improved sentiment analysis.

Features:
- Face-aware data loading
- Text preprocessing and cleaning
- Balanced sampling
- Zero embedding for non-face images
- Data augmentation support
"""

import pandas as pd
import torch
from torch.utils.data import Dataset, WeightedRandomSampler
from PIL import Image
import os
import numpy as np
import random
import re
import json
from transformers import DistilBertTokenizer
import torchvision.transforms as transforms
from collections import Counter

class EnhancedMultimodalDataset(Dataset):
    def __init__(self, dataset_path, mode='multimodal', max_samples=None, 
                 image_size=224, max_text_length=128, use_face_filtering=False,
                 text_augmentation=True, balance_classes=True, colab_mode=True):
        """
        Enhanced multimodal dataset with CelebA integration
        
        Args:
            dataset_path: path to dataset folder (celeba)
            mode: 'multimodal', 'text_only', 'face_only'
            max_samples: maximum number of samples to use
            image_size: size to resize images
            max_text_length: maximum text sequence length
            use_face_filtering: whether to use face detection results (disabled for CelebA)
            text_augmentation: whether to apply text cleaning/augmentation
            balance_classes: whether to balance sentiment classes
            colab_mode: whether running in Google Colab (affects image path)
        """
        
        self.dataset_path = dataset_path
        self.colab_mode = colab_mode
        self.mode = mode
        self.image_size = image_size
        self.max_text_length = max_text_length
        self.use_face_filtering = use_face_filtering
        self.text_augmentation = text_augmentation
        self.balance_classes = balance_classes
        
        # Load CelebA dataset
        self.df = self._load_celeba_dataset()
        
        # Apply text preprocessing
        if self.text_augmentation:
            self.df['caption'] = self.df['caption'].apply(self._clean_text)
        
        # Generate synthetic sentiment labels FIRST (before sampling)
        self.df['sentiment'] = self.df['caption'].apply(self._assign_enhanced_sentiment)
        
        # Limit samples if specified
        if max_samples and len(self.df) > max_samples:
            if self.balance_classes:
                # Balanced sampling
                self.df = self._balanced_sample(max_samples)
            else:
                self.df = self.df.sample(n=max_samples, random_state=42).reset_index(drop=True)
        
        # Create class weights for balanced training
        self.class_weights = self._compute_class_weights()
        
        # Setup transforms
        self._setup_transforms()
        
        # Initialize tokenizer
        self.tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
        
        print(f"✅ Enhanced dataset loaded: {len(self.df)} samples")
        print(f"📊 Mode: {mode}, Face filtering: {use_face_filtering}")
        print(f"📈 Sentiment distribution: {dict(self.df['sentiment'].value_counts())}")
        if self.use_face_filtering and 'has_face' in self.df.columns:
            print(f"👤 Face samples: {self.df['has_face'].sum()}, No-face: {(~self.df['has_face']).sum()}")
    
    def _load_celeba_dataset(self):
        """Load CelebA dataset from captions file"""
        
        # Load CelebA captions
        captions_file = os.path.join(self.dataset_path, 'celeba_captions.txt')
        if not os.path.exists(captions_file):
            raise FileNotFoundError(f"CelebA captions file not found: {captions_file}")
        
        print(f"📂 Loading CelebA dataset from {captions_file}")
        df = pd.read_csv(captions_file)
        
        # CelebA images all have faces, so set has_face=True for all
        df['has_face'] = True
        df['face_confidence'] = 1.0  # High confidence since all CelebA images contain faces
        
        print(f"✅ Loaded {len(df)} CelebA image-caption pairs")
        return df
    
    def _clean_text(self, text):
        """Enhanced text preprocessing and cleaning"""
        if not isinstance(text, str):
            return ""
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove extra whitespace
        text = ' '.join(text.split())
        
        # Fix common typos and expand contractions
        replacements = {
            "n't": " not",
            "'re": " are",
            "'ve": " have",
            "'ll": " will",
            "'d": " would",
            "'m": " am",
            "can't": "cannot",
            "won't": "will not",
            "let's": "let us"
        }
        
        for old, new in replacements.items():
            text = text.replace(old, new)
        
        # Remove excessive punctuation while preserving meaning
        text = re.sub(r'[!]{2,}', '!', text)
        text = re.sub(r'[?]{2,}', '?', text)
        text = re.sub(r'[.]{2,}', '.', text)
        
        # Remove special characters but keep emotionally relevant punctuation
        text = re.sub(r'[^\w\s!?.,;:-]', ' ', text)
        
        # Remove extra spaces
        text = ' '.join(text.split())
        
        return text.strip()
    
    def _assign_enhanced_sentiment(self, caption):
        """Enhanced sentiment assignment with more sophisticated rules"""
        caption_lower = caption.lower()
        
        # CelebA-focused keyword lists for face-centric sentiment analysis
        positive_words = [
            'smile', 'smiling', 'happy', 'cheerful', 'laughing', 'laugh', 'grinning',
            'beautiful', 'pretty', 'attractive', 'gorgeous', 'stunning', 'lovely',
            'bright', 'radiant', 'glowing', 'vibrant', 'charming', 'elegant',
            'joyful', 'pleased', 'delighted', 'content', 'excited', 'enthusiastic',
            'confident', 'glamorous', 'stylish', 'fashionable', 'chic'
        ]
        
        negative_words = [
            'frowning', 'sad', 'angry', 'upset', 'worried', 'concerned', 'serious',
            'stern', 'tired', 'exhausted', 'stressed', 'tense', 'anxious',
            'disappointed', 'unhappy', 'gloomy', 'somber', 'melancholy',
            'frustrated', 'annoyed', 'irritated', 'bothered', 'troubled',
            'weary', 'fatigued', 'drained', 'sullen', 'moody'
        ]
        
        # Neutral/descriptive words for CelebA attributes
        neutral_indicators = [
            'wearing', 'holding', 'looking', 'posing', 'facing', 'staring',
            'young', 'old', 'male', 'female', 'man', 'woman', 'person', 'actor',
            'black', 'white', 'brown', 'blonde', 'red', 'hair', 'eyes',
            'jacket', 'dress', 'shirt', 'glasses', 'hat', 'makeup',
            'camera', 'picture', 'photo', 'portrait', 'closeup', 'headshot'
        ]
        
        # Count occurrences with weighted scoring
        pos_score = 0
        neg_score = 0
        neutral_score = 0
        
        words = caption_lower.split()
        
        for word in words:
            if word in positive_words:
                pos_score += 1
            elif word in negative_words:
                neg_score += 1
            elif word in neutral_indicators:
                neutral_score += 0.5
        
        # Consider sentence structure
        if '!' in caption:
            pos_score += 0.5  # Exclamation often indicates excitement
        
        # Decision logic
        if pos_score > neg_score and pos_score > 0.5:
            return 2  # positive
        elif neg_score > pos_score and neg_score > 0.5:
            return 0  # negative
        else:
            return 1  # neutral
    
    def _balanced_sample(self, max_samples):
        """Create balanced sample across sentiment classes"""
        sentiment_counts = self.df['sentiment'].value_counts()
        min_count = min(sentiment_counts.values)
        samples_per_class = min(min_count, max_samples // 3)
        
        balanced_samples = []
        for sentiment in [0, 1, 2]:
            class_samples = self.df[self.df['sentiment'] == sentiment].sample(
                n=min(samples_per_class, len(self.df[self.df['sentiment'] == sentiment])),
                random_state=42
            )
            balanced_samples.append(class_samples)
        
        return pd.concat(balanced_samples, ignore_index=True)
    
    def _compute_class_weights(self):
        """Compute class weights for balanced training"""
        sentiment_counts = self.df['sentiment'].value_counts().sort_index()
        total_samples = len(self.df)
        
        weights = {}
        for sentiment, count in sentiment_counts.items():
            weights[sentiment] = total_samples / (len(sentiment_counts) * count)
        
        return weights
    
    def _setup_transforms(self):
        """Setup image transforms with augmentation"""
        # Base transforms
        base_transforms = [
            transforms.Resize((self.image_size, self.image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ]
        
        # Augmentation transforms (for training)
        augment_transforms = [
            transforms.Resize((self.image_size + 32, self.image_size + 32)),
            transforms.RandomCrop((self.image_size, self.image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ]
        
        self.base_transform = transforms.Compose(base_transforms)
        self.augment_transform = transforms.Compose(augment_transforms)
    
    def get_class_weights_tensor(self):
        """Get class weights as torch tensor for loss function"""
        weights = [self.class_weights[i] for i in range(3)]
        return torch.FloatTensor(weights)
    
    def get_sample_weights(self):
        """Get sample weights for WeightedRandomSampler"""
        sample_weights = []
        for _, row in self.df.iterrows():
            sample_weights.append(self.class_weights[row['sentiment']])
        return torch.FloatTensor(sample_weights)
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        
        # Load and process image - handle both local and Colab paths
        if self.colab_mode:
            # In Colab, images are at /content/img_align_celeba/
            image_path = os.path.join('/content/img_align_celeba', row['image'])
        else:
            # Local development - check if sample_images exists
            sample_path = os.path.join(self.dataset_path, 'sample_images', row['image'])
            if os.path.exists(sample_path):
                image_path = sample_path
            else:
                # Default path (might not exist in development)
                image_path = os.path.join(self.dataset_path, 'Images', row['image'])
        
        try:
            image = Image.open(image_path).convert('RGB')
            
            # Apply transforms
            if self.mode == 'training':
                image = self.augment_transform(image)
            else:
                image = self.base_transform(image)
                
        except Exception as e:
            print(f"Error loading image {image_path}: {e}")
            # Create a blank image as fallback
            image = torch.zeros(3, self.image_size, self.image_size)
        
        # Handle face/no-face logic
        has_face = row.get('has_face', True)
        if not has_face and self.mode == 'multimodal':
            # Use zero embedding for images without faces
            image = torch.zeros_like(image)
        
        # Process text
        caption = str(row['caption'])
        
        # Tokenize text
        encoded = self.tokenizer(
            caption,
            padding='max_length',
            truncation=True,
            max_length=self.max_text_length,
            return_tensors='pt'
        )
        
        input_ids = encoded['input_ids'].squeeze(0)
        attention_mask = encoded['attention_mask'].squeeze(0)
        
        # Get label and additional metadata
        label = torch.tensor(row['sentiment'], dtype=torch.long)
        
        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'image': image,
            'label': label,
            'has_face': has_face,
            'caption': caption,
            'image_name': row['image'],
            'face_confidence': row.get('face_confidence', 0.0)
        }

def create_enhanced_dataloaders(dataset_path, batch_size=16, test_split=0.2, 
                               max_samples=None, use_face_filtering=False,
                               balance_classes=True, colab_mode=True):
    """
    Create enhanced train and test dataloaders for CelebA dataset
    
    Args:
        dataset_path: path to CelebA dataset folder
        batch_size: batch size for dataloaders
        test_split: fraction of data for testing
        max_samples: maximum samples to use
        use_face_filtering: whether to use face detection filtering (disabled for CelebA)
        balance_classes: whether to balance classes in training
        colab_mode: whether running in Google Colab
        
    Returns:
        tuple: (train_loader, test_loader, dataset)
    """
    from torch.utils.data import DataLoader, random_split
    
    # Create full dataset
    dataset = EnhancedMultimodalDataset(
        dataset_path, 
        mode='multimodal',
        max_samples=max_samples,
        use_face_filtering=use_face_filtering,
        balance_classes=balance_classes,
        colab_mode=colab_mode
    )
    
    # Split into train/test
    total_size = len(dataset)
    test_size = int(total_size * test_split)
    train_size = total_size - test_size
    
    train_dataset, test_dataset = random_split(
        dataset, 
        [train_size, test_size],
        generator=torch.Generator().manual_seed(42)
    )
    
    # Set training mode for augmentation
    train_dataset.dataset.mode = 'training'
    test_dataset.dataset.mode = 'testing'
    
    # Create samplers for balanced training
    if balance_classes:
        # Get sample weights for training set
        train_indices = train_dataset.indices
        train_weights = []
        for idx in train_indices:
            sample = dataset.df.iloc[idx]
            train_weights.append(dataset.class_weights[sample['sentiment']])
        
        train_sampler = WeightedRandomSampler(
            weights=train_weights,
            num_samples=len(train_weights),
            replacement=True
        )
        
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            sampler=train_sampler,
            num_workers=0,
            pin_memory=True
        )
    else:
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=0,
            pin_memory=True
        )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )
    
    print(f"✅ Enhanced dataloaders created:")
    print(f"   Training samples: {len(train_dataset)}")
    print(f"   Testing samples: {len(test_dataset)}")
    print(f"   Batch size: {batch_size}")
    
    return train_loader, test_loader, dataset

if __name__ == "__main__":
    # Example usage
    flickr_path = "data/flickr8k"
    
    # Create enhanced dataloaders
    train_loader, test_loader, dataset = create_enhanced_dataloaders(
        flickr_path,
        batch_size=8,
        max_samples=200,
        use_face_filtering=True,
        balance_classes=True
    )
    
    # Test loading a batch
    for batch in train_loader:
        print(f"Batch shape - Images: {batch['image'].shape}, Labels: {batch['label'].shape}")
        print(f"Has face distribution: {batch['has_face'].sum().item()}/{len(batch['has_face'])}")
        break
