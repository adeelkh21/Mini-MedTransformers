"""
Utilities for MiniT5-MedSum Seq2Seq Model.

Includes:
- Dataset loading from JSONL files
- Tokenization functions
- Seq2Seq pair preparation
- PyTorch DataLoader creation
- Model save/load helpers
- Text cleaning utilities
"""

import json
import os
import re
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from typing import List, Dict, Tuple, Optional, Any
import numpy as np
from pathlib import Path


# ============================================================================
# TEXT CLEANING UTILITIES
# ============================================================================

def clean_summary_text(text: str) -> str:
    """
    Clean summary text by removing meta words and standardizing format.
    
    Removes:
    - "Summary:" prefix
    - "NIH:" prefix
    - Other meta markers
    
    Args:
        text: Raw summary text
        
    Returns:
        Cleaned summary text
    """
    # Remove common meta prefixes (case-insensitive)
    meta_patterns = [
        r'^Summary:\s*',
        r'^NIH:\s*',
        r'^Note:\s*',
        r'^Answer:\s*',
        r'^\s*-\s*Summary:\s*',
        r'^\s*•\s*Summary:\s*',
    ]
    
    for pattern in meta_patterns:
        text = re.sub(pattern, '', text, flags=re.IGNORECASE | re.MULTILINE)
    
    # Clean up extra whitespace
    text = re.sub(r'\s+', ' ', text)
    text = text.strip()
    
    return text


def clean_answer_text(text: str) -> str:
    """
    Clean answer/input text.
    
    Args:
        text: Raw answer text
        
    Returns:
        Cleaned answer text
    """
    # Remove common prefixes
    meta_patterns = [
        r'^(What causes|How is|What is|What are)\s+',
    ]
    
    # Don't remove question patterns, just clean whitespace
    text = re.sub(r'\s+', ' ', text)
    text = text.strip()
    
    return text


def validate_summary_format(summary: str, max_tokens: int = 64) -> bool:
    """
    Validate that summary follows expected format.
    
    Args:
        summary: Summary text to validate
        max_tokens: Maximum allowed tokens
        
    Returns:
        True if valid, False otherwise
    """
    # Check if it uses bullet points
    has_bullets = '•' in summary or summary.strip().startswith('-')
    
    # Rough token count (words)
    word_count = len(summary.split())
    
    return has_bullets and word_count <= max_tokens


# ============================================================================
# TOKENIZER LOADING
# ============================================================================

def load_tokenizer(tokenizer_path: str) -> Any:
    """
    Load tokenizer from JSON file.
    
    Args:
        tokenizer_path: Path to tokenizer.json
        
    Returns:
        Tokenizer object or dictionary
    """
    with open(tokenizer_path, 'r', encoding='utf-8') as f:
        tokenizer_data = json.load(f)
    
    return SimpleTokenizer(tokenizer_data)


class SimpleTokenizer:
    """
    Simple tokenizer wrapper for the saved tokenizer.
    """
    
    def __init__(self, tokenizer_data: dict):
        """
        Initialize from tokenizer data.
        
        Args:
            tokenizer_data: Loaded tokenizer JSON
        """
        self.token_to_id = tokenizer_data.get('token_to_id', {})
        self.id_to_token = {int(v): k for k, v in self.token_to_id.items()}
        
        # Special tokens
        self.pad_token = '<pad>'
        self.unk_token = '<unk>'
        self.bos_token = '<bos>'
        self.eos_token = '<eos>'
        
        self.pad_id = self.token_to_id.get(self.pad_token, 0)
        self.unk_id = self.token_to_id.get(self.unk_token, 1)
        self.bos_id = self.token_to_id.get(self.bos_token, 2)
        self.eos_id = self.token_to_id.get(self.eos_token, 3)
        
        self.vocab_size = len(self.token_to_id)
        
        # Get lowercase setting
        self.lowercase = tokenizer_data.get('lowercase', True)
    
    def encode(
        self,
        text: str,
        max_length: int = 128,
        add_bos: bool = False,
        add_eos: bool = True,
        padding: bool = True,
        truncation: bool = True
    ) -> List[int]:
        """
        Encode text to token IDs.
        
        Args:
            text: Input text
            max_length: Maximum sequence length
            add_bos: Add BOS token at start
            add_eos: Add EOS token at end
            padding: Pad to max_length
            truncation: Truncate to max_length
            
        Returns:
            List of token IDs
        """
        # Preprocess
        if self.lowercase:
            text = text.lower()
        
        # Tokenize (whitespace-based)
        tokens = text.split()
        
        # Convert to IDs
        token_ids = [self.token_to_id.get(t, self.unk_id) for t in tokens]
        
        # Add special tokens
        if add_bos:
            token_ids = [self.bos_id] + token_ids
        if add_eos:
            token_ids = token_ids + [self.eos_id]
        
        # Truncate if needed
        if truncation and len(token_ids) > max_length:
            token_ids = token_ids[:max_length-1] + [self.eos_id]
        
        # Pad if needed
        if padding and len(token_ids) < max_length:
            token_ids = token_ids + [self.pad_id] * (max_length - len(token_ids))
        
        return token_ids
    
    def decode(
        self,
        token_ids: List[int],
        skip_special_tokens: bool = True
    ) -> str:
        """
        Decode token IDs to text.
        
        Args:
            token_ids: List of token IDs
            skip_special_tokens: Skip special tokens in output
            
        Returns:
            Decoded text
        """
        special_ids = {self.pad_id, self.unk_id, self.bos_id, self.eos_id}
        
        tokens = []
        for tid in token_ids:
            if skip_special_tokens and tid in special_ids:
                continue
            if tid in self.id_to_token:
                tokens.append(self.id_to_token[tid])
            else:
                if not skip_special_tokens:
                    tokens.append(self.unk_token)
        
        return ' '.join(tokens)
    
    def batch_encode(
        self,
        texts: List[str],
        max_length: int = 128,
        **kwargs
    ) -> torch.Tensor:
        """
        Encode batch of texts.
        
        Args:
            texts: List of texts
            max_length: Maximum length
            **kwargs: Additional arguments for encode()
            
        Returns:
            Tensor of shape [batch, max_length]
        """
        encoded = [self.encode(t, max_length=max_length, **kwargs) for t in texts]
        return torch.tensor(encoded, dtype=torch.long)


# ============================================================================
# DATASET CLASS
# ============================================================================

class MedSumDataset(Dataset):
    """
    Dataset for medical summarization.
    
    Loads answer-summary pairs from JSONL files.
    """
    
    def __init__(
        self,
        data_path: str,
        tokenizer: SimpleTokenizer,
        max_encoder_len: int = 128,
        max_decoder_len: int = 64,
        clean_text: bool = True
    ):
        """
        Initialize dataset.
        
        Args:
            data_path: Path to JSONL file
            tokenizer: Tokenizer instance
            max_encoder_len: Max encoder sequence length
            max_decoder_len: Max decoder sequence length
            clean_text: Whether to clean text
        """
        self.tokenizer = tokenizer
        self.max_encoder_len = max_encoder_len
        self.max_decoder_len = max_decoder_len
        self.clean_text = clean_text
        
        # Load data
        self.data = self._load_data(data_path)
        
        print(f"Loaded {len(self.data)} examples from {data_path}")
    
    def _load_data(self, data_path: str) -> List[Dict]:
        """Load data from JSONL file."""
        data = []
        
        with open(data_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    item = json.loads(line)
                    # Clean text if enabled
                    if self.clean_text:
                        item['answer'] = clean_answer_text(item.get('answer', ''))
                        item['summary'] = clean_summary_text(item.get('summary', ''))
                    data.append(item)
        
        return data
    
    def __len__(self) -> int:
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get a single example.
        
        Returns dictionary with:
        - encoder_input_ids: tokenized answer
        - decoder_input_ids: tokenized summary[:-1] (shifted right)
        - target_ids: tokenized summary[1:] (labels)
        """
        item = self.data[idx]
        
        answer = item.get('answer', '')
        summary = item.get('summary', '')
        
        # Encode answer (encoder input)
        encoder_input_ids = self.tokenizer.encode(
            answer,
            max_length=self.max_encoder_len,
            add_bos=False,
            add_eos=True,
            padding=True,
            truncation=True
        )
        
        # Encode summary with BOS for decoder
        summary_ids = self.tokenizer.encode(
            summary,
            max_length=self.max_decoder_len,
            add_bos=True,  # Add BOS for decoder input
            add_eos=True,
            padding=True,
            truncation=True
        )
        
        # Decoder input: summary[:-1] (everything except last token)
        decoder_input_ids = summary_ids[:-1]
        
        # Target: summary[1:] (everything except first token - the BOS)
        target_ids = summary_ids[1:]
        
        # Ensure lengths are consistent
        while len(decoder_input_ids) < self.max_decoder_len - 1:
            decoder_input_ids.append(self.tokenizer.pad_id)
        while len(target_ids) < self.max_decoder_len - 1:
            target_ids.append(self.tokenizer.pad_id)
        
        decoder_input_ids = decoder_input_ids[:self.max_decoder_len - 1]
        target_ids = target_ids[:self.max_decoder_len - 1]
        
        return {
            'encoder_input_ids': torch.tensor(encoder_input_ids, dtype=torch.long),
            'decoder_input_ids': torch.tensor(decoder_input_ids, dtype=torch.long),
            'target_ids': torch.tensor(target_ids, dtype=torch.long),
            'answer': answer,
            'summary': summary
        }


def create_dataloaders(
    train_path: str,
    val_path: str,
    test_path: str,
    tokenizer: SimpleTokenizer,
    batch_size: int = 16,
    max_encoder_len: int = 128,
    max_decoder_len: int = 64,
    num_workers: int = 0
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create train, validation, and test dataloaders.
    
    Args:
        train_path: Path to training JSONL
        val_path: Path to validation JSONL
        test_path: Path to test JSONL
        tokenizer: Tokenizer instance
        batch_size: Batch size
        max_encoder_len: Max encoder length
        max_decoder_len: Max decoder length
        num_workers: Number of data loading workers
        
    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    # Create datasets
    train_dataset = MedSumDataset(
        train_path, tokenizer, max_encoder_len, max_decoder_len
    )
    val_dataset = MedSumDataset(
        val_path, tokenizer, max_encoder_len, max_decoder_len
    )
    test_dataset = MedSumDataset(
        test_path, tokenizer, max_encoder_len, max_decoder_len
    )
    
    # Custom collate function
    def collate_fn(batch):
        encoder_ids = torch.stack([item['encoder_input_ids'] for item in batch])
        decoder_ids = torch.stack([item['decoder_input_ids'] for item in batch])
        target_ids = torch.stack([item['target_ids'] for item in batch])
        answers = [item['answer'] for item in batch]
        summaries = [item['summary'] for item in batch]
        
        return {
            'encoder_input_ids': encoder_ids,
            'decoder_input_ids': decoder_ids,
            'target_ids': target_ids,
            'answers': answers,
            'summaries': summaries
        }
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_fn
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn
    )
    
    return train_loader, val_loader, test_loader


# ============================================================================
# MODEL SAVE/LOAD HELPERS
# ============================================================================

def save_model(
    model: nn.Module,
    save_path: str,
    optimizer: Optional[torch.optim.Optimizer] = None,
    epoch: int = 0,
    train_loss: float = 0.0,
    val_loss: float = 0.0,
    config: Optional[Dict] = None
):
    """
    Save model checkpoint.
    
    Args:
        model: PyTorch model
        save_path: Path to save checkpoint
        optimizer: Optional optimizer state
        epoch: Current epoch
        train_loss: Training loss
        val_loss: Validation loss
        config: Model configuration
    """
    # Create directory if needed
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'epoch': epoch,
        'train_loss': train_loss,
        'val_loss': val_loss,
        'config': config or model.get_config() if hasattr(model, 'get_config') else {}
    }
    
    if optimizer is not None:
        checkpoint['optimizer_state_dict'] = optimizer.state_dict()
    
    torch.save(checkpoint, save_path)
    print(f"✓ Model saved to {save_path}")


def load_model(
    model_class: type,
    load_path: str,
    device: torch.device = None
) -> Tuple[nn.Module, Dict]:
    """
    Load model from checkpoint.
    
    Args:
        model_class: Model class to instantiate
        load_path: Path to checkpoint
        device: Device to load model to
        
    Returns:
        Tuple of (model, checkpoint_dict)
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    checkpoint = torch.load(load_path, map_location=device)
    
    # Create model from config
    config = checkpoint.get('config', {})
    model = model_class(**config)
    
    # Load weights
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    
    return model, checkpoint


def save_training_history(
    history: Dict[str, List],
    save_path: str
):
    """
    Save training history to JSON.
    
    Args:
        history: Dictionary of metric lists
        save_path: Path to save JSON
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    with open(save_path, 'w') as f:
        json.dump(history, f, indent=2)
    
    print(f"✓ Training history saved to {save_path}")


def load_training_history(load_path: str) -> Dict[str, List]:
    """
    Load training history from JSON.
    
    Args:
        load_path: Path to JSON file
        
    Returns:
        Dictionary of metric lists
    """
    with open(load_path, 'r') as f:
        return json.load(f)


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters in model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_device() -> torch.device:
    """Get available device (CUDA or CPU)."""
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def set_seed(seed: int = 42):
    """Set random seeds for reproducibility."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================================
# TEST
# ============================================================================

def test_utils():
    """Test utility functions."""
    print("\n" + "="*60)
    print("TESTING UTILS_SEQ2SEQ")
    print("="*60)
    
    # Test text cleaning
    print("\n1. Testing text cleaning:")
    raw_summary = "• Summary: This is a test summary.\n• NIH: Another bullet point."
    cleaned = clean_summary_text(raw_summary)
    print(f"   Raw: {raw_summary}")
    print(f"   Cleaned: {cleaned}")
    
    # Check if tokenizer exists
    tokenizer_path = os.path.join(
        os.path.dirname(os.path.dirname(__file__)),
        'artifacts', 'tokenizer.json'
    )
    
    if os.path.exists(tokenizer_path):
        print("\n2. Testing tokenizer loading:")
        tokenizer = load_tokenizer(tokenizer_path)
        print(f"   Vocabulary size: {tokenizer.vocab_size}")
        print(f"   PAD ID: {tokenizer.pad_id}")
        print(f"   BOS ID: {tokenizer.bos_id}")
        print(f"   EOS ID: {tokenizer.eos_id}")
        
        # Test encoding
        print("\n3. Testing encoding:")
        test_text = "Hypertension is a chronic condition."
        encoded = tokenizer.encode(test_text, max_length=20)
        print(f"   Text: {test_text}")
        print(f"   Encoded: {encoded}")
        
        # Test decoding
        decoded = tokenizer.decode(encoded)
        print(f"   Decoded: {decoded}")
    else:
        print("\n2. Tokenizer not found, skipping tokenizer tests")
    
    print("\n" + "="*60)
    print("✓ Utils tests completed!")
    print("="*60)
    
    return True


if __name__ == "__main__":
    test_utils()
