"""
Tokenizer utility copied from step2_tokenizer.py
"""
import json
import os
import re
import unicodedata
from collections import Counter
from typing import Dict, List, Iterable, Tuple, Optional
import numpy as np

def normalize_text(text: str) -> str:
    """Apply Unicode NFC normalization and clean whitespace."""
    text = unicodedata.normalize('NFC', text)
    text = re.sub(r'[\u00A0\u1680\u2000-\u200B\u202F\u205F\u3000]', ' ', text)
    text = re.sub(r'[\u200C\u200D\u200E\u200F\uFEFF]', '', text)
    text = re.sub(r' +', ' ', text)
    return text.strip()

class Tokenizer:
    """
    Whitespace-based tokenizer with vocabulary management.
    """
    
    def __init__(
        self,
        vocab: Optional[Dict[str, int]] = None,
        special_tokens: Optional[List[str]] = None,
        max_seq_len: int = 128,
        lowercase: bool = True
    ):
        self.max_seq_len = max_seq_len
        self.lowercase = lowercase
        
        self.special_tokens = special_tokens or [
            '<pad>', '<unk>', '<bos>', '<eos>', '<cls>', '<sep>',
        ]
        
        if vocab is None:
            self.token_to_id = {}
            self.id_to_token = {}
        else:
            self.token_to_id = vocab
            self.id_to_token = {str(v): k for k, v in vocab.items()} # Ensure keys are strings if loaded from JSON
            # Fix: vocab keys are strings, values are ints. 
            # id_to_token: keys are ints, values are strings.
            # If loaded from json, vocab might have been token_to_id.
            
            # Helper to ensure integer keys for id_to_token
            self.id_to_token = {int(v): k for k, v in vocab.items()}

        self.pad_id = self.token_to_id.get('<pad>', 0)
        self.unk_id = self.token_to_id.get('<unk>', 1)
        self.bos_id = self.token_to_id.get('<bos>', 2)
        self.eos_id = self.token_to_id.get('<eos>', 3)
        self.cls_id = self.token_to_id.get('<cls>', 4)
        self.sep_id = self.token_to_id.get('<sep>', 5)
    
    def tokenize(self, text: str) -> List[str]:
        text = normalize_text(text)
        if self.lowercase:
            text = text.lower()
        tokens = text.split()
        return tokens
    
    def encode(
        self,
        text: str,
        add_bos: bool = False,
        add_eos: bool = False,
        add_cls: bool = False,
        pad: bool = True,
        truncation_strategy: str = 'tail'
    ) -> List[int]:
        tokens = self.tokenize(text)
        ids = [self.token_to_id.get(token, self.unk_id) for token in tokens]
        
        if add_cls:
            ids = [self.cls_id] + ids
        if add_bos:
            ids = [self.bos_id] + ids
        if add_eos:
            ids = ids + [self.eos_id]
        
        if pad:
            ids = self.pad_sequence(ids, pad_to_max=True, truncation_strategy=truncation_strategy)
        
        return ids
    
    def decode(
        self,
        ids: List[int],
        skip_special_tokens: bool = True
    ) -> str:
        tokens = []
        for idx in ids:
            # Handle if ids are tensors
            if hasattr(idx, 'item'):
                idx = idx.item()
            idx = int(idx)
            
            if idx not in self.id_to_token:
                continue
            
            token = self.id_to_token[idx]
            
            if skip_special_tokens and token in self.special_tokens:
                continue
            
            tokens.append(token)
        
        return ' '.join(tokens)
    
    def pad_sequence(
        self,
        ids: List[int],
        pad_to_max: bool = True,
        truncation_strategy: str = 'tail'
    ) -> List[int]:
        if not pad_to_max:
            return ids
        
        if len(ids) > self.max_seq_len:
            if truncation_strategy == 'head':
                ids = ids[-(self.max_seq_len):]
            else:
                ids = ids[:self.max_seq_len]
        else:
            ids = ids + [self.pad_id] * (self.max_seq_len - len(ids))
        
        return ids
    
    def vocab_size(self) -> int:
        return len(self.token_to_id)
    
    def token_to_idx(self, token: str) -> int:
        return self.token_to_id.get(token, self.unk_id)
    
    def idx_to_token(self, idx: int) -> str:
        return self.id_to_token.get(idx, '<unk>')
    
    @classmethod
    def load(cls, path: str) -> 'Tokenizer':
        with open(path, 'r') as f:
            config = json.load(f)
        
        tokenizer = cls(
            vocab=config['token_to_id'],
            special_tokens=config['special_tokens'],
            max_seq_len=config['max_seq_len'],
            lowercase=config['lowercase']
        )
        return tokenizer
