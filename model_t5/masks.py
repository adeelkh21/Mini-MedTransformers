"""
Masking utilities for MiniT5-MedSum Encoder-Decoder Transformer.

Implements:
1. Encoder Padding Mask - Prevents attending to PAD tokens in encoder input
2. Decoder Causal Mask - Prevents attending to future tokens (autoregressive)
3. Cross-Attention Padding Mask - Ensures decoder never attends to encoder PAD positions

All masks use additive form: 0.0 for allowed positions, -inf for forbidden positions.
"""

import torch
import torch.nn as nn
from typing import Optional


def create_encoder_padding_mask(
    input_ids: torch.Tensor,
    pad_token_id: int
) -> torch.Tensor:
    """
    Create padding mask for encoder self-attention.
    
    Prevents attending to PAD tokens in the encoder input sequence.
    
    Args:
        input_ids: Encoder input token IDs, shape [batch, src_len]
        pad_token_id: ID of padding token
        
    Returns:
        Padding mask of shape [batch, 1, 1, src_len]
        - 0.0 for real tokens (allowed)
        - -inf for padding tokens (forbidden)
        
    Note:
        Shape [batch, 1, 1, src_len] broadcasts correctly with attention scores
        of shape [batch, num_heads, src_len, src_len]
    """
    # True where padding
    padding_mask = (input_ids == pad_token_id)  # [batch, src_len]
    
    # Expand dims for broadcasting with attention: [batch, 1, 1, src_len]
    padding_mask = padding_mask.unsqueeze(1).unsqueeze(2)
    
    # Convert to additive mask: 0.0 for real, -inf for padding
    padding_mask = padding_mask.float().masked_fill(padding_mask, float('-inf'))
    
    return padding_mask


def create_decoder_causal_mask(
    tgt_len: int,
    device: torch.device = None
) -> torch.Tensor:
    """
    Create causal (look-ahead) mask for decoder self-attention.
    
    Prevents attending to future tokens in autoregressive decoding.
    Lower triangular matrix where upper triangle is -inf.
    
    Args:
        tgt_len: Target sequence length
        device: Device to create tensor on
        
    Returns:
        Causal mask of shape [tgt_len, tgt_len]
        - 0.0 for allowed positions (present and past)
        - -inf for forbidden positions (future)
        
    Example:
        For tgt_len=4:
        [[0,    -inf, -inf, -inf],
         [0,    0,    -inf, -inf],
         [0,    0,    0,    -inf],
         [0,    0,    0,    0   ]]
    """
    # Create upper triangular matrix of ones (above diagonal)
    mask = torch.triu(torch.ones(tgt_len, tgt_len, device=device), diagonal=1)
    
    # Replace 1s with -inf
    mask = mask.masked_fill(mask == 1, float('-inf'))
    
    return mask


def create_decoder_padding_mask(
    target_ids: torch.Tensor,
    pad_token_id: int
) -> torch.Tensor:
    """
    Create padding mask for decoder self-attention.
    
    Prevents attending to PAD tokens in decoder input.
    
    Args:
        target_ids: Decoder input token IDs, shape [batch, tgt_len]
        pad_token_id: ID of padding token
        
    Returns:
        Padding mask of shape [batch, 1, 1, tgt_len]
        - 0.0 for real tokens
        - -inf for padding tokens
    """
    padding_mask = (target_ids == pad_token_id)
    padding_mask = padding_mask.unsqueeze(1).unsqueeze(2)
    padding_mask = padding_mask.float().masked_fill(padding_mask, float('-inf'))
    
    return padding_mask


def create_cross_attention_mask(
    encoder_input_ids: torch.Tensor,
    pad_token_id: int
) -> torch.Tensor:
    """
    Create cross-attention padding mask.
    
    Ensures decoder positions cannot attend to encoder PAD positions.
    This is applied in decoder cross-attention layers.
    
    Args:
        encoder_input_ids: Encoder input token IDs, shape [batch, src_len]
        pad_token_id: ID of padding token
        
    Returns:
        Cross-attention mask of shape [batch, 1, 1, src_len]
        - 0.0 for real encoder tokens (allowed)
        - -inf for encoder padding tokens (forbidden)
        
    Note:
        Shape [batch, 1, 1, src_len] broadcasts with cross-attention scores
        of shape [batch, num_heads, tgt_len, src_len]
        The mask is independent of tgt_len since every decoder position
        should ignore the same encoder PAD positions.
    """
    # Same as encoder padding mask - prevents attending to PAD positions
    padding_mask = (encoder_input_ids == pad_token_id)
    padding_mask = padding_mask.unsqueeze(1).unsqueeze(2)
    padding_mask = padding_mask.float().masked_fill(padding_mask, float('-inf'))
    
    return padding_mask


def combine_decoder_masks(
    causal_mask: torch.Tensor,
    padding_mask: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """
    Combine causal mask and decoder padding mask for decoder self-attention.
    
    Args:
        causal_mask: Shape [tgt_len, tgt_len]
        padding_mask: Shape [batch, 1, 1, tgt_len] or None
        
    Returns:
        Combined mask of shape [batch, 1, tgt_len, tgt_len]
        Both masks use -inf for forbidden positions, so addition works.
    """
    if padding_mask is None:
        return causal_mask
    
    # Expand causal mask: [tgt_len, tgt_len] -> [1, 1, tgt_len, tgt_len]
    causal_mask = causal_mask.unsqueeze(0).unsqueeze(0)
    
    # Add masks (both use -inf for forbidden positions)
    # padding_mask: [batch, 1, 1, tgt_len] broadcasts to [batch, 1, tgt_len, tgt_len]
    combined = causal_mask + padding_mask
    
    return combined


class MaskGenerator:
    """
    Convenience class for generating all masks needed by MiniT5_MedSum.
    
    Usage:
        mask_gen = MaskGenerator(pad_token_id=0)
        enc_mask, dec_mask, cross_mask = mask_gen.create_masks(
            encoder_ids, decoder_ids, device
        )
    """
    
    def __init__(self, pad_token_id: int):
        """
        Initialize mask generator.
        
        Args:
            pad_token_id: Token ID used for padding
        """
        self.pad_token_id = pad_token_id
    
    def create_masks(
        self,
        encoder_input_ids: torch.Tensor,
        decoder_input_ids: torch.Tensor,
        device: torch.device = None
    ) -> tuple:
        """
        Create all three masks needed for encoder-decoder transformer.
        
        Args:
            encoder_input_ids: Shape [batch, src_len]
            decoder_input_ids: Shape [batch, tgt_len]
            device: Device for creating tensors
            
        Returns:
            Tuple of (encoder_mask, decoder_mask, cross_attention_mask)
            - encoder_mask: [batch, 1, 1, src_len]
            - decoder_mask: [batch, 1, tgt_len, tgt_len]
            - cross_attention_mask: [batch, 1, 1, src_len]
        """
        # 1. Encoder self-attention padding mask
        encoder_mask = create_encoder_padding_mask(
            encoder_input_ids, self.pad_token_id
        )
        
        # 2. Decoder self-attention mask (causal + padding)
        tgt_len = decoder_input_ids.size(1)
        causal_mask = create_decoder_causal_mask(tgt_len, device)
        decoder_padding_mask = create_decoder_padding_mask(
            decoder_input_ids, self.pad_token_id
        )
        decoder_mask = combine_decoder_masks(causal_mask, decoder_padding_mask)
        
        # 3. Cross-attention mask (encoder padding)
        cross_attention_mask = create_cross_attention_mask(
            encoder_input_ids, self.pad_token_id
        )
        
        return encoder_mask, decoder_mask, cross_attention_mask
    
    def create_inference_masks(
        self,
        encoder_input_ids: torch.Tensor,
        decoder_len: int,
        device: torch.device = None
    ) -> tuple:
        """
        Create masks for inference (single step decoding).
        
        Args:
            encoder_input_ids: Shape [batch, src_len]
            decoder_len: Current decoder sequence length
            device: Device for tensors
            
        Returns:
            Tuple of (encoder_mask, decoder_mask, cross_attention_mask)
        """
        # Encoder mask
        encoder_mask = create_encoder_padding_mask(
            encoder_input_ids, self.pad_token_id
        )
        
        # Decoder causal mask only (no padding during generation)
        decoder_mask = create_decoder_causal_mask(decoder_len, device)
        
        # Cross-attention mask
        cross_attention_mask = create_cross_attention_mask(
            encoder_input_ids, self.pad_token_id
        )
        
        return encoder_mask, decoder_mask, cross_attention_mask


def test_masks():
    """Test mask shapes and values."""
    print("\n" + "="*60)
    print("TESTING MASK FUNCTIONS")
    print("="*60)
    
    batch_size = 2
    src_len = 6
    tgt_len = 4
    pad_id = 0
    
    # Create sample inputs with padding
    encoder_ids = torch.tensor([
        [1, 2, 3, 4, 0, 0],  # 4 real tokens, 2 padding
        [1, 2, 3, 4, 5, 6]   # 6 real tokens, no padding
    ])
    
    decoder_ids = torch.tensor([
        [1, 2, 0, 0],  # 2 real tokens
        [1, 2, 3, 4]   # 4 real tokens
    ])
    
    print(f"\nEncoder IDs shape: {encoder_ids.shape}")
    print(f"Decoder IDs shape: {decoder_ids.shape}")
    
    # Test encoder padding mask
    print("\n1. Encoder Padding Mask:")
    enc_mask = create_encoder_padding_mask(encoder_ids, pad_id)
    print(f"   Shape: {enc_mask.shape} (expected [2, 1, 1, 6])")
    print(f"   Sample [0,0,0,:]: {enc_mask[0,0,0,:]} (should have -inf at 4,5)")
    
    # Test causal mask
    print("\n2. Decoder Causal Mask:")
    causal_mask = create_decoder_causal_mask(tgt_len)
    print(f"   Shape: {causal_mask.shape} (expected [4, 4])")
    print(f"   Causal mask:\n{causal_mask}")
    
    # Test decoder padding mask
    print("\n3. Decoder Padding Mask:")
    dec_pad_mask = create_decoder_padding_mask(decoder_ids, pad_id)
    print(f"   Shape: {dec_pad_mask.shape} (expected [2, 1, 1, 4])")
    print(f"   Sample [0,0,0,:]: {dec_pad_mask[0,0,0,:]} (should have -inf at 2,3)")
    
    # Test combined decoder mask
    print("\n4. Combined Decoder Mask (causal + padding):")
    combined = combine_decoder_masks(causal_mask, dec_pad_mask)
    print(f"   Shape: {combined.shape} (expected [2, 1, 4, 4])")
    
    # Test cross-attention mask
    print("\n5. Cross-Attention Mask:")
    cross_mask = create_cross_attention_mask(encoder_ids, pad_id)
    print(f"   Shape: {cross_mask.shape} (expected [2, 1, 1, 6])")
    print(f"   Sample [0,0,0,:]: {cross_mask[0,0,0,:]} (should have -inf at 4,5)")
    
    # Test MaskGenerator class
    print("\n6. MaskGenerator Class:")
    mask_gen = MaskGenerator(pad_id)
    enc_m, dec_m, cross_m = mask_gen.create_masks(encoder_ids, decoder_ids)
    print(f"   Encoder mask: {enc_m.shape}")
    print(f"   Decoder mask: {dec_m.shape}")
    print(f"   Cross-attn mask: {cross_m.shape}")
    
    print("\n" + "="*60)
    print("✓ All mask tests completed!")
    print("="*60)
    
    return True


if __name__ == "__main__":
    test_masks()
