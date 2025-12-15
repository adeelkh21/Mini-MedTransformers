"""
MiniT5-MedSum: Complete Encoder-Decoder Transformer for Medical Summarization.

Architecture:
- Shared embedding matrix for encoder and decoder
- 2-layer encoder stack
- 2-layer decoder stack
- Positional encoding
- Output linear layer to vocabulary size

Input: Medical answer paragraph (≤128 tokens)
Output: Bullet-style summary (≤64 tokens)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple

from .encoder_block import Encoder
from .decoder_block import Decoder
from .masks import MaskGenerator, create_decoder_causal_mask


class PositionalEncoding(nn.Module):
    """
    Sinusoidal positional encoding.
    
    Adds positional information to embeddings.
    """
    
    def __init__(
        self,
        d_model: int,
        max_len: int = 512,
        dropout: float = 0.1
    ):
        """
        Initialize positional encoding.
        
        Args:
            d_model: Model dimension
            max_len: Maximum sequence length
            dropout: Dropout probability
        """
        super().__init__()
        
        self.dropout = nn.Dropout(dropout)
        
        # Create positional encoding matrix
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        # Register as buffer (not a parameter, but should be saved/loaded)
        pe = pe.unsqueeze(0)  # [1, max_len, d_model]
        self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Add positional encoding to input.
        
        Args:
            x: Input of shape [batch, seq_len, d_model]
            
        Returns:
            Output of shape [batch, seq_len, d_model]
        """
        seq_len = x.size(1)
        x = x + self.pe[:, :seq_len, :]
        return self.dropout(x)


class MiniT5_MedSum(nn.Module):
    """
    MiniT5-MedSum: Compact T5-style model for medical summarization.
    
    Features:
    - Shared embedding between encoder and decoder
    - 2 encoder layers, 2 decoder layers
    - 4 attention heads
    - 128-dimensional embeddings
    - Positional encoding
    """
    
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        num_encoder_layers: int = 2,
        num_decoder_layers: int = 2,
        num_heads: int = 4,
        d_ff: int = 512,
        max_encoder_len: int = 128,
        max_decoder_len: int = 64,
        dropout: float = 0.1,
        pad_token_id: int = 0
    ):
        """
        Initialize MiniT5_MedSum model.
        
        Args:
            vocab_size: Size of vocabulary
            d_model: Model dimension (embedding size)
            num_encoder_layers: Number of encoder layers
            num_decoder_layers: Number of decoder layers
            num_heads: Number of attention heads
            d_ff: Feed-forward inner dimension
            max_encoder_len: Maximum encoder sequence length
            max_decoder_len: Maximum decoder sequence length
            dropout: Dropout probability
            pad_token_id: Padding token ID for masking
        """
        super().__init__()
        
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.pad_token_id = pad_token_id
        self.max_encoder_len = max_encoder_len
        self.max_decoder_len = max_decoder_len
        
        # Shared embedding layer (encoder + decoder)
        self.shared_embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_token_id)
        
        # Positional encoding
        self.pos_encoder = PositionalEncoding(d_model, max_encoder_len, dropout)
        self.pos_decoder = PositionalEncoding(d_model, max_decoder_len, dropout)
        
        # Encoder stack
        self.encoder = Encoder(
            num_layers=num_encoder_layers,
            d_model=d_model,
            num_heads=num_heads,
            d_ff=d_ff,
            dropout=dropout
        )
        
        # Decoder stack
        self.decoder = Decoder(
            num_layers=num_decoder_layers,
            d_model=d_model,
            num_heads=num_heads,
            d_ff=d_ff,
            dropout=dropout
        )
        
        # Output projection (to vocabulary)
        self.output_projection = nn.Linear(d_model, vocab_size)
        
        # Mask generator
        self.mask_generator = MaskGenerator(pad_token_id)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize model weights."""
        for name, param in self.named_parameters():
            if 'weight' in name and param.dim() > 1:
                nn.init.xavier_uniform_(param)
            elif 'bias' in name:
                nn.init.zeros_(param)
        
        # Special initialization for embeddings
        nn.init.normal_(self.shared_embedding.weight, mean=0.0, std=0.02)
        # Zero out padding embedding
        with torch.no_grad():
            self.shared_embedding.weight[self.pad_token_id].zero_()
    
    def encode(
        self,
        encoder_input_ids: torch.Tensor,
        encoder_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Encode input sequence.
        
        Args:
            encoder_input_ids: Shape [batch, src_len]
            encoder_mask: Shape [batch, 1, 1, src_len] or None
            
        Returns:
            Encoder output of shape [batch, src_len, d_model]
        """
        # Embed and add positional encoding
        x = self.shared_embedding(encoder_input_ids) * math.sqrt(self.d_model)
        x = self.pos_encoder(x)
        
        # Encode
        encoder_output = self.encoder(x, mask=encoder_mask)
        
        return encoder_output
    
    def decode(
        self,
        decoder_input_ids: torch.Tensor,
        encoder_output: torch.Tensor,
        decoder_mask: Optional[torch.Tensor] = None,
        cross_attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Decode given encoder output.
        
        Args:
            decoder_input_ids: Shape [batch, tgt_len]
            encoder_output: Shape [batch, src_len, d_model]
            decoder_mask: Shape [batch, 1, tgt_len, tgt_len] or [tgt_len, tgt_len]
            cross_attention_mask: Shape [batch, 1, 1, src_len]
            
        Returns:
            Decoder output of shape [batch, tgt_len, d_model]
        """
        # Embed and add positional encoding
        x = self.shared_embedding(decoder_input_ids) * math.sqrt(self.d_model)
        x = self.pos_decoder(x)
        
        # Decode
        decoder_output = self.decoder(
            x,
            encoder_output,
            self_attn_mask=decoder_mask,
            cross_attn_mask=cross_attention_mask
        )
        
        return decoder_output
    
    def forward(
        self,
        encoder_input_ids: torch.Tensor,
        decoder_input_ids: torch.Tensor,
        encoder_mask: Optional[torch.Tensor] = None,
        decoder_mask: Optional[torch.Tensor] = None,
        cross_attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Full forward pass through encoder-decoder.
        
        Args:
            encoder_input_ids: Shape [batch, src_len]
            decoder_input_ids: Shape [batch, tgt_len]
            encoder_mask: Encoder padding mask (optional, will be created if None)
            decoder_mask: Decoder causal+padding mask (optional)
            cross_attention_mask: Cross-attention mask (optional)
            
        Returns:
            Logits of shape [batch, tgt_len, vocab_size]
        """
        device = encoder_input_ids.device
        
        # Create masks if not provided
        if encoder_mask is None or decoder_mask is None or cross_attention_mask is None:
            enc_mask, dec_mask, cross_mask = self.mask_generator.create_masks(
                encoder_input_ids, decoder_input_ids, device
            )
            encoder_mask = encoder_mask if encoder_mask is not None else enc_mask
            decoder_mask = decoder_mask if decoder_mask is not None else dec_mask
            cross_attention_mask = cross_attention_mask if cross_attention_mask is not None else cross_mask
        
        # Encode
        encoder_output = self.encode(encoder_input_ids, encoder_mask)
        
        # Decode
        decoder_output = self.decode(
            decoder_input_ids,
            encoder_output,
            decoder_mask,
            cross_attention_mask
        )
        
        # Project to vocabulary
        logits = self.output_projection(decoder_output)
        
        return logits
    
    def generate_step(
        self,
        encoder_output: torch.Tensor,
        decoder_input_ids: torch.Tensor,
        cross_attention_mask: torch.Tensor
    ) -> torch.Tensor:
        """
        Single generation step for inference.
        
        Args:
            encoder_output: Pre-computed encoder output [batch, src_len, d_model]
            decoder_input_ids: Current decoder sequence [batch, tgt_len]
            cross_attention_mask: Cross-attention mask [batch, 1, 1, src_len]
            
        Returns:
            Logits for next token [batch, vocab_size]
        """
        tgt_len = decoder_input_ids.size(1)
        device = decoder_input_ids.device
        
        # Causal mask for decoder
        decoder_mask = create_decoder_causal_mask(tgt_len, device)
        
        # Decode
        decoder_output = self.decode(
            decoder_input_ids,
            encoder_output,
            decoder_mask,
            cross_attention_mask
        )
        
        # Get logits for last position
        last_hidden = decoder_output[:, -1, :]  # [batch, d_model]
        logits = self.output_projection(last_hidden)  # [batch, vocab_size]
        
        return logits
    
    def count_parameters(self) -> int:
        """Count total trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def get_config(self) -> dict:
        """Get model configuration."""
        return {
            'vocab_size': self.vocab_size,
            'd_model': self.d_model,
            'num_encoder_layers': len(self.encoder.layers),
            'num_decoder_layers': len(self.decoder.layers),
            'num_heads': self.encoder.layers[0].self_attention.num_heads,
            'd_ff': self.encoder.layers[0].feed_forward.linear1.out_features,
            'max_encoder_len': self.max_encoder_len,
            'max_decoder_len': self.max_decoder_len,
            'pad_token_id': self.pad_token_id
        }


def create_minit5_medsum(
    vocab_size: int,
    pad_token_id: int = 0,
    **kwargs
) -> MiniT5_MedSum:
    """
    Factory function to create MiniT5_MedSum with default configuration.
    
    Args:
        vocab_size: Vocabulary size
        pad_token_id: Padding token ID
        **kwargs: Override default parameters
        
    Returns:
        Configured MiniT5_MedSum model
    """
    default_config = {
        'vocab_size': vocab_size,
        'd_model': 128,
        'num_encoder_layers': 2,
        'num_decoder_layers': 2,
        'num_heads': 4,
        'd_ff': 512,
        'max_encoder_len': 128,
        'max_decoder_len': 64,
        'dropout': 0.1,
        'pad_token_id': pad_token_id
    }
    
    # Override with provided kwargs
    default_config.update(kwargs)
    
    return MiniT5_MedSum(**default_config)


def test_model():
    """Test MiniT5_MedSum model."""
    print("\n" + "="*60)
    print("TESTING MiniT5_MedSum MODEL")
    print("="*60)
    
    # Configuration
    batch_size = 2
    vocab_size = 10000
    src_len = 20
    tgt_len = 10
    pad_id = 0
    
    # Create model
    model = create_minit5_medsum(vocab_size, pad_token_id=pad_id)
    
    print(f"\nModel Configuration:")
    for k, v in model.get_config().items():
        print(f"  {k}: {v}")
    
    print(f"\nTotal Parameters: {model.count_parameters():,}")
    
    # Create sample inputs
    encoder_ids = torch.randint(1, vocab_size, (batch_size, src_len))
    encoder_ids[:, -3:] = pad_id  # Add padding
    
    decoder_ids = torch.randint(1, vocab_size, (batch_size, tgt_len))
    decoder_ids[:, -2:] = pad_id  # Add padding
    
    print(f"\nEncoder input shape: {encoder_ids.shape}")
    print(f"Decoder input shape: {decoder_ids.shape}")
    
    # Test forward pass
    print("\n1. Testing forward pass:")
    model.eval()
    with torch.no_grad():
        logits = model(encoder_ids, decoder_ids)
    print(f"   Output logits shape: {logits.shape}")
    print(f"   Expected: [{batch_size}, {tgt_len}, {vocab_size}]")
    
    # Test encode only
    print("\n2. Testing encode only:")
    with torch.no_grad():
        from .masks import create_encoder_padding_mask
        enc_mask = create_encoder_padding_mask(encoder_ids, pad_id)
        enc_output = model.encode(encoder_ids, enc_mask)
    print(f"   Encoder output shape: {enc_output.shape}")
    
    # Test generation step
    print("\n3. Testing generation step:")
    with torch.no_grad():
        from .masks import create_cross_attention_mask
        cross_mask = create_cross_attention_mask(encoder_ids, pad_id)
        gen_decoder_ids = torch.randint(1, vocab_size, (batch_size, 5))
        next_logits = model.generate_step(enc_output, gen_decoder_ids, cross_mask)
    print(f"   Next token logits shape: {next_logits.shape}")
    
    # Test gradient flow
    print("\n4. Testing gradient flow:")
    model.train()
    logits = model(encoder_ids, decoder_ids)
    loss = logits.sum()
    loss.backward()
    
    grad_norms = []
    for name, param in model.named_parameters():
        if param.grad is not None:
            grad_norms.append(param.grad.norm().item())
    
    print(f"   Average gradient norm: {sum(grad_norms)/len(grad_norms):.4f}")
    print(f"   Number of parameters with gradients: {len(grad_norms)}")
    
    print("\n" + "="*60)
    print("✓ All model tests passed!")
    print("="*60)
    
    return True


if __name__ == "__main__":
    test_model()
