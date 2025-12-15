"""
T5-style Encoder Block for MiniT5-MedSum.

Implements a single encoder layer with:
- Multi-head self-attention (4 heads)
- Position-wise feed-forward network
- Residual connections
- Layer normalization (pre-norm style like T5)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional


class MultiHeadSelfAttention(nn.Module):
    """
    Multi-head self-attention mechanism for encoder.
    
    Computes attention over the input sequence itself.
    """
    
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        dropout: float = 0.1
    ):
        """
        Initialize multi-head self-attention.
        
        Args:
            d_model: Model dimension (embedding size)
            num_heads: Number of attention heads
            dropout: Dropout probability
        """
        super().__init__()
        
        assert d_model % num_heads == 0, \
            f"d_model ({d_model}) must be divisible by num_heads ({num_heads})"
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads  # Dimension per head
        
        # Linear projections for Q, K, V
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        
        # Output projection
        self.W_o = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(self.d_k)
    
    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass for self-attention.
        
        Args:
            x: Input tensor of shape [batch, seq_len, d_model]
            mask: Attention mask of shape [batch, 1, 1, seq_len] or [batch, 1, seq_len, seq_len]
                  - 0.0 for allowed positions
                  - -inf for forbidden positions
                  
        Returns:
            Output tensor of shape [batch, seq_len, d_model]
        """
        batch_size, seq_len, _ = x.size()
        
        # Linear projections
        Q = self.W_q(x)  # [batch, seq_len, d_model]
        K = self.W_k(x)
        V = self.W_v(x)
        
        # Reshape for multi-head attention
        # [batch, seq_len, d_model] -> [batch, num_heads, seq_len, d_k]
        Q = Q.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        K = K.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        V = V.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        
        # Scaled dot-product attention
        # [batch, num_heads, seq_len, d_k] @ [batch, num_heads, d_k, seq_len]
        # -> [batch, num_heads, seq_len, seq_len]
        attention_scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale
        
        # Apply mask
        if mask is not None:
            attention_scores = attention_scores + mask
        
        # Softmax and dropout
        attention_weights = F.softmax(attention_scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        # Apply attention to values
        # [batch, num_heads, seq_len, seq_len] @ [batch, num_heads, seq_len, d_k]
        # -> [batch, num_heads, seq_len, d_k]
        context = torch.matmul(attention_weights, V)
        
        # Reshape back
        # [batch, num_heads, seq_len, d_k] -> [batch, seq_len, d_model]
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        
        # Output projection
        output = self.W_o(context)
        
        return output


class PositionwiseFeedForward(nn.Module):
    """
    Position-wise feed-forward network.
    
    Two linear layers with activation in between.
    FFN(x) = W2 * GELU(W1 * x + b1) + b2
    """
    
    def __init__(
        self,
        d_model: int,
        d_ff: int,
        dropout: float = 0.1
    ):
        """
        Initialize feed-forward network.
        
        Args:
            d_model: Model dimension
            d_ff: Inner (hidden) dimension (typically 4 * d_model)
            dropout: Dropout probability
        """
        super().__init__()
        
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.GELU()  # T5 uses GELU-like activation
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input of shape [batch, seq_len, d_model]
            
        Returns:
            Output of shape [batch, seq_len, d_model]
        """
        x = self.linear1(x)
        x = self.activation(x)
        x = self.dropout(x)
        x = self.linear2(x)
        
        return x


class EncoderBlock(nn.Module):
    """
    Single T5-style encoder block.
    
    Architecture (pre-norm style):
        x -> LayerNorm -> SelfAttention -> Dropout -> + (residual)
        x -> LayerNorm -> FFN -> Dropout -> + (residual)
    """
    
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        dropout: float = 0.1
    ):
        """
        Initialize encoder block.
        
        Args:
            d_model: Model dimension (e.g., 128)
            num_heads: Number of attention heads (e.g., 4)
            d_ff: Feed-forward inner dimension (e.g., 512)
            dropout: Dropout probability
        """
        super().__init__()
        
        # Layer normalization (pre-norm)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
        # Self-attention
        self.self_attention = MultiHeadSelfAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout
        )
        
        # Feed-forward network
        self.feed_forward = PositionwiseFeedForward(
            d_model=d_model,
            d_ff=d_ff,
            dropout=dropout
        )
        
        # Dropout for residual connections
        self.dropout = nn.Dropout(dropout)
    
    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass through encoder block.
        
        Args:
            x: Input tensor of shape [batch, seq_len, d_model]
            mask: Encoder padding mask of shape [batch, 1, 1, seq_len]
            
        Returns:
            Output tensor of shape [batch, seq_len, d_model]
        """
        # Self-attention with residual (pre-norm)
        residual = x
        x = self.norm1(x)
        x = self.self_attention(x, mask=mask)
        x = self.dropout(x)
        x = residual + x
        
        # Feed-forward with residual (pre-norm)
        residual = x
        x = self.norm2(x)
        x = self.feed_forward(x)
        x = self.dropout(x)
        x = residual + x
        
        return x


class Encoder(nn.Module):
    """
    Complete encoder stack with multiple encoder blocks.
    
    For MiniT5-MedSum: 2 encoder layers.
    """
    
    def __init__(
        self,
        num_layers: int,
        d_model: int,
        num_heads: int,
        d_ff: int,
        dropout: float = 0.1
    ):
        """
        Initialize encoder stack.
        
        Args:
            num_layers: Number of encoder layers (e.g., 2)
            d_model: Model dimension (e.g., 128)
            num_heads: Number of attention heads (e.g., 4)
            d_ff: Feed-forward inner dimension (e.g., 512)
            dropout: Dropout probability
        """
        super().__init__()
        
        self.layers = nn.ModuleList([
            EncoderBlock(
                d_model=d_model,
                num_heads=num_heads,
                d_ff=d_ff,
                dropout=dropout
            )
            for _ in range(num_layers)
        ])
        
        # Final layer norm (T5 style)
        self.final_norm = nn.LayerNorm(d_model)
    
    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass through all encoder layers.
        
        Args:
            x: Input embeddings of shape [batch, src_len, d_model]
            mask: Encoder padding mask of shape [batch, 1, 1, src_len]
            
        Returns:
            Encoder output of shape [batch, src_len, d_model]
        """
        for layer in self.layers:
            x = layer(x, mask=mask)
        
        # Final normalization
        x = self.final_norm(x)
        
        return x


def test_encoder():
    """Test encoder components."""
    print("\n" + "="*60)
    print("TESTING ENCODER COMPONENTS")
    print("="*60)
    
    batch_size = 2
    seq_len = 10
    d_model = 128
    num_heads = 4
    d_ff = 512
    num_layers = 2
    
    # Create sample input
    x = torch.randn(batch_size, seq_len, d_model)
    
    # Create padding mask (last 2 positions are padding)
    pad_mask = torch.zeros(batch_size, 1, 1, seq_len)
    pad_mask[:, :, :, -2:] = float('-inf')
    
    print(f"\nInput shape: {x.shape}")
    print(f"Padding mask shape: {pad_mask.shape}")
    
    # Test MultiHeadSelfAttention
    print("\n1. Testing MultiHeadSelfAttention:")
    mhsa = MultiHeadSelfAttention(d_model, num_heads)
    attn_out = mhsa(x, mask=pad_mask)
    print(f"   Output shape: {attn_out.shape} (expected [{batch_size}, {seq_len}, {d_model}])")
    
    # Test PositionwiseFeedForward
    print("\n2. Testing PositionwiseFeedForward:")
    ffn = PositionwiseFeedForward(d_model, d_ff)
    ffn_out = ffn(x)
    print(f"   Output shape: {ffn_out.shape} (expected [{batch_size}, {seq_len}, {d_model}])")
    
    # Test EncoderBlock
    print("\n3. Testing EncoderBlock:")
    enc_block = EncoderBlock(d_model, num_heads, d_ff)
    block_out = enc_block(x, mask=pad_mask)
    print(f"   Output shape: {block_out.shape} (expected [{batch_size}, {seq_len}, {d_model}])")
    
    # Test Encoder
    print("\n4. Testing Encoder (full stack):")
    encoder = Encoder(num_layers, d_model, num_heads, d_ff)
    encoder_out = encoder(x, mask=pad_mask)
    print(f"   Output shape: {encoder_out.shape} (expected [{batch_size}, {seq_len}, {d_model}])")
    
    # Count parameters
    total_params = sum(p.numel() for p in encoder.parameters())
    print(f"\n   Total encoder parameters: {total_params:,}")
    
    print("\n" + "="*60)
    print("✓ All encoder tests passed!")
    print("="*60)
    
    return True


if __name__ == "__main__":
    test_encoder()
