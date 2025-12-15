"""
T5-style Decoder Block for MiniT5-MedSum.

Implements a single decoder layer with:
- Causal (masked) self-attention
- Cross-attention over encoder outputs
- Position-wise feed-forward network
- Residual connections
- Layer normalization (pre-norm style like T5)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple


class CausalSelfAttention(nn.Module):
    """
    Causal (masked) self-attention for decoder.
    
    Prevents attending to future positions during autoregressive generation.
    """
    
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        dropout: float = 0.1
    ):
        """
        Initialize causal self-attention.
        
        Args:
            d_model: Model dimension
            num_heads: Number of attention heads
            dropout: Dropout probability
        """
        super().__init__()
        
        assert d_model % num_heads == 0, \
            f"d_model ({d_model}) must be divisible by num_heads ({num_heads})"
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        
        # Linear projections
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(self.d_k)
    
    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass with causal masking.
        
        Args:
            x: Input of shape [batch, tgt_len, d_model]
            mask: Causal + padding mask of shape [batch, 1, tgt_len, tgt_len]
                  or [tgt_len, tgt_len]
                  
        Returns:
            Output of shape [batch, tgt_len, d_model]
        """
        batch_size, seq_len, _ = x.size()
        
        # Project to Q, K, V
        Q = self.W_q(x)
        K = self.W_k(x)
        V = self.W_v(x)
        
        # Reshape for multi-head attention
        Q = Q.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        K = K.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        V = V.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        
        # Attention scores
        scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale
        
        # Apply mask
        if mask is not None:
            scores = scores + mask
        
        # Softmax and dropout
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        # Apply to values
        context = torch.matmul(attn_weights, V)
        
        # Reshape back
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        
        # Output projection
        output = self.W_o(context)
        
        return output


class CrossAttention(nn.Module):
    """
    Cross-attention mechanism.
    
    Decoder attends over encoder outputs.
    Query comes from decoder, Key and Value come from encoder.
    """
    
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        dropout: float = 0.1
    ):
        """
        Initialize cross-attention.
        
        Args:
            d_model: Model dimension
            num_heads: Number of attention heads
            dropout: Dropout probability
        """
        super().__init__()
        
        assert d_model % num_heads == 0
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        
        # Query projection from decoder
        self.W_q = nn.Linear(d_model, d_model)
        
        # Key and Value projections from encoder
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        
        # Output projection
        self.W_o = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(self.d_k)
    
    def forward(
        self,
        x: torch.Tensor,
        encoder_output: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Cross-attention forward pass.
        
        Args:
            x: Decoder input of shape [batch, tgt_len, d_model]
            encoder_output: Encoder output of shape [batch, src_len, d_model]
            mask: Cross-attention mask of shape [batch, 1, 1, src_len]
                  (prevents attending to encoder PAD positions)
                  
        Returns:
            Output of shape [batch, tgt_len, d_model]
        """
        batch_size = x.size(0)
        tgt_len = x.size(1)
        src_len = encoder_output.size(1)
        
        # Query from decoder
        Q = self.W_q(x)  # [batch, tgt_len, d_model]
        
        # Key and Value from encoder
        K = self.W_k(encoder_output)  # [batch, src_len, d_model]
        V = self.W_v(encoder_output)  # [batch, src_len, d_model]
        
        # Reshape for multi-head attention
        Q = Q.view(batch_size, tgt_len, self.num_heads, self.d_k).transpose(1, 2)
        K = K.view(batch_size, src_len, self.num_heads, self.d_k).transpose(1, 2)
        V = V.view(batch_size, src_len, self.num_heads, self.d_k).transpose(1, 2)
        
        # Attention scores: [batch, heads, tgt_len, src_len]
        scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale
        
        # Apply cross-attention mask
        if mask is not None:
            scores = scores + mask
        
        # Softmax and dropout
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        # Apply to values
        context = torch.matmul(attn_weights, V)
        
        # Reshape back
        context = context.transpose(1, 2).contiguous().view(batch_size, tgt_len, self.d_model)
        
        # Output projection
        output = self.W_o(context)
        
        return output


class PositionwiseFeedForward(nn.Module):
    """
    Position-wise feed-forward network.
    """
    
    def __init__(
        self,
        d_model: int,
        d_ff: int,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.GELU()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.linear1(x)
        x = self.activation(x)
        x = self.dropout(x)
        x = self.linear2(x)
        return x


class DecoderBlock(nn.Module):
    """
    Single T5-style decoder block.
    
    Architecture (pre-norm style):
        x -> LayerNorm -> CausalSelfAttention -> Dropout -> + (residual)
        x -> LayerNorm -> CrossAttention -> Dropout -> + (residual)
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
        Initialize decoder block.
        
        Args:
            d_model: Model dimension (e.g., 128)
            num_heads: Number of attention heads (e.g., 4)
            d_ff: Feed-forward inner dimension (e.g., 512)
            dropout: Dropout probability
        """
        super().__init__()
        
        # Layer normalizations (pre-norm)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        
        # Causal self-attention
        self.self_attention = CausalSelfAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout
        )
        
        # Cross-attention
        self.cross_attention = CrossAttention(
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
        
        # Dropout for residual
        self.dropout = nn.Dropout(dropout)
    
    def forward(
        self,
        x: torch.Tensor,
        encoder_output: torch.Tensor,
        self_attn_mask: Optional[torch.Tensor] = None,
        cross_attn_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass through decoder block.
        
        Args:
            x: Decoder input of shape [batch, tgt_len, d_model]
            encoder_output: Encoder output of shape [batch, src_len, d_model]
            self_attn_mask: Causal mask for self-attention [batch, 1, tgt_len, tgt_len]
            cross_attn_mask: Padding mask for cross-attention [batch, 1, 1, src_len]
            
        Returns:
            Output of shape [batch, tgt_len, d_model]
        """
        # 1. Causal self-attention with residual
        residual = x
        x = self.norm1(x)
        x = self.self_attention(x, mask=self_attn_mask)
        x = self.dropout(x)
        x = residual + x
        
        # 2. Cross-attention with residual
        residual = x
        x = self.norm2(x)
        x = self.cross_attention(x, encoder_output, mask=cross_attn_mask)
        x = self.dropout(x)
        x = residual + x
        
        # 3. Feed-forward with residual
        residual = x
        x = self.norm3(x)
        x = self.feed_forward(x)
        x = self.dropout(x)
        x = residual + x
        
        return x


class Decoder(nn.Module):
    """
    Complete decoder stack with multiple decoder blocks.
    
    For MiniT5-MedSum: 2 decoder layers.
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
        Initialize decoder stack.
        
        Args:
            num_layers: Number of decoder layers (e.g., 2)
            d_model: Model dimension (e.g., 128)
            num_heads: Number of attention heads (e.g., 4)
            d_ff: Feed-forward inner dimension (e.g., 512)
            dropout: Dropout probability
        """
        super().__init__()
        
        self.layers = nn.ModuleList([
            DecoderBlock(
                d_model=d_model,
                num_heads=num_heads,
                d_ff=d_ff,
                dropout=dropout
            )
            for _ in range(num_layers)
        ])
        
        # Final layer norm
        self.final_norm = nn.LayerNorm(d_model)
    
    def forward(
        self,
        x: torch.Tensor,
        encoder_output: torch.Tensor,
        self_attn_mask: Optional[torch.Tensor] = None,
        cross_attn_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass through all decoder layers.
        
        Args:
            x: Decoder embeddings of shape [batch, tgt_len, d_model]
            encoder_output: Encoder output of shape [batch, src_len, d_model]
            self_attn_mask: Causal mask
            cross_attn_mask: Cross-attention padding mask
            
        Returns:
            Decoder output of shape [batch, tgt_len, d_model]
        """
        for layer in self.layers:
            x = layer(
                x,
                encoder_output,
                self_attn_mask=self_attn_mask,
                cross_attn_mask=cross_attn_mask
            )
        
        # Final normalization
        x = self.final_norm(x)
        
        return x


def test_decoder():
    """Test decoder components."""
    print("\n" + "="*60)
    print("TESTING DECODER COMPONENTS")
    print("="*60)
    
    batch_size = 2
    src_len = 10
    tgt_len = 6
    d_model = 128
    num_heads = 4
    d_ff = 512
    num_layers = 2
    
    # Create sample inputs
    decoder_input = torch.randn(batch_size, tgt_len, d_model)
    encoder_output = torch.randn(batch_size, src_len, d_model)
    
    # Create causal mask
    causal_mask = torch.triu(torch.ones(tgt_len, tgt_len), diagonal=1)
    causal_mask = causal_mask.masked_fill(causal_mask == 1, float('-inf'))
    causal_mask = causal_mask.unsqueeze(0).unsqueeze(0)  # [1, 1, tgt_len, tgt_len]
    
    # Create cross-attention mask (last 2 encoder positions are padding)
    cross_mask = torch.zeros(batch_size, 1, 1, src_len)
    cross_mask[:, :, :, -2:] = float('-inf')
    
    print(f"\nDecoder input shape: {decoder_input.shape}")
    print(f"Encoder output shape: {encoder_output.shape}")
    print(f"Causal mask shape: {causal_mask.shape}")
    print(f"Cross-attention mask shape: {cross_mask.shape}")
    
    # Test CausalSelfAttention
    print("\n1. Testing CausalSelfAttention:")
    csa = CausalSelfAttention(d_model, num_heads)
    csa_out = csa(decoder_input, mask=causal_mask)
    print(f"   Output shape: {csa_out.shape}")
    
    # Test CrossAttention
    print("\n2. Testing CrossAttention:")
    ca = CrossAttention(d_model, num_heads)
    ca_out = ca(decoder_input, encoder_output, mask=cross_mask)
    print(f"   Output shape: {ca_out.shape}")
    
    # Test DecoderBlock
    print("\n3. Testing DecoderBlock:")
    dec_block = DecoderBlock(d_model, num_heads, d_ff)
    block_out = dec_block(
        decoder_input,
        encoder_output,
        self_attn_mask=causal_mask,
        cross_attn_mask=cross_mask
    )
    print(f"   Output shape: {block_out.shape}")
    
    # Test Decoder
    print("\n4. Testing Decoder (full stack):")
    decoder = Decoder(num_layers, d_model, num_heads, d_ff)
    dec_out = decoder(
        decoder_input,
        encoder_output,
        self_attn_mask=causal_mask,
        cross_attn_mask=cross_mask
    )
    print(f"   Output shape: {dec_out.shape}")
    
    # Count parameters
    total_params = sum(p.numel() for p in decoder.parameters())
    print(f"\n   Total decoder parameters: {total_params:,}")
    
    print("\n" + "="*60)
    print("✓ All decoder tests passed!")
    print("="*60)
    
    return True


if __name__ == "__main__":
    test_decoder()
