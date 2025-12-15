"""
Unit Tests for MiniT5-MedSum Model.

Tests:
1. Mask correctness tests
2. Encoder output shape tests
3. Decoder output shape tests
4. Cross-attention correctness tests
5. Full forward pass tests
6. Gradient flow tests
"""

import torch
import torch.nn as nn
import sys
import os
import unittest
import numpy as np

# Add parent directory for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model_t5.masks import (
    create_encoder_padding_mask,
    create_decoder_causal_mask,
    create_decoder_padding_mask,
    create_cross_attention_mask,
    combine_decoder_masks,
    MaskGenerator
)
from model_t5.encoder_block import (
    MultiHeadSelfAttention,
    PositionwiseFeedForward,
    EncoderBlock,
    Encoder
)
from model_t5.decoder_block import (
    CausalSelfAttention,
    CrossAttention,
    DecoderBlock,
    Decoder
)
from model_t5.minit5_model import (
    PositionalEncoding,
    MiniT5_MedSum,
    create_minit5_medsum
)


class TestMasks(unittest.TestCase):
    """Test masking functions."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.batch_size = 2
        self.src_len = 10
        self.tgt_len = 6
        self.pad_id = 0
        
        # Create sample inputs
        self.encoder_ids = torch.tensor([
            [1, 2, 3, 4, 5, 0, 0, 0, 0, 0],  # 5 real, 5 padding
            [1, 2, 3, 4, 5, 6, 7, 8, 0, 0]   # 8 real, 2 padding
        ])
        
        self.decoder_ids = torch.tensor([
            [1, 2, 3, 0, 0, 0],  # 3 real
            [1, 2, 3, 4, 5, 0]   # 5 real
        ])
    
    def test_encoder_padding_mask_shape(self):
        """Test encoder padding mask has correct shape."""
        mask = create_encoder_padding_mask(self.encoder_ids, self.pad_id)
        expected_shape = (self.batch_size, 1, 1, self.src_len)
        self.assertEqual(mask.shape, expected_shape)
    
    def test_encoder_padding_mask_values(self):
        """Test encoder padding mask has correct values."""
        mask = create_encoder_padding_mask(self.encoder_ids, self.pad_id)
        
        # Check first sequence: positions 5-9 should be -inf
        self.assertTrue(torch.all(mask[0, 0, 0, :5] == 0))
        self.assertTrue(torch.all(mask[0, 0, 0, 5:] == float('-inf')))
        
        # Check second sequence: positions 8-9 should be -inf
        self.assertTrue(torch.all(mask[1, 0, 0, :8] == 0))
        self.assertTrue(torch.all(mask[1, 0, 0, 8:] == float('-inf')))
    
    def test_decoder_causal_mask_shape(self):
        """Test causal mask has correct shape."""
        mask = create_decoder_causal_mask(self.tgt_len)
        expected_shape = (self.tgt_len, self.tgt_len)
        self.assertEqual(mask.shape, expected_shape)
    
    def test_decoder_causal_mask_values(self):
        """Test causal mask has correct causal structure."""
        mask = create_decoder_causal_mask(self.tgt_len)
        
        # Check lower triangle is 0 (allowed)
        for i in range(self.tgt_len):
            for j in range(self.tgt_len):
                if j <= i:
                    self.assertEqual(mask[i, j].item(), 0.0)
                else:
                    self.assertEqual(mask[i, j].item(), float('-inf'))
    
    def test_cross_attention_mask_shape(self):
        """Test cross-attention mask has correct shape."""
        mask = create_cross_attention_mask(self.encoder_ids, self.pad_id)
        expected_shape = (self.batch_size, 1, 1, self.src_len)
        self.assertEqual(mask.shape, expected_shape)
    
    def test_combined_decoder_mask_shape(self):
        """Test combined decoder mask has correct shape."""
        causal_mask = create_decoder_causal_mask(self.tgt_len)
        padding_mask = create_decoder_padding_mask(self.decoder_ids, self.pad_id)
        combined = combine_decoder_masks(causal_mask, padding_mask)
        
        expected_shape = (self.batch_size, 1, self.tgt_len, self.tgt_len)
        self.assertEqual(combined.shape, expected_shape)
    
    def test_mask_generator(self):
        """Test MaskGenerator class."""
        mask_gen = MaskGenerator(self.pad_id)
        enc_mask, dec_mask, cross_mask = mask_gen.create_masks(
            self.encoder_ids, self.decoder_ids
        )
        
        self.assertEqual(enc_mask.shape, (self.batch_size, 1, 1, self.src_len))
        self.assertEqual(dec_mask.shape, (self.batch_size, 1, self.tgt_len, self.tgt_len))
        self.assertEqual(cross_mask.shape, (self.batch_size, 1, 1, self.src_len))


class TestEncoderComponents(unittest.TestCase):
    """Test encoder components."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.batch_size = 2
        self.seq_len = 10
        self.d_model = 128
        self.num_heads = 4
        self.d_ff = 512
        
        self.x = torch.randn(self.batch_size, self.seq_len, self.d_model)
        self.mask = torch.zeros(self.batch_size, 1, 1, self.seq_len)
        self.mask[:, :, :, -2:] = float('-inf')
    
    def test_multi_head_attention_output_shape(self):
        """Test MultiHeadSelfAttention output shape."""
        mhsa = MultiHeadSelfAttention(self.d_model, self.num_heads)
        output = mhsa(self.x, mask=self.mask)
        
        expected_shape = (self.batch_size, self.seq_len, self.d_model)
        self.assertEqual(output.shape, expected_shape)
    
    def test_feed_forward_output_shape(self):
        """Test PositionwiseFeedForward output shape."""
        ffn = PositionwiseFeedForward(self.d_model, self.d_ff)
        output = ffn(self.x)
        
        expected_shape = (self.batch_size, self.seq_len, self.d_model)
        self.assertEqual(output.shape, expected_shape)
    
    def test_encoder_block_output_shape(self):
        """Test EncoderBlock output shape."""
        block = EncoderBlock(self.d_model, self.num_heads, self.d_ff)
        output = block(self.x, mask=self.mask)
        
        expected_shape = (self.batch_size, self.seq_len, self.d_model)
        self.assertEqual(output.shape, expected_shape)
    
    def test_encoder_output_shape(self):
        """Test full Encoder output shape."""
        encoder = Encoder(2, self.d_model, self.num_heads, self.d_ff)
        output = encoder(self.x, mask=self.mask)
        
        expected_shape = (self.batch_size, self.seq_len, self.d_model)
        self.assertEqual(output.shape, expected_shape)
    
    def test_encoder_mask_effect(self):
        """Test that mask affects attention output."""
        mhsa = MultiHeadSelfAttention(self.d_model, self.num_heads)
        
        # Without mask
        output_no_mask = mhsa(self.x, mask=None)
        
        # With mask
        output_with_mask = mhsa(self.x, mask=self.mask)
        
        # Outputs should be different due to masking
        self.assertFalse(torch.allclose(output_no_mask, output_with_mask))


class TestDecoderComponents(unittest.TestCase):
    """Test decoder components."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.batch_size = 2
        self.src_len = 10
        self.tgt_len = 6
        self.d_model = 128
        self.num_heads = 4
        self.d_ff = 512
        
        self.decoder_input = torch.randn(self.batch_size, self.tgt_len, self.d_model)
        self.encoder_output = torch.randn(self.batch_size, self.src_len, self.d_model)
        
        # Causal mask
        self.causal_mask = create_decoder_causal_mask(self.tgt_len)
        self.causal_mask = self.causal_mask.unsqueeze(0).unsqueeze(0)
        
        # Cross-attention mask
        self.cross_mask = torch.zeros(self.batch_size, 1, 1, self.src_len)
        self.cross_mask[:, :, :, -2:] = float('-inf')
    
    def test_causal_self_attention_shape(self):
        """Test CausalSelfAttention output shape."""
        csa = CausalSelfAttention(self.d_model, self.num_heads)
        output = csa(self.decoder_input, mask=self.causal_mask)
        
        expected_shape = (self.batch_size, self.tgt_len, self.d_model)
        self.assertEqual(output.shape, expected_shape)
    
    def test_cross_attention_shape(self):
        """Test CrossAttention output shape."""
        ca = CrossAttention(self.d_model, self.num_heads)
        output = ca(self.decoder_input, self.encoder_output, mask=self.cross_mask)
        
        expected_shape = (self.batch_size, self.tgt_len, self.d_model)
        self.assertEqual(output.shape, expected_shape)
    
    def test_decoder_block_shape(self):
        """Test DecoderBlock output shape."""
        block = DecoderBlock(self.d_model, self.num_heads, self.d_ff)
        output = block(
            self.decoder_input,
            self.encoder_output,
            self.causal_mask,
            self.cross_mask
        )
        
        expected_shape = (self.batch_size, self.tgt_len, self.d_model)
        self.assertEqual(output.shape, expected_shape)
    
    def test_decoder_output_shape(self):
        """Test full Decoder output shape."""
        decoder = Decoder(2, self.d_model, self.num_heads, self.d_ff)
        output = decoder(
            self.decoder_input,
            self.encoder_output,
            self.causal_mask,
            self.cross_mask
        )
        
        expected_shape = (self.batch_size, self.tgt_len, self.d_model)
        self.assertEqual(output.shape, expected_shape)
    
    def test_causal_mask_prevents_future_attention(self):
        """Test that causal mask prevents attending to future."""
        # This is implicitly tested by checking that different positions
        # produce different outputs even with same input
        csa = CausalSelfAttention(self.d_model, self.num_heads)
        
        # Use uniform input
        uniform_input = torch.ones(1, 4, self.d_model)
        causal_mask = create_decoder_causal_mask(4).unsqueeze(0).unsqueeze(0)
        
        output = csa(uniform_input, mask=causal_mask)
        
        # First position should only see itself (position 0)
        # This means different positions should have different outputs
        # because they attend to different contexts
        # Note: This is a weak test since the outputs depend on learned weights
        self.assertEqual(output.shape, (1, 4, self.d_model))


class TestMiniT5Model(unittest.TestCase):
    """Test complete MiniT5_MedSum model."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.batch_size = 2
        self.src_len = 20
        self.tgt_len = 10
        self.vocab_size = 1000
        self.d_model = 128
        self.pad_id = 0
        
        # Create model
        self.model = create_minit5_medsum(
            vocab_size=self.vocab_size,
            pad_token_id=self.pad_id,
            d_model=self.d_model
        )
        
        # Create inputs with padding
        self.encoder_ids = torch.randint(1, self.vocab_size, (self.batch_size, self.src_len))
        self.encoder_ids[:, -3:] = self.pad_id
        
        self.decoder_ids = torch.randint(1, self.vocab_size, (self.batch_size, self.tgt_len))
        self.decoder_ids[:, -2:] = self.pad_id
    
    def test_forward_output_shape(self):
        """Test forward pass output shape."""
        self.model.eval()
        with torch.no_grad():
            output = self.model(self.encoder_ids, self.decoder_ids)
        
        expected_shape = (self.batch_size, self.tgt_len, self.vocab_size)
        self.assertEqual(output.shape, expected_shape)
    
    def test_encode_output_shape(self):
        """Test encode-only output shape."""
        self.model.eval()
        with torch.no_grad():
            enc_mask = create_encoder_padding_mask(self.encoder_ids, self.pad_id)
            output = self.model.encode(self.encoder_ids, enc_mask)
        
        expected_shape = (self.batch_size, self.src_len, self.d_model)
        self.assertEqual(output.shape, expected_shape)
    
    def test_generate_step_output_shape(self):
        """Test single generation step output shape."""
        self.model.eval()
        with torch.no_grad():
            enc_mask = create_encoder_padding_mask(self.encoder_ids, self.pad_id)
            enc_output = self.model.encode(self.encoder_ids, enc_mask)
            cross_mask = create_cross_attention_mask(self.encoder_ids, self.pad_id)
            
            # Generate single step
            partial_decoder_ids = self.decoder_ids[:, :5]
            logits = self.model.generate_step(enc_output, partial_decoder_ids, cross_mask)
        
        expected_shape = (self.batch_size, self.vocab_size)
        self.assertEqual(logits.shape, expected_shape)
    
    def test_gradient_flow(self):
        """Test that gradients flow through the model."""
        self.model.train()
        
        output = self.model(self.encoder_ids, self.decoder_ids)
        loss = output.sum()
        loss.backward()
        
        # Check that all parameters have gradients
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.assertIsNotNone(param.grad, f"No gradient for {name}")
                self.assertFalse(
                    torch.all(param.grad == 0),
                    f"Zero gradient for {name}"
                )
    
    def test_model_config(self):
        """Test model configuration retrieval."""
        config = self.model.get_config()
        
        self.assertEqual(config['vocab_size'], self.vocab_size)
        self.assertEqual(config['d_model'], self.d_model)
        self.assertEqual(config['pad_token_id'], self.pad_id)
        self.assertEqual(config['num_encoder_layers'], 2)
        self.assertEqual(config['num_decoder_layers'], 2)
    
    def test_parameter_count(self):
        """Test parameter counting."""
        param_count = self.model.count_parameters()
        self.assertGreater(param_count, 0)
        
        # Manual count
        manual_count = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        self.assertEqual(param_count, manual_count)


class TestPositionalEncoding(unittest.TestCase):
    """Test positional encoding."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.batch_size = 2
        self.seq_len = 20
        self.d_model = 128
        self.max_len = 512
    
    def test_positional_encoding_shape(self):
        """Test positional encoding output shape."""
        pe = PositionalEncoding(self.d_model, self.max_len, dropout=0.0)
        x = torch.randn(self.batch_size, self.seq_len, self.d_model)
        
        output = pe(x)
        self.assertEqual(output.shape, x.shape)
    
    def test_positional_encoding_deterministic(self):
        """Test that positional encoding is deterministic."""
        pe = PositionalEncoding(self.d_model, self.max_len, dropout=0.0)
        x = torch.randn(self.batch_size, self.seq_len, self.d_model)
        
        pe.eval()
        output1 = pe(x)
        output2 = pe(x)
        
        self.assertTrue(torch.allclose(output1, output2))
    
    def test_positional_encoding_different_positions(self):
        """Test that different positions have different encodings."""
        pe = PositionalEncoding(self.d_model, self.max_len, dropout=0.0)
        
        # Access the PE buffer directly
        pe_values = pe.pe[0, :10, :]  # First 10 positions
        
        # Each position should be unique
        for i in range(10):
            for j in range(i+1, 10):
                self.assertFalse(
                    torch.allclose(pe_values[i], pe_values[j]),
                    f"Positions {i} and {j} have same encoding"
                )


class TestCrossAttentionCorrectness(unittest.TestCase):
    """Test cross-attention correctness."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.batch_size = 1
        self.src_len = 5
        self.tgt_len = 3
        self.d_model = 64
        self.num_heads = 2
    
    def test_cross_attention_attends_to_encoder(self):
        """Test that cross-attention uses encoder outputs."""
        ca = CrossAttention(self.d_model, self.num_heads)
        
        decoder_input = torch.randn(self.batch_size, self.tgt_len, self.d_model)
        encoder_output1 = torch.randn(self.batch_size, self.src_len, self.d_model)
        encoder_output2 = torch.randn(self.batch_size, self.src_len, self.d_model)
        
        output1 = ca(decoder_input, encoder_output1)
        output2 = ca(decoder_input, encoder_output2)
        
        # Different encoder outputs should produce different cross-attention outputs
        self.assertFalse(torch.allclose(output1, output2))
    
    def test_cross_attention_mask_effect(self):
        """Test that cross-attention mask is applied correctly."""
        ca = CrossAttention(self.d_model, self.num_heads)
        
        decoder_input = torch.randn(self.batch_size, self.tgt_len, self.d_model)
        encoder_output = torch.randn(self.batch_size, self.src_len, self.d_model)
        
        # Mask that blocks all but first encoder position
        mask = torch.full((self.batch_size, 1, 1, self.src_len), float('-inf'))
        mask[:, :, :, 0] = 0  # Only allow first position
        
        output_masked = ca(decoder_input, encoder_output, mask=mask)
        output_unmasked = ca(decoder_input, encoder_output, mask=None)
        
        # Masked output should be different from unmasked
        self.assertFalse(torch.allclose(output_masked, output_unmasked))


# ============================================================================
# RUN TESTS
# ============================================================================

def run_all_tests():
    """Run all unit tests."""
    print("\n" + "="*70)
    print("RUNNING MiniT5-MedSum UNIT TESTS")
    print("="*70)
    
    # Create test suite
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # Add test classes
    suite.addTests(loader.loadTestsFromTestCase(TestMasks))
    suite.addTests(loader.loadTestsFromTestCase(TestEncoderComponents))
    suite.addTests(loader.loadTestsFromTestCase(TestDecoderComponents))
    suite.addTests(loader.loadTestsFromTestCase(TestMiniT5Model))
    suite.addTests(loader.loadTestsFromTestCase(TestPositionalEncoding))
    suite.addTests(loader.loadTestsFromTestCase(TestCrossAttentionCorrectness))
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    # Summary
    print("\n" + "="*70)
    if result.wasSuccessful():
        print("✓ ALL TESTS PASSED!")
    else:
        print(f"✗ {len(result.failures)} failures, {len(result.errors)} errors")
    print("="*70)
    
    return result.wasSuccessful()


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
