"""
MiniT5-MedSum: Encoder-Decoder Transformer for Medical Summarization.

This module implements a compact T5-style model for summarizing medical
answer paragraphs into bullet-style summaries.

Architecture:
- 2-layer encoder with multi-head self-attention
- 2-layer decoder with causal self-attention and cross-attention
- Shared embeddings between encoder and decoder
- 128-dimensional embeddings, 4 attention heads

Usage:
    from model_t5 import MiniT5_MedSum, create_minit5_medsum
    from model_t5 import Summarizer
    
    # Create model
    model = create_minit5_medsum(vocab_size=10000)
    
    # Or load from checkpoint
    summarizer = Summarizer.from_checkpoint('path/to/model.pt', 'path/to/tokenizer.json')
    summary = summarizer.summarize("Input medical text...")
"""

from .masks import (
    create_encoder_padding_mask,
    create_decoder_causal_mask,
    create_decoder_padding_mask,
    create_cross_attention_mask,
    combine_decoder_masks,
    MaskGenerator
)

from .encoder_block import (
    MultiHeadSelfAttention,
    PositionwiseFeedForward,
    EncoderBlock,
    Encoder
)

from .decoder_block import (
    CausalSelfAttention,
    CrossAttention,
    DecoderBlock,
    Decoder
)

from .minit5_model import (
    PositionalEncoding,
    MiniT5_MedSum,
    create_minit5_medsum
)

from .utils_seq2seq import (
    SimpleTokenizer,
    MedSumDataset,
    load_tokenizer,
    create_dataloaders,
    save_model,
    load_model,
    save_training_history,
    clean_summary_text,
    clean_answer_text
)

from .summarize_text import (
    generate_summary,
    greedy_decode,
    beam_search_decode,
    top_k_sampling,
    top_p_sampling,
    Summarizer
)

__all__ = [
    # Masks
    'create_encoder_padding_mask',
    'create_decoder_causal_mask',
    'create_decoder_padding_mask',
    'create_cross_attention_mask',
    'combine_decoder_masks',
    'MaskGenerator',
    
    # Encoder
    'MultiHeadSelfAttention',
    'PositionwiseFeedForward',
    'EncoderBlock',
    'Encoder',
    
    # Decoder
    'CausalSelfAttention',
    'CrossAttention',
    'DecoderBlock',
    'Decoder',
    
    # Model
    'PositionalEncoding',
    'MiniT5_MedSum',
    'create_minit5_medsum',
    
    # Utilities
    'SimpleTokenizer',
    'MedSumDataset',
    'load_tokenizer',
    'create_dataloaders',
    'save_model',
    'load_model',
    'save_training_history',
    'clean_summary_text',
    'clean_answer_text',
    
    # Generation
    'generate_summary',
    'greedy_decode',
    'beam_search_decode',
    'top_k_sampling',
    'top_p_sampling',
    'Summarizer',
]

__version__ = '1.0.0'
