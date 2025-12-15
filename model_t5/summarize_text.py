"""
Text Summarization with MiniT5-MedSum.

Provides multiple decoding strategies:
- Greedy decoding
- Beam search
- Top-k sampling
- Top-p (nucleus) sampling

Usage:
    from summarize_text import generate_summary, Summarizer
    
    # Quick usage
    summary = generate_summary(model, tokenizer, text, device)
    
    # With class
    summarizer = Summarizer(model, tokenizer, device)
    summary = summarizer.summarize(text, method='beam', num_beams=3)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Tuple
import os
import sys

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model_t5.masks import create_encoder_padding_mask, create_cross_attention_mask, create_decoder_causal_mask


# ============================================================================
# DECODING FUNCTIONS
# ============================================================================

def greedy_decode(
    model: nn.Module,
    encoder_input_ids: torch.Tensor,
    tokenizer,
    device: torch.device,
    max_length: int = 64,
    temperature: float = 1.0
) -> torch.Tensor:
    """
    Greedy decoding - select highest probability token at each step.
    
    Args:
        model: MiniT5_MedSum model
        encoder_input_ids: Input token IDs [batch, src_len]
        tokenizer: Tokenizer with special token IDs
        device: Device
        max_length: Maximum output length
        temperature: Sampling temperature (1.0 = no change)
        
    Returns:
        Generated token IDs [batch, seq_len]
    """
    model.eval()
    batch_size = encoder_input_ids.size(0)
    
    # Encode once
    encoder_mask = create_encoder_padding_mask(encoder_input_ids, tokenizer.pad_id)
    encoder_output = model.encode(encoder_input_ids, encoder_mask)
    
    # Cross attention mask
    cross_mask = create_cross_attention_mask(encoder_input_ids, tokenizer.pad_id)
    
    # Start with BOS token
    decoder_input = torch.full(
        (batch_size, 1),
        tokenizer.bos_id,
        dtype=torch.long,
        device=device
    )
    
    # Track which sequences are finished
    finished = torch.zeros(batch_size, dtype=torch.bool, device=device)
    
    for step in range(max_length - 1):
        # Get logits for next token
        logits = model.generate_step(encoder_output, decoder_input, cross_mask)
        
        # Apply temperature
        if temperature != 1.0:
            logits = logits / temperature
        
        # Get most likely token
        next_token = logits.argmax(dim=-1, keepdim=True)  # [batch, 1]
        
        # Replace with PAD for finished sequences
        next_token = torch.where(
            finished.unsqueeze(-1),
            torch.full_like(next_token, tokenizer.pad_id),
            next_token
        )
        
        # Append to decoder input
        decoder_input = torch.cat([decoder_input, next_token], dim=1)
        
        # Update finished status
        finished = finished | (next_token.squeeze(-1) == tokenizer.eos_id)
        
        # Stop if all finished
        if finished.all():
            break
    
    return decoder_input


def beam_search_decode(
    model: nn.Module,
    encoder_input_ids: torch.Tensor,
    tokenizer,
    device: torch.device,
    max_length: int = 64,
    num_beams: int = 4,
    length_penalty: float = 1.0
) -> torch.Tensor:
    """
    Beam search decoding.
    
    Args:
        model: MiniT5_MedSum model
        encoder_input_ids: Input token IDs [1, src_len] (single example)
        tokenizer: Tokenizer
        device: Device
        max_length: Maximum output length
        num_beams: Number of beams
        length_penalty: Penalty for length (>1 encourages longer, <1 shorter)
        
    Returns:
        Best sequence [1, seq_len]
    """
    model.eval()
    
    # Expand encoder input for beams
    encoder_input_ids = encoder_input_ids.expand(num_beams, -1)
    
    # Encode
    encoder_mask = create_encoder_padding_mask(encoder_input_ids, tokenizer.pad_id)
    encoder_output = model.encode(encoder_input_ids, encoder_mask)
    cross_mask = create_cross_attention_mask(encoder_input_ids, tokenizer.pad_id)
    
    # Initialize beams with BOS
    beam_sequences = torch.full(
        (num_beams, 1),
        tokenizer.bos_id,
        dtype=torch.long,
        device=device
    )
    beam_scores = torch.zeros(num_beams, device=device)
    beam_scores[1:] = float('-inf')  # Only first beam is active initially
    
    finished_beams = []
    finished_scores = []
    
    for step in range(max_length - 1):
        # Get logits for all beams
        logits = model.generate_step(encoder_output, beam_sequences, cross_mask)
        log_probs = F.log_softmax(logits, dim=-1)
        
        vocab_size = log_probs.size(-1)
        
        # Add beam scores
        next_scores = beam_scores.unsqueeze(-1) + log_probs  # [num_beams, vocab]
        
        # Flatten for top-k selection
        next_scores = next_scores.view(-1)  # [num_beams * vocab]
        
        # Get top 2*num_beams candidates
        top_scores, top_indices = next_scores.topk(2 * num_beams)
        
        # Convert to beam and token indices
        beam_indices = top_indices // vocab_size
        token_indices = top_indices % vocab_size
        
        # Select next beams
        new_beam_sequences = []
        new_beam_scores = []
        
        for rank in range(len(top_scores)):
            if len(new_beam_sequences) >= num_beams:
                break
            
            beam_idx = beam_indices[rank].item()
            token_idx = token_indices[rank].item()
            score = top_scores[rank].item()
            
            # Get sequence for this beam
            sequence = torch.cat([
                beam_sequences[beam_idx],
                torch.tensor([token_idx], device=device)
            ])
            
            # Check if finished
            if token_idx == tokenizer.eos_id:
                # Apply length penalty
                length = sequence.size(0)
                final_score = score / (length ** length_penalty)
                finished_beams.append(sequence)
                finished_scores.append(final_score)
            else:
                new_beam_sequences.append(sequence)
                new_beam_scores.append(score)
        
        if len(new_beam_sequences) == 0:
            break
        
        # Pad sequences to same length
        max_len = max(seq.size(0) for seq in new_beam_sequences)
        beam_sequences = torch.stack([
            F.pad(seq, (0, max_len - seq.size(0)), value=tokenizer.pad_id)
            for seq in new_beam_sequences
        ])
        beam_scores = torch.tensor(new_beam_scores, device=device)
        
        # Ensure we have num_beams
        if beam_sequences.size(0) < num_beams:
            pad_count = num_beams - beam_sequences.size(0)
            beam_sequences = F.pad(beam_sequences, (0, 0, 0, pad_count), value=tokenizer.pad_id)
            beam_scores = F.pad(beam_scores, (0, pad_count), value=float('-inf'))
    
    # Return best finished beam or best current beam
    if finished_beams:
        best_idx = max(range(len(finished_scores)), key=lambda i: finished_scores[i])
        return finished_beams[best_idx].unsqueeze(0)
    else:
        return beam_sequences[0:1]


def top_k_sampling(
    model: nn.Module,
    encoder_input_ids: torch.Tensor,
    tokenizer,
    device: torch.device,
    max_length: int = 64,
    k: int = 50,
    temperature: float = 1.0
) -> torch.Tensor:
    """
    Top-k sampling decoding.
    
    Args:
        model: MiniT5_MedSum model
        encoder_input_ids: Input token IDs [batch, src_len]
        tokenizer: Tokenizer
        device: Device
        max_length: Maximum output length
        k: Number of top tokens to sample from
        temperature: Sampling temperature
        
    Returns:
        Generated token IDs [batch, seq_len]
    """
    model.eval()
    batch_size = encoder_input_ids.size(0)
    
    # Encode
    encoder_mask = create_encoder_padding_mask(encoder_input_ids, tokenizer.pad_id)
    encoder_output = model.encode(encoder_input_ids, encoder_mask)
    cross_mask = create_cross_attention_mask(encoder_input_ids, tokenizer.pad_id)
    
    # Start with BOS
    decoder_input = torch.full(
        (batch_size, 1),
        tokenizer.bos_id,
        dtype=torch.long,
        device=device
    )
    
    finished = torch.zeros(batch_size, dtype=torch.bool, device=device)
    
    for step in range(max_length - 1):
        logits = model.generate_step(encoder_output, decoder_input, cross_mask)
        
        # Apply temperature
        logits = logits / temperature
        
        # Get top-k
        top_k_logits, top_k_indices = logits.topk(k, dim=-1)
        
        # Sample from top-k
        probs = F.softmax(top_k_logits, dim=-1)
        sampled_indices = torch.multinomial(probs, num_samples=1)  # [batch, 1]
        
        # Map back to vocabulary indices
        next_token = top_k_indices.gather(-1, sampled_indices)
        
        # Replace with PAD for finished sequences
        next_token = torch.where(
            finished.unsqueeze(-1),
            torch.full_like(next_token, tokenizer.pad_id),
            next_token
        )
        
        # Append
        decoder_input = torch.cat([decoder_input, next_token], dim=1)
        
        # Update finished
        finished = finished | (next_token.squeeze(-1) == tokenizer.eos_id)
        
        if finished.all():
            break
    
    return decoder_input


def top_p_sampling(
    model: nn.Module,
    encoder_input_ids: torch.Tensor,
    tokenizer,
    device: torch.device,
    max_length: int = 64,
    p: float = 0.9,
    temperature: float = 1.0
) -> torch.Tensor:
    """
    Top-p (nucleus) sampling decoding.
    
    Args:
        model: MiniT5_MedSum model
        encoder_input_ids: Input token IDs [batch, src_len]
        tokenizer: Tokenizer
        device: Device
        max_length: Maximum output length
        p: Cumulative probability threshold
        temperature: Sampling temperature
        
    Returns:
        Generated token IDs [batch, seq_len]
    """
    model.eval()
    batch_size = encoder_input_ids.size(0)
    
    # Encode
    encoder_mask = create_encoder_padding_mask(encoder_input_ids, tokenizer.pad_id)
    encoder_output = model.encode(encoder_input_ids, encoder_mask)
    cross_mask = create_cross_attention_mask(encoder_input_ids, tokenizer.pad_id)
    
    # Start with BOS
    decoder_input = torch.full(
        (batch_size, 1),
        tokenizer.bos_id,
        dtype=torch.long,
        device=device
    )
    
    finished = torch.zeros(batch_size, dtype=torch.bool, device=device)
    
    for step in range(max_length - 1):
        logits = model.generate_step(encoder_output, decoder_input, cross_mask)
        
        # Apply temperature
        logits = logits / temperature
        
        # Sort logits
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        sorted_probs = F.softmax(sorted_logits, dim=-1)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
        
        # Find cutoff
        sorted_indices_to_remove = cumulative_probs > p
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = 0
        
        # Set filtered tokens to -inf
        sorted_logits[sorted_indices_to_remove] = float('-inf')
        
        # Restore original order
        logits = torch.zeros_like(sorted_logits)
        logits.scatter_(-1, sorted_indices, sorted_logits)
        
        # Sample
        probs = F.softmax(logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)
        
        # Replace with PAD for finished
        next_token = torch.where(
            finished.unsqueeze(-1),
            torch.full_like(next_token, tokenizer.pad_id),
            next_token
        )
        
        decoder_input = torch.cat([decoder_input, next_token], dim=1)
        finished = finished | (next_token.squeeze(-1) == tokenizer.eos_id)
        
        if finished.all():
            break
    
    return decoder_input


# ============================================================================
# HIGH-LEVEL INTERFACE
# ============================================================================

def generate_summary(
    model: nn.Module,
    tokenizer,
    text: str,
    device: torch.device,
    max_length: int = 64,
    method: str = 'greedy',
    **kwargs
) -> str:
    """
    Generate summary for input text.
    
    Args:
        model: MiniT5_MedSum model
        tokenizer: Tokenizer
        text: Input text to summarize
        device: Device
        max_length: Maximum output length
        method: Decoding method ('greedy', 'beam', 'top_k', 'top_p')
        **kwargs: Additional arguments for decoding method
        
    Returns:
        Generated summary text
    """
    model.eval()
    
    # Encode input
    encoder_input_ids = tokenizer.encode(
        text,
        max_length=128,
        add_bos=False,
        add_eos=True,
        padding=True,
        truncation=True
    )
    encoder_input_ids = torch.tensor([encoder_input_ids], dtype=torch.long, device=device)
    
    # Generate based on method
    with torch.no_grad():
        if method == 'greedy':
            output_ids = greedy_decode(
                model, encoder_input_ids, tokenizer, device,
                max_length=max_length,
                temperature=kwargs.get('temperature', 1.0)
            )
        elif method == 'beam':
            output_ids = beam_search_decode(
                model, encoder_input_ids, tokenizer, device,
                max_length=max_length,
                num_beams=kwargs.get('num_beams', 4),
                length_penalty=kwargs.get('length_penalty', 1.0)
            )
        elif method == 'top_k':
            output_ids = top_k_sampling(
                model, encoder_input_ids, tokenizer, device,
                max_length=max_length,
                k=kwargs.get('k', 50),
                temperature=kwargs.get('temperature', 1.0)
            )
        elif method == 'top_p':
            output_ids = top_p_sampling(
                model, encoder_input_ids, tokenizer, device,
                max_length=max_length,
                p=kwargs.get('p', 0.9),
                temperature=kwargs.get('temperature', 1.0)
            )
        else:
            raise ValueError(f"Unknown decoding method: {method}")
    
    # Decode output
    summary = tokenizer.decode(output_ids[0].tolist(), skip_special_tokens=True)
    
    return summary


class Summarizer:
    """
    High-level summarization interface.
    
    Usage:
        summarizer = Summarizer(model, tokenizer, device)
        summary = summarizer.summarize("Input text here...")
    """
    
    def __init__(
        self,
        model: nn.Module,
        tokenizer,
        device: torch.device,
        max_input_length: int = 128,
        max_output_length: int = 64
    ):
        """
        Initialize summarizer.
        
        Args:
            model: MiniT5_MedSum model
            tokenizer: Tokenizer
            device: Device
            max_input_length: Maximum input length
            max_output_length: Maximum output length
        """
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.max_input_length = max_input_length
        self.max_output_length = max_output_length
        
        self.model.eval()
    
    def summarize(
        self,
        text: str,
        method: str = 'greedy',
        **kwargs
    ) -> str:
        """
        Summarize input text.
        
        Args:
            text: Input text
            method: Decoding method
            **kwargs: Additional arguments
            
        Returns:
            Generated summary
        """
        return generate_summary(
            self.model,
            self.tokenizer,
            text,
            self.device,
            max_length=self.max_output_length,
            method=method,
            **kwargs
        )
    
    def summarize_batch(
        self,
        texts: List[str],
        method: str = 'greedy',
        **kwargs
    ) -> List[str]:
        """
        Summarize batch of texts.
        
        Args:
            texts: List of input texts
            method: Decoding method
            **kwargs: Additional arguments
            
        Returns:
            List of summaries
        """
        return [self.summarize(text, method, **kwargs) for text in texts]
    
    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str,
        tokenizer_path: str,
        device: torch.device = None
    ) -> 'Summarizer':
        """
        Create summarizer from saved checkpoint.
        
        Args:
            checkpoint_path: Path to model checkpoint
            tokenizer_path: Path to tokenizer
            device: Device (auto-detected if None)
            
        Returns:
            Summarizer instance
        """
        from model_t5.minit5_model import MiniT5_MedSum
        from model_t5.utils_seq2seq import load_tokenizer
        
        if device is None:
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load tokenizer
        tokenizer = load_tokenizer(tokenizer_path)
        
        # Load model
        checkpoint = torch.load(checkpoint_path, map_location=device)
        config = checkpoint['config']
        
        model = MiniT5_MedSum(**config)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(device)
        model.eval()
        
        return cls(model, tokenizer, device)


# ============================================================================
# DEMO
# ============================================================================

def demo():
    """Demonstration of summarization capabilities."""
    print("\n" + "="*60)
    print("MiniT5-MedSum SUMMARIZATION DEMO")
    print("="*60)
    
    # Check if model exists
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_path = os.path.join(project_root, 'artifacts', 'medSum_models', 'minit5_medSum.pt')
    tokenizer_path = os.path.join(project_root, 'artifacts', 'tokenizer.json')
    
    if not os.path.exists(model_path):
        print(f"\nModel not found at {model_path}")
        print("Please train the model first with: python train_t5_medsum.py")
        return
    
    if not os.path.exists(tokenizer_path):
        print(f"\nTokenizer not found at {tokenizer_path}")
        return
    
    # Load summarizer
    print("\nLoading model...")
    summarizer = Summarizer.from_checkpoint(model_path, tokenizer_path)
    print("✓ Model loaded!")
    
    # Test inputs
    test_inputs = [
        "Hypertension is a chronic condition where the blood pressure in the arteries is persistently elevated. It requires lifestyle modifications including reduced salt intake, regular exercise, and maintaining healthy weight. In many cases, medication may also be required to control blood pressure effectively.",
        
        "Type 2 diabetes is a metabolic disorder characterized by high blood sugar levels due to insulin resistance. Management includes dietary modifications, regular physical activity, weight management, and medication when necessary. Regular monitoring of blood glucose levels is essential.",
        
        "Asthma is a chronic respiratory condition characterized by inflammation and narrowing of the airways. Symptoms include wheezing, shortness of breath, chest tightness, and coughing. Treatment typically involves inhaled medications to control inflammation and open airways.",
    ]
    
    # Generate summaries with different methods
    print("\n" + "-"*60)
    
    for i, text in enumerate(test_inputs, 1):
        print(f"\nInput {i}:")
        print(f"  {text[:100]}...")
        
        print("\n  Greedy decoding:")
        summary = summarizer.summarize(text, method='greedy')
        print(f"    {summary}")
        
        print("\n  Top-k sampling (k=50):")
        summary = summarizer.summarize(text, method='top_k', k=50, temperature=0.8)
        print(f"    {summary}")
        
        print("\n" + "-"*60)
    
    print("\n✓ Demo complete!")


if __name__ == "__main__":
    demo()
