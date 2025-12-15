"""
Text Generation Script for MiniGPT-MedLM.

Autoregressive generation with multiple sampling strategies:
- Greedy decoding
- Top-k sampling  
- Temperature sampling
"""

import torch
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))
sys.path.append(str(Path(__file__).parent.parent))

from gpt_model import MiniGPT_MedLM
from step2_tokenizer import Tokenizer


# ============================================================================
# GENERATION FUNCTIONS
# ============================================================================

def generate_greedy(
    model: MiniGPT_MedLM,
    tokenizer: Tokenizer,
    prompt: str,
    max_new_tokens: int = 50,
    device: torch.device = None,
    repetition_penalty: float = 1.0,
    no_repeat_ngram_size: int = 0
) -> str:
    """
    Greedy decoding: always select most likely token.
    
    Args:
        model: Trained model
        tokenizer: Tokenizer
        prompt: Starting text
        max_new_tokens: Number of tokens to generate
        device: Device to run on
    
    Returns:
        Generated text
    """
    if device is None:
        device = next(model.parameters()).device
    model.eval()
    # Tokenize prompt
    tokens = tokenizer.encode(prompt, add_cls=False, pad=False)
    input_ids = torch.tensor([tokens], device=device)
    generated = input_ids.clone()
    with torch.no_grad():
        for _ in range(max_new_tokens):
            input_crop = generated if generated.size(1) <= model.max_seq_len else generated[:, -model.max_seq_len:]
            logits = model(input_crop)
            logits = logits[:, -1, :]
            # Repetition penalty
            if repetition_penalty != 1.0:
                for token_id in set(generated[0].tolist()):
                    logits[0, token_id] /= repetition_penalty
            # N-gram blocking
            if no_repeat_ngram_size > 0 and generated.size(1) >= no_repeat_ngram_size:
                ngram = tuple(generated[0, -no_repeat_ngram_size+1:].tolist())
                ngrams = set()
                for i in range(generated.size(1) - no_repeat_ngram_size + 1):
                    ngrams.add(tuple(generated[0, i:i+no_repeat_ngram_size].tolist()))
                for token_id in range(logits.size(-1)):
                    if ngram + (token_id,) in ngrams:
                        logits[0, token_id] = float('-inf')
            next_token = logits.argmax(dim=-1, keepdim=True)
            generated = torch.cat([generated, next_token], dim=1)
            if hasattr(tokenizer, 'eos_id') and next_token.item() == tokenizer.eos_id:
                break
    generated_tokens = generated[0].cpu().tolist()
    return tokenizer.decode(generated_tokens)


def generate_top_k(
    model: MiniGPT_MedLM,
    tokenizer: Tokenizer,
    prompt: str,
    max_new_tokens: int = 50,
    temperature: float = 1.0,
    top_k: int = 50,
    device: torch.device = None,
    repetition_penalty: float = 1.0,
    no_repeat_ngram_size: int = 0
) -> str:
    """
    Top-k sampling: sample from k most likely tokens.
    
    Args:
        model: Trained model
        tokenizer: Tokenizer
        prompt: Starting text
        max_new_tokens: Number of tokens to generate
        temperature: Sampling temperature (lower = more deterministic)
        top_k: Number of top tokens to consider
        device: Device to run on
    
    Returns:
        Generated text
    """
    if device is None:
        device = next(model.parameters()).device
    
    # Tokenize prompt
    tokens = tokenizer.encode(prompt, add_cls=False, pad=False)
    input_ids = torch.tensor([tokens], device=device)
    
    model.eval()
    generated = input_ids.clone()
    with torch.no_grad():
        for _ in range(max_new_tokens):
            input_crop = generated if generated.size(1) <= model.max_seq_len else generated[:, -model.max_seq_len:]
            logits = model(input_crop)[:, -1, :]
            # Repetition penalty
            if repetition_penalty != 1.0:
                for token_id in set(generated[0].tolist()):
                    logits[0, token_id] /= repetition_penalty
            # N-gram blocking
            if no_repeat_ngram_size > 0 and generated.size(1) >= no_repeat_ngram_size:
                ngram = tuple(generated[0, -no_repeat_ngram_size+1:].tolist())
                ngrams = set()
                for i in range(generated.size(1) - no_repeat_ngram_size + 1):
                    ngrams.add(tuple(generated[0, i:i+no_repeat_ngram_size].tolist()))
                for token_id in range(logits.size(-1)):
                    if ngram + (token_id,) in ngrams:
                        logits[0, token_id] = float('-inf')
            logits = logits / temperature
            topk = min(top_k, logits.size(-1))
            topk_logits, topk_indices = torch.topk(logits, topk)
            probs = torch.softmax(topk_logits, dim=-1)
            next_token = topk_indices[0, torch.multinomial(probs, 1)]
            next_token = next_token.view(1, 1)
            generated = torch.cat([generated, next_token], dim=1)
            if hasattr(tokenizer, 'eos_id') and next_token.item() == tokenizer.eos_id:
                break
    generated_tokens = generated[0].cpu().tolist()
    return tokenizer.decode(generated_tokens)


def generate_nucleus(
    model: MiniGPT_MedLM,
    tokenizer: Tokenizer,
    prompt: str,
    max_new_tokens: int = 50,
    temperature: float = 1.0,
    top_p: float = 0.9,
    device: torch.device = None,
    repetition_penalty: float = 1.0,
    no_repeat_ngram_size: int = 0
) -> str:
    """
    Nucleus (top-p) sampling: sample from smallest set with cumulative probability > p.
    
    Args:
        model: Trained model
        tokenizer: Tokenizer
        prompt: Starting text
        max_new_tokens: Number of tokens to generate
        temperature: Sampling temperature
        top_p: Cumulative probability threshold
        device: Device to run on
    
    Returns:
        Generated text
    """
    if device is None:
        device = next(model.parameters()).device
    
    model.eval()
    
    # Tokenize prompt
    tokens = tokenizer.encode(prompt, add_cls=False, pad=False)
    input_ids = torch.tensor([tokens], device=device)
    
    model.eval()
    generated = input_ids.clone()
    with torch.no_grad():
        for _ in range(max_new_tokens):
            input_crop = generated if generated.size(1) <= model.max_seq_len else generated[:, -model.max_seq_len:]
            logits = model(input_crop)[:, -1, :]
            # Repetition penalty
            if repetition_penalty != 1.0:
                for token_id in set(generated[0].tolist()):
                    logits[0, token_id] /= repetition_penalty
            # N-gram blocking
            if no_repeat_ngram_size > 0 and generated.size(1) >= no_repeat_ngram_size:
                ngram = tuple(generated[0, -no_repeat_ngram_size+1:].tolist())
                ngrams = set()
                for i in range(generated.size(1) - no_repeat_ngram_size + 1):
                    ngrams.add(tuple(generated[0, i:i+no_repeat_ngram_size].tolist()))
                for token_id in range(logits.size(-1)):
                    if ngram + (token_id,) in ngrams:
                        logits[0, token_id] = float('-inf')
            logits = logits / temperature
            probs = torch.softmax(logits, dim=-1)
            sorted_probs, sorted_indices = torch.sort(probs, descending=True, dim=-1)
            cumsum_probs = torch.cumsum(sorted_probs, dim=-1)
            sorted_indices_to_remove = cumsum_probs > top_p
            sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
            sorted_indices_to_remove[..., 0] = 0
            indices_to_remove = sorted_indices[sorted_indices_to_remove]
            logits[0, indices_to_remove] = float('-inf')
            probs = torch.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            generated = torch.cat([generated, next_token], dim=1)
            if hasattr(tokenizer, 'eos_id') and next_token.item() == tokenizer.eos_id:
                break
    generated_tokens = generated[0].cpu().tolist()
    return tokenizer.decode(generated_tokens)


# ============================================================================
# DEMO
# ============================================================================

def demo_generation():
    """Demo different generation strategies."""
    print("="*80)
    print("MiniGPT-MedLM TEXT GENERATION DEMO")
    print("="*80)
    
    # Load tokenizer
    print("\n1. Loading tokenizer...")
    tokenizer = Tokenizer.load('artifacts/tokenizer.json')
    print(f"   ✓ Loaded (vocab size: {tokenizer.vocab_size()})")
    
    # Load model
    print("\n2. Loading model...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    model_path = 'artifacts/medLM_models/miniGPT_medLM.pt'
    
    model = MiniGPT_MedLM(
        vocab_size=tokenizer.vocab_size(),
        d_model=128,
        num_heads=4,
        num_layers=2,
        ffn_dim=512,
        max_seq_len=128
    ).to(device)
    
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    print(f"   ✓ Loaded from {model_path}")
    
    # Test prompts
    prompts = [
        "Diabetes is a condition",
        "Treatment options include",
        "Symptoms may include"
    ]
    
    import argparse
    parser = argparse.ArgumentParser(description="MiniGPT-MedLM Generation Demo")
    parser.add_argument('--max_new_tokens', type=int, default=30, help='Number of tokens to generate')
    parser.add_argument('--temperature', type=float, default=1.0, help='Sampling temperature')
    parser.add_argument('--top_k', type=int, default=50, help='Top-k for sampling')
    parser.add_argument('--top_p', type=float, default=0.9, help='Top-p for nucleus sampling')
    parser.add_argument('--repetition_penalty', type=float, default=1.2, help='Repetition penalty (>1.0 discourages repeats)')
    parser.add_argument('--no_repeat_ngram_size', type=int, default=3, help='No repeat n-gram size (0 disables)')
    args = parser.parse_args()
    print(f"\n[INFO] Generation settings: max_new_tokens={args.max_new_tokens}, temperature={args.temperature}, top_k={args.top_k}, top_p={args.top_p}, repetition_penalty={args.repetition_penalty}, no_repeat_ngram_size={args.no_repeat_ngram_size}")
    # Generate with different strategies
    for prompt in prompts:
        print("\n" + "="*80)
        print(f"PROMPT: \"{prompt}\"")
        print("="*80)
        # Greedy
        print("\n[GREEDY DECODING]")
        text_greedy = generate_greedy(
            model, tokenizer, prompt, max_new_tokens=args.max_new_tokens, device=device,
            repetition_penalty=args.repetition_penalty, no_repeat_ngram_size=args.no_repeat_ngram_size)
        print(text_greedy)
        # Top-k
        print(f"\n[TOP-K SAMPLING (k={args.top_k}, temp={args.temperature})]")
        text_topk = generate_top_k(
            model, tokenizer, prompt, max_new_tokens=args.max_new_tokens, temperature=args.temperature, top_k=args.top_k, device=device,
            repetition_penalty=args.repetition_penalty, no_repeat_ngram_size=args.no_repeat_ngram_size)
        print(text_topk)
        # Nucleus
        print(f"\n[NUCLEUS SAMPLING (p={args.top_p}, temp={args.temperature})]")
        text_nucleus = generate_nucleus(
            model, tokenizer, prompt, max_new_tokens=args.max_new_tokens, temperature=args.temperature, top_p=args.top_p, device=device,
            repetition_penalty=args.repetition_penalty, no_repeat_ngram_size=args.no_repeat_ngram_size)
        print(text_nucleus)
    
    print("\n" + "="*80)
    print("✓ Generation demo complete!")
    print("="*80)


if __name__ == "__main__":
    demo_generation()
