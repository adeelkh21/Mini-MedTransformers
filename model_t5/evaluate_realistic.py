"""
Realistic Evaluation for MiniT5-MedSum.

This script evaluates the model using ACTUAL autoregressive generation
instead of teacher-forced predictions, giving realistic performance metrics.

The training validation uses teacher forcing which inflates metrics.
This evaluation uses greedy/beam search decoding for realistic scores.
"""

import os
import sys
import json
import torch
from typing import List, Dict, Tuple

# Add project root to path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from model_t5.utils_seq2seq import load_tokenizer, load_model
from model_t5.summarize_text import greedy_decode, beam_search_decode
from model_t5.train_t5_medsum import compute_rouge_scores, compute_bleu_score
from model_t5.minit5_model import MiniT5_MedSum


def load_test_data(test_path: str) -> List[Dict]:
    """Load test data from JSONL file."""
    examples = []
    with open(test_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                examples.append(json.loads(line))
    return examples


def generate_summary(
    model,
    tokenizer,
    text: str,
    device: torch.device,
    max_encoder_len: int = 128,
    max_decoder_len: int = 64,
    method: str = "greedy"
) -> str:
    """Generate summary using actual autoregressive decoding."""
    model.eval()
    
    # Tokenize input
    tokens = tokenizer.encode(text)[:max_encoder_len]
    
    # Pad to max length
    if len(tokens) < max_encoder_len:
        tokens = tokens + [tokenizer.pad_id] * (max_encoder_len - len(tokens))
    
    encoder_ids = torch.tensor([tokens], device=device)
    
    with torch.no_grad():
        if method == "greedy":
            output_ids = greedy_decode(
                model, encoder_ids, 
                tokenizer=tokenizer,
                device=device,
                max_length=max_decoder_len
            )
        elif method == "beam":
            output_ids = beam_search_decode(
                model, encoder_ids,
                tokenizer=tokenizer,
                device=device,
                max_length=max_decoder_len,
                beam_size=3
            )
        else:
            raise ValueError(f"Unknown method: {method}")
    
    # Decode output
    summary = tokenizer.decode(output_ids[0].tolist())
    return summary


def evaluate_realistic(
    model_path: str = "artifacts/medSum_models/minit5_medSum.pt",
    tokenizer_path: str = "artifacts/tokenizer.json",
    test_path: str = "data/processed/summarization_test.jsonl",
    method: str = "greedy",
    num_samples: int = None,  # None = all samples
    verbose: bool = True
) -> Dict[str, float]:
    """
    Evaluate model with realistic autoregressive generation.
    
    Args:
        model_path: Path to saved model
        tokenizer_path: Path to tokenizer
        test_path: Path to test data
        method: "greedy" or "beam"
        num_samples: Number of samples to evaluate (None = all)
        verbose: Print progress and examples
        
    Returns:
        Dictionary of metrics
    """
    print("\n" + "=" * 70)
    print("REALISTIC EVALUATION (Autoregressive Generation)")
    print("=" * 70)
    
    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Method: {method}")
    
    # Load tokenizer
    tokenizer_full = os.path.join(project_root, tokenizer_path)
    tokenizer = load_tokenizer(tokenizer_full)
    print(f"Tokenizer loaded: vocab_size={tokenizer.vocab_size}")
    
    # Load model
    model_full = os.path.join(project_root, model_path)
    model, checkpoint = load_model(MiniT5_MedSum, model_full, device=device)
    model.eval()
    
    config = checkpoint.get('config', {})
    print(f"Model loaded: {sum(p.numel() for p in model.parameters()):,} parameters")
    print(f"Trained for {checkpoint.get('epoch', '?')} epochs")
    
    # Load test data
    test_full = os.path.join(project_root, test_path)
    test_data = load_test_data(test_full)
    
    if num_samples:
        test_data = test_data[:num_samples]
    
    print(f"Test samples: {len(test_data)}")
    print("-" * 70)
    
    # Generate predictions
    predictions = []
    references = []
    
    for i, example in enumerate(test_data):
        input_text = example['answer']
        reference = example['summary']
        
        # Generate with actual autoregressive decoding
        prediction = generate_summary(
            model, tokenizer, input_text, device,
            max_encoder_len=config.get('max_encoder_len', 128),
            max_decoder_len=config.get('max_decoder_len', 64),
            method=method
        )
        
        predictions.append(prediction)
        references.append(reference)
        
        # Progress
        if verbose and (i + 1) % 50 == 0:
            print(f"  Generated {i + 1}/{len(test_data)} summaries...")
    
    print(f"\n✓ Generated {len(predictions)} summaries")
    
    # Compute metrics
    print("\nComputing metrics...")
    rouge_scores = compute_rouge_scores(predictions, references)
    bleu_score = compute_bleu_score(predictions, references)
    
    metrics = {
        'rouge1': rouge_scores['rouge1'],
        'rouge2': rouge_scores['rouge2'],
        'rougeL': rouge_scores['rougeL'],
        'bleu': bleu_score
    }
    
    # Print results
    print("\n" + "=" * 70)
    print("REALISTIC METRICS")
    print("=" * 70)
    print(f"ROUGE-1:  {metrics['rouge1']:.4f}")
    print(f"ROUGE-2:  {metrics['rouge2']:.4f}")
    print(f"ROUGE-L:  {metrics['rougeL']:.4f}")
    print(f"BLEU:     {metrics['bleu']:.4f}")
    
    # Show examples
    if verbose:
        print("\n" + "=" * 70)
        print("EXAMPLE OUTPUTS")
        print("=" * 70)
        
        for i in range(min(5, len(predictions))):
            print(f"\n--- Example {i+1} ---")
            print(f"INPUT:      {test_data[i]['answer'][:100]}...")
            print(f"REFERENCE:  {references[i]}")
            print(f"PREDICTED:  {predictions[i]}")
    
    # Save realistic metrics
    metrics_path = os.path.join(
        project_root, 
        "artifacts/medSum_models/realistic_metrics.json"
    )
    
    results = {
        'method': method,
        'num_samples': len(test_data),
        'metrics': metrics,
        'note': 'Evaluated with actual autoregressive generation, not teacher forcing'
    }
    
    with open(metrics_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n✓ Metrics saved to {metrics_path}")
    
    # Compare with teacher-forced metrics
    tf_metrics_path = os.path.join(
        project_root,
        "artifacts/medSum_models/final_metrics.json"
    )
    
    if os.path.exists(tf_metrics_path):
        with open(tf_metrics_path) as f:
            tf_metrics = json.load(f)
        
        print("\n" + "=" * 70)
        print("COMPARISON: Teacher-Forced vs Realistic")
        print("=" * 70)
        print(f"{'Metric':<12} {'Teacher-Forced':<18} {'Realistic':<18} {'Difference':<12}")
        print("-" * 60)
        
        for metric in ['rouge1', 'rouge2', 'rougeL', 'bleu']:
            tf_key = f'test_{metric}'
            tf_val = tf_metrics.get(tf_key, 0)
            real_val = metrics[metric]
            diff = real_val - tf_val
            print(f"{metric.upper():<12} {tf_val:<18.4f} {real_val:<18.4f} {diff:+.4f}")
    
    return metrics


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Realistic evaluation of MiniT5-MedSum")
    parser.add_argument('--method', type=str, default='greedy', choices=['greedy', 'beam'],
                        help='Decoding method')
    parser.add_argument('--samples', type=int, default=None,
                        help='Number of samples (default: all)')
    parser.add_argument('--quiet', action='store_true',
                        help='Reduce output verbosity')
    
    args = parser.parse_args()
    
    evaluate_realistic(
        method=args.method,
        num_samples=args.samples,
        verbose=not args.quiet
    )
