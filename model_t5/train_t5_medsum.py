"""
Training Script for MiniT5-MedSum Medical Summarization Model.

Features:
- Complete training loop with teacher forcing
- Validation with loss and evaluation metrics
- ROUGE-1, ROUGE-2, ROUGE-L, BLEU scoring
- Loss curve plotting
- Model checkpointing
- Gradient clipping

Usage:
    python train_t5_medsum.py
"""

import os
import sys
import json
import time
import math
import argparse
from datetime import datetime
from typing import Dict, List, Tuple, Optional

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model_t5.minit5_model import MiniT5_MedSum, create_minit5_medsum
from model_t5.utils_seq2seq import (
    load_tokenizer,
    create_dataloaders,
    save_model,
    save_training_history,
    set_seed,
    get_device,
    count_parameters
)
from model_t5.summarize_text import generate_summary


# ============================================================================
# EVALUATION METRICS
# ============================================================================

def compute_rouge_scores(predictions: List[str], references: List[str]) -> Dict[str, float]:
    """
    Compute ROUGE scores for predictions vs references.
    
    Uses simple token overlap for ROUGE calculation.
    
    Args:
        predictions: List of predicted summaries
        references: List of reference summaries
        
    Returns:
        Dictionary with rouge1, rouge2, rougeL scores
    """
    rouge1_scores = []
    rouge2_scores = []
    rougeL_scores = []
    
    for pred, ref in zip(predictions, references):
        # Tokenize
        pred_tokens = pred.lower().split()
        ref_tokens = ref.lower().split()
        
        if len(ref_tokens) == 0:
            continue
        
        # ROUGE-1 (unigram overlap)
        pred_set = set(pred_tokens)
        ref_set = set(ref_tokens)
        overlap = len(pred_set & ref_set)
        
        precision = overlap / len(pred_set) if len(pred_set) > 0 else 0
        recall = overlap / len(ref_set) if len(ref_set) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        rouge1_scores.append(f1)
        
        # ROUGE-2 (bigram overlap)
        pred_bigrams = set(zip(pred_tokens[:-1], pred_tokens[1:])) if len(pred_tokens) > 1 else set()
        ref_bigrams = set(zip(ref_tokens[:-1], ref_tokens[1:])) if len(ref_tokens) > 1 else set()
        
        if len(ref_bigrams) > 0:
            overlap2 = len(pred_bigrams & ref_bigrams)
            precision2 = overlap2 / len(pred_bigrams) if len(pred_bigrams) > 0 else 0
            recall2 = overlap2 / len(ref_bigrams)
            f1_2 = 2 * precision2 * recall2 / (precision2 + recall2) if (precision2 + recall2) > 0 else 0
            rouge2_scores.append(f1_2)
        
        # ROUGE-L (longest common subsequence)
        lcs_len = _lcs_length(pred_tokens, ref_tokens)
        precisionL = lcs_len / len(pred_tokens) if len(pred_tokens) > 0 else 0
        recallL = lcs_len / len(ref_tokens) if len(ref_tokens) > 0 else 0
        f1_L = 2 * precisionL * recallL / (precisionL + recallL) if (precisionL + recallL) > 0 else 0
        rougeL_scores.append(f1_L)
    
    return {
        'rouge1': np.mean(rouge1_scores) if rouge1_scores else 0.0,
        'rouge2': np.mean(rouge2_scores) if rouge2_scores else 0.0,
        'rougeL': np.mean(rougeL_scores) if rougeL_scores else 0.0
    }


def _lcs_length(x: List[str], y: List[str]) -> int:
    """Compute length of longest common subsequence."""
    m, n = len(x), len(y)
    if m == 0 or n == 0:
        return 0
    
    # Use DP
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if x[i-1] == y[j-1]:
                dp[i][j] = dp[i-1][j-1] + 1
            else:
                dp[i][j] = max(dp[i-1][j], dp[i][j-1])
    
    return dp[m][n]


def compute_bleu_score(predictions: List[str], references: List[str], max_n: int = 4) -> float:
    """
    Compute BLEU score for predictions vs references.
    
    Args:
        predictions: List of predicted summaries
        references: List of reference summaries
        max_n: Maximum n-gram order
        
    Returns:
        BLEU score
    """
    total_precision = [0.0] * max_n
    total_counts = [0] * max_n
    
    for pred, ref in zip(predictions, references):
        pred_tokens = pred.lower().split()
        ref_tokens = ref.lower().split()
        
        for n in range(1, max_n + 1):
            if len(pred_tokens) >= n:
                # Get n-grams
                pred_ngrams = _get_ngrams(pred_tokens, n)
                ref_ngrams = _get_ngrams(ref_tokens, n)
                
                # Count matches with clipping
                ref_counts = {}
                for ng in ref_ngrams:
                    ref_counts[ng] = ref_counts.get(ng, 0) + 1
                
                matches = 0
                for ng in pred_ngrams:
                    if ref_counts.get(ng, 0) > 0:
                        matches += 1
                        ref_counts[ng] -= 1
                
                if len(pred_ngrams) > 0:
                    total_precision[n-1] += matches / len(pred_ngrams)
                    total_counts[n-1] += 1
    
    # Compute geometric mean
    precisions = []
    for i in range(max_n):
        if total_counts[i] > 0:
            precisions.append(total_precision[i] / total_counts[i])
        else:
            precisions.append(0.0)
    
    # Geometric mean
    if all(p > 0 for p in precisions):
        log_precision = sum(np.log(p) for p in precisions) / max_n
        bleu = np.exp(log_precision)
    else:
        bleu = 0.0
    
    # Brevity penalty
    total_pred_len = sum(len(p.split()) for p in predictions)
    total_ref_len = sum(len(r.split()) for r in references)
    
    if total_pred_len > 0 and total_ref_len > 0:
        bp = min(1.0, np.exp(1 - total_ref_len / total_pred_len))
        bleu *= bp
    
    return bleu


def _get_ngrams(tokens: List[str], n: int) -> List[tuple]:
    """Get n-grams from token list."""
    return [tuple(tokens[i:i+n]) for i in range(len(tokens) - n + 1)]


# ============================================================================
# TRAINING FUNCTIONS
# ============================================================================

def train_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    optimizer: optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    gradient_clip: float = 1.0
) -> float:
    """
    Train for one epoch.
    
    Args:
        model: MiniT5_MedSum model
        train_loader: Training data loader
        optimizer: Optimizer
        criterion: Loss function
        device: Device to train on
        gradient_clip: Max gradient norm
        
    Returns:
        Average training loss
    """
    model.train()
    total_loss = 0.0
    num_batches = 0
    
    for batch_idx, batch in enumerate(train_loader):
        # Move to device
        encoder_ids = batch['encoder_input_ids'].to(device)
        decoder_ids = batch['decoder_input_ids'].to(device)
        target_ids = batch['target_ids'].to(device)
        
        # Forward pass
        optimizer.zero_grad()
        logits = model(encoder_ids, decoder_ids)
        
        # Reshape for loss: [batch * seq_len, vocab_size]
        batch_size, seq_len, vocab_size = logits.shape
        logits_flat = logits.view(-1, vocab_size)
        targets_flat = target_ids.view(-1)
        
        # Compute loss
        loss = criterion(logits_flat, targets_flat)
        
        # Backward pass
        loss.backward()
        
        # Gradient clipping
        if gradient_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
        
        # Update weights
        optimizer.step()
        
        total_loss += loss.item()
        num_batches += 1
        
        # Progress
        if (batch_idx + 1) % 50 == 0:
            avg_loss = total_loss / num_batches
            print(f"    Batch {batch_idx + 1}/{len(train_loader)}, Loss: {avg_loss:.4f}")
    
    return total_loss / num_batches


def validate(
    model: nn.Module,
    val_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    tokenizer,
    num_samples: int = 100
) -> Tuple[float, Dict[str, float]]:
    """
    Validate model and compute metrics.
    
    Args:
        model: MiniT5_MedSum model
        val_loader: Validation data loader
        criterion: Loss function
        device: Device
        tokenizer: Tokenizer for decoding
        num_samples: Number of samples for metric computation
        
    Returns:
        Tuple of (average loss, metrics dict)
    """
    model.eval()
    total_loss = 0.0
    num_batches = 0
    
    predictions = []
    references = []
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(val_loader):
            encoder_ids = batch['encoder_input_ids'].to(device)
            decoder_ids = batch['decoder_input_ids'].to(device)
            target_ids = batch['target_ids'].to(device)
            
            # Forward pass
            logits = model(encoder_ids, decoder_ids)
            
            # Compute loss
            batch_size, seq_len, vocab_size = logits.shape
            logits_flat = logits.view(-1, vocab_size)
            targets_flat = target_ids.view(-1)
            loss = criterion(logits_flat, targets_flat)
            
            total_loss += loss.item()
            num_batches += 1
            
            # Generate predictions for metrics (only first batch or limited samples)
            if len(predictions) < num_samples:
                # Get predicted tokens (greedy)
                pred_tokens = logits.argmax(dim=-1)  # [batch, seq_len]
                
                for i in range(min(batch_size, num_samples - len(predictions))):
                    pred_text = tokenizer.decode(pred_tokens[i].tolist())
                    ref_text = batch['summaries'][i]
                    predictions.append(pred_text)
                    references.append(ref_text)
    
    avg_loss = total_loss / num_batches
    
    # Compute metrics
    rouge_scores = compute_rouge_scores(predictions, references)
    bleu_score = compute_bleu_score(predictions, references)
    
    metrics = {
        'val_loss': avg_loss,
        'rouge1': rouge_scores['rouge1'],
        'rouge2': rouge_scores['rouge2'],
        'rougeL': rouge_scores['rougeL'],
        'bleu': bleu_score
    }
    
    return avg_loss, metrics


def generate_examples(
    model: nn.Module,
    tokenizer,
    device: torch.device,
    examples: List[str],
    max_length: int = 64
) -> List[str]:
    """
    Generate summaries for example inputs.
    
    Args:
        model: MiniT5_MedSum model
        tokenizer: Tokenizer
        device: Device
        examples: List of input texts
        max_length: Maximum output length
        
    Returns:
        List of generated summaries
    """
    model.eval()
    summaries = []
    
    for text in examples:
        summary = generate_summary(
            model, tokenizer, text, device,
            max_length=max_length,
            method='greedy'
        )
        summaries.append(summary)
    
    return summaries


# ============================================================================
# PLOTTING
# ============================================================================

def plot_training_curves(
    history: Dict[str, List],
    save_path: str
):
    """
    Plot and save training curves.
    
    Args:
        history: Training history dictionary
        save_path: Path to save plot
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    # Loss curve
    ax1 = axes[0, 0]
    ax1.plot(epochs, history['train_loss'], 'b-', label='Train Loss', linewidth=2)
    ax1.plot(epochs, history['val_loss'], 'r-', label='Val Loss', linewidth=2)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training and Validation Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # ROUGE scores
    ax2 = axes[0, 1]
    ax2.plot(epochs, history['rouge1'], 'g-', label='ROUGE-1', linewidth=2)
    ax2.plot(epochs, history['rouge2'], 'b-', label='ROUGE-2', linewidth=2)
    ax2.plot(epochs, history['rougeL'], 'r-', label='ROUGE-L', linewidth=2)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('F1 Score')
    ax2.set_title('ROUGE Scores')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # BLEU score
    ax3 = axes[1, 0]
    ax3.plot(epochs, history['bleu'], 'purple', linewidth=2)
    ax3.set_xlabel('Epoch')
    ax3.set_ylabel('BLEU Score')
    ax3.set_title('BLEU Score')
    ax3.grid(True, alpha=0.3)
    
    # Learning rate (if tracked)
    ax4 = axes[1, 1]
    if 'lr' in history:
        ax4.plot(epochs, history['lr'], 'orange', linewidth=2)
        ax4.set_xlabel('Epoch')
        ax4.set_ylabel('Learning Rate')
        ax4.set_title('Learning Rate Schedule')
    else:
        # Show text summary
        ax4.axis('off')
        summary_text = f"""
Training Summary
================
Final Train Loss: {history['train_loss'][-1]:.4f}
Final Val Loss: {history['val_loss'][-1]:.4f}
Best ROUGE-1: {max(history['rouge1']):.4f}
Best ROUGE-L: {max(history['rougeL']):.4f}
Best BLEU: {max(history['bleu']):.4f}
        """
        ax4.text(0.5, 0.5, summary_text, transform=ax4.transAxes,
                fontsize=12, verticalalignment='center',
                horizontalalignment='center', family='monospace')
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Create directory if needed
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"✓ Training curves saved to {save_path}")


# ============================================================================
# MAIN TRAINING FUNCTION
# ============================================================================

def train_model(
    # Paths
    train_path: str = "data/processed/summarization_train.jsonl",
    val_path: str = "data/processed/summarization_val.jsonl",
    test_path: str = "data/processed/summarization_test.jsonl",
    tokenizer_path: str = "artifacts/tokenizer.json",
    model_save_path: str = "artifacts/medSum_models/minit5_medSum.pt",
    history_save_path: str = "artifacts/medSum_models/training_history.json",
    plot_save_path: str = "artifacts/medSum_models/loss_curve.png",
    
    # Model config (larger model: 256-dim, 8 heads, 1024 FFN)
    d_model: int = 256,
    num_encoder_layers: int = 2,
    num_decoder_layers: int = 2,
    num_heads: int = 8,
    d_ff: int = 1024,
    max_encoder_len: int = 128,
    max_decoder_len: int = 64,
    dropout: float = 0.15,
    
    # Training config (40 epochs with LR scheduling)
    batch_size: int = 16,
    epochs: int = 40,
    learning_rate: float = 5e-4,
    min_lr: float = 1e-5,
    warmup_epochs: int = 3,
    weight_decay: float = 0.01,
    gradient_clip: float = 1.0,
    seed: int = 42,
    
    # Misc
    num_workers: int = 0
):
    """
    Main training function for MiniT5-MedSum (Improved Version).
    
    Improvements:
    - Larger model: 256-dim embeddings, 8 attention heads, 1024 FFN
    - Learning rate scheduling: warmup + cosine decay
    - Extended training: 40 epochs
    
    Args:
        train_path: Path to training data
        val_path: Path to validation data
        test_path: Path to test data
        tokenizer_path: Path to tokenizer
        model_save_path: Path to save model
        history_save_path: Path to save history
        plot_save_path: Path to save loss plot
        d_model: Model dimension (default: 256)
        num_encoder_layers: Number of encoder layers
        num_decoder_layers: Number of decoder layers
        num_heads: Number of attention heads (default: 8)
        d_ff: Feed-forward dimension (default: 1024)
        max_encoder_len: Maximum encoder length
        max_decoder_len: Maximum decoder length
        dropout: Dropout rate (default: 0.15)
        batch_size: Batch size
        epochs: Number of epochs (default: 40)
        learning_rate: Peak learning rate (default: 5e-4)
        min_lr: Minimum learning rate after decay (default: 1e-5)
        warmup_epochs: Number of warmup epochs (default: 3)
        weight_decay: Weight decay
        gradient_clip: Gradient clipping threshold
        seed: Random seed
        num_workers: Number of data loading workers
    """
    print("\n" + "="*70)
    print("MiniT5-MedSum TRAINING (IMPROVED)")
    print("="*70)
    
    # Set seed
    set_seed(seed)
    print(f"Random seed: {seed}")
    
    # Device
    device = get_device()
    print(f"Device: {device}")
    
    # Get project root
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    
    # Load tokenizer
    print("\n[1/6] Loading tokenizer...")
    tokenizer_full_path = os.path.join(project_root, tokenizer_path)
    tokenizer = load_tokenizer(tokenizer_full_path)
    print(f"  Vocabulary size: {tokenizer.vocab_size}")
    print(f"  PAD ID: {tokenizer.pad_id}, BOS ID: {tokenizer.bos_id}, EOS ID: {tokenizer.eos_id}")
    
    # Load data
    print("\n[2/6] Loading datasets...")
    train_full_path = os.path.join(project_root, train_path)
    val_full_path = os.path.join(project_root, val_path)
    test_full_path = os.path.join(project_root, test_path)
    
    train_loader, val_loader, test_loader = create_dataloaders(
        train_full_path, val_full_path, test_full_path,
        tokenizer,
        batch_size=batch_size,
        max_encoder_len=max_encoder_len,
        max_decoder_len=max_decoder_len,
        num_workers=num_workers
    )
    print(f"  Train batches: {len(train_loader)}")
    print(f"  Val batches: {len(val_loader)}")
    print(f"  Test batches: {len(test_loader)}")
    
    # Create model
    print("\n[3/6] Creating model...")
    model = create_minit5_medsum(
        vocab_size=tokenizer.vocab_size,
        pad_token_id=tokenizer.pad_id,
        d_model=d_model,
        num_encoder_layers=num_encoder_layers,
        num_decoder_layers=num_decoder_layers,
        num_heads=num_heads,
        d_ff=d_ff,
        max_encoder_len=max_encoder_len,
        max_decoder_len=max_decoder_len,
        dropout=dropout
    ).to(device)
    
    print(f"  Model: MiniT5_MedSum")
    print(f"  Parameters: {count_parameters(model):,}")
    print(f"  Config: {model.get_config()}")
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_id)
    optimizer = optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay
    )
    
    # Learning rate scheduler: warmup + cosine decay
    def lr_lambda(epoch):
        """Warmup for first warmup_epochs, then cosine decay to min_lr."""
        if epoch < warmup_epochs:
            # Linear warmup
            return (epoch + 1) / warmup_epochs
        else:
            # Cosine decay from learning_rate to min_lr
            progress = (epoch - warmup_epochs) / max(1, epochs - warmup_epochs)
            cosine_decay = 0.5 * (1 + math.cos(math.pi * progress))
            # Scale to go from 1.0 down to min_lr/learning_rate
            min_factor = min_lr / learning_rate
            return min_factor + (1 - min_factor) * cosine_decay
    
    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    
    print(f"  Optimizer: AdamW (lr={learning_rate}, weight_decay={weight_decay})")
    print(f"  Scheduler: Warmup ({warmup_epochs} epochs) + Cosine Decay (min_lr={min_lr})")
    print(f"  Loss: CrossEntropyLoss (ignore_index={tokenizer.pad_id})")
    
    # Training history
    history = {
        'train_loss': [],
        'val_loss': [],
        'rouge1': [],
        'rouge2': [],
        'rougeL': [],
        'bleu': [],
        'lr': []  # Track learning rate for plotting
    }
    
    best_val_loss = float('inf')
    best_epoch = 0
    
    # Example inputs for demonstration
    example_inputs = [
        "Hypertension is a chronic condition where the blood pressure in the arteries is persistently elevated. It requires lifestyle modifications and often medication. Risk factors include obesity, lack of exercise, and high salt intake.",
        "Diabetes mellitus is a metabolic disease characterized by high blood sugar levels over a prolonged period. Type 2 diabetes is the most common form and is largely preventable through healthy diet and exercise.",
        "Asthma is a respiratory condition marked by spasms in the bronchi of the lungs, causing difficulty in breathing. It usually results from an allergic reaction or other forms of hypersensitivity.",
        "Arthritis is inflammation of one or more joints, causing pain and stiffness that can worsen with age. The most common types are osteoarthritis and rheumatoid arthritis.",
        "Migraine is a neurological condition characterized by intense, debilitating headaches. Symptoms may include nausea, vomiting, and sensitivity to light and sound."
    ]
    
    # Training loop
    print("\n[4/6] Starting training...")
    print("-" * 70)
    
    start_time = time.time()
    
    for epoch in range(1, epochs + 1):
        epoch_start = time.time()
        
        print(f"\nEpoch {epoch}/{epochs}")
        
        # Train
        train_loss = train_epoch(
            model, train_loader, optimizer, criterion,
            device, gradient_clip
        )
        
        # Validate
        val_loss, metrics = validate(
            model, val_loader, criterion, device, tokenizer
        )
        
        # Get current learning rate and step scheduler
        current_lr = optimizer.param_groups[0]['lr']
        scheduler.step()
        
        epoch_time = time.time() - epoch_start
        
        # Update history
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['rouge1'].append(metrics['rouge1'])
        history['rouge2'].append(metrics['rouge2'])
        history['rougeL'].append(metrics['rougeL'])
        history['bleu'].append(metrics['bleu'])
        history['lr'].append(current_lr)
        
        # Print epoch summary
        print(f"  Train Loss: {train_loss:.4f}")
        print(f"  Val Loss:   {val_loss:.4f}")
        print(f"  ROUGE-1:    {metrics['rouge1']:.4f}")
        print(f"  ROUGE-2:    {metrics['rouge2']:.4f}")
        print(f"  ROUGE-L:    {metrics['rougeL']:.4f}")
        print(f"  BLEU:       {metrics['bleu']:.4f}")
        print(f"  LR:         {current_lr:.2e}")
        print(f"  Time:       {epoch_time:.1f}s")
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            
            save_model(
                model,
                os.path.join(project_root, model_save_path),
                optimizer=optimizer,
                epoch=epoch,
                train_loss=train_loss,
                val_loss=val_loss,
                config=model.get_config()
            )
            print(f"  ★ New best model saved!")
    
    total_time = time.time() - start_time
    
    print("\n" + "-" * 70)
    print(f"Training completed in {total_time/60:.1f} minutes")
    print(f"Best model: Epoch {best_epoch} (Val Loss: {best_val_loss:.4f})")
    
    # Save training history
    print("\n[5/6] Saving training history and plots...")
    save_training_history(
        history,
        os.path.join(project_root, history_save_path)
    )
    
    plot_training_curves(
        history,
        os.path.join(project_root, plot_save_path)
    )
    
    # Generate example summaries
    print("\n[6/6] Generating example summaries...")
    print("-" * 70)
    
    summaries = generate_examples(model, tokenizer, device, example_inputs)
    
    for i, (inp, summ) in enumerate(zip(example_inputs, summaries), 1):
        print(f"\nExample {i}:")
        print(f"  Input: {inp[:100]}...")
        print(f"  Output: {summ}")
    
    # Final evaluation on test set
    print("\n" + "=" * 70)
    print("FINAL TEST SET EVALUATION")
    print("=" * 70)
    
    test_loss, test_metrics = validate(
        model, test_loader, criterion, device, tokenizer, num_samples=200
    )
    
    print(f"\nTest Loss:  {test_loss:.4f}")
    print(f"ROUGE-1:    {test_metrics['rouge1']:.4f}")
    print(f"ROUGE-2:    {test_metrics['rouge2']:.4f}")
    print(f"ROUGE-L:    {test_metrics['rougeL']:.4f}")
    print(f"BLEU:       {test_metrics['bleu']:.4f}")
    
    # Save final metrics
    final_metrics = {
        'test_loss': test_loss,
        'test_rouge1': test_metrics['rouge1'],
        'test_rouge2': test_metrics['rouge2'],
        'test_rougeL': test_metrics['rougeL'],
        'test_bleu': test_metrics['bleu'],
        'best_val_loss': best_val_loss,
        'best_epoch': best_epoch,
        'total_params': count_parameters(model),
        'training_time_minutes': total_time / 60
    }
    
    metrics_path = os.path.join(
        project_root,
        os.path.dirname(model_save_path),
        'final_metrics.json'
    )
    with open(metrics_path, 'w') as f:
        json.dump(final_metrics, f, indent=2)
    print(f"\n✓ Final metrics saved to {metrics_path}")
    
    print("\n" + "=" * 70)
    print("✓ TRAINING COMPLETE!")
    print("=" * 70)
    
    return model, history


# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train MiniT5-MedSum model (Improved)")
    
    # Model config
    parser.add_argument('--d_model', type=int, default=256, help='Model dimension')
    parser.add_argument('--num_heads', type=int, default=8, help='Number of attention heads')
    parser.add_argument('--d_ff', type=int, default=1024, help='Feed-forward dimension')
    parser.add_argument('--dropout', type=float, default=0.15, help='Dropout rate')
    
    # Training config
    parser.add_argument('--epochs', type=int, default=40, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size')
    parser.add_argument('--lr', type=float, default=5e-4, help='Peak learning rate')
    parser.add_argument('--min_lr', type=float, default=1e-5, help='Minimum learning rate')
    parser.add_argument('--warmup_epochs', type=int, default=3, help='Warmup epochs')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    
    args = parser.parse_args()
    
    train_model(
        d_model=args.d_model,
        num_heads=args.num_heads,
        d_ff=args.d_ff,
        dropout=args.dropout,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        min_lr=args.min_lr,
        warmup_epochs=args.warmup_epochs,
        seed=args.seed
    )
