"""
Visualization Utilities
Plotting attention heatmaps, score distributions, confusion matrices, etc.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Optional, List, Tuple
import torch
from pathlib import Path


def plot_attention_heatmap(attention_weights: np.ndarray,
                           x_labels: Optional[List[str]] = None,
                           y_labels: Optional[List[str]] = None,
                           title: str = "Attention Heatmap",
                           save_path: Optional[str] = None,
                           figsize: Tuple[int, int] = (12, 8)):
    """
    Plot cross-modal attention heatmap

    Args:
        attention_weights: [query_len, key_len] attention matrix
        x_labels: Labels for x-axis (keys)
        y_labels: Labels for y-axis (queries)
        title: Plot title
        save_path: Path to save figure
        figsize: Figure size
    """
    plt.figure(figsize=figsize)

    # Plot heatmap
    sns.heatmap(attention_weights,
                cmap='YlOrRd',
                xticklabels=x_labels if x_labels else False,
                yticklabels=y_labels if y_labels else False,
                cbar_kws={'label': 'Attention Weight'})

    plt.title(title, fontsize=14, fontweight='bold')
    plt.xlabel('Keys', fontsize=12)
    plt.ylabel('Queries', fontsize=12)
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved attention heatmap to {save_path}")

    plt.close()


def plot_score_distribution(predictions: np.ndarray,
                            targets: np.ndarray,
                            title: str = "Score Distribution",
                            save_path: Optional[str] = None,
                            figsize: Tuple[int, int] = (14, 6)):
    """
    Plot predicted vs ground truth score distributions

    Args:
        predictions: Predicted scores
        targets: Ground truth scores
        title: Plot title
        save_path: Path to save figure
        figsize: Figure size
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize)

    # Score bins (0, 0.5, 1, ..., 10)
    bins = np.arange(0, 10.5, 0.5)

    # Plot 1: Histograms
    axes[0].hist(targets, bins=bins, alpha=0.6, label='Ground Truth', color='blue', edgecolor='black')
    axes[0].hist(predictions, bins=bins, alpha=0.6, label='Predictions', color='red', edgecolor='black')
    axes[0].set_xlabel('Score', fontsize=12)
    axes[0].set_ylabel('Frequency', fontsize=12)
    axes[0].set_title('Score Distribution Comparison', fontsize=13, fontweight='bold')
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # Plot 2: Scatter plot
    axes[1].scatter(targets, predictions, alpha=0.5, s=20)
    axes[1].plot([0, 10], [0, 10], 'r--', linewidth=2, label='Perfect Prediction')
    axes[1].set_xlabel('Ground Truth Score', fontsize=12)
    axes[1].set_ylabel('Predicted Score', fontsize=12)
    axes[1].set_title('Prediction vs Ground Truth', fontsize=13, fontweight='bold')
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    axes[1].set_xlim(0, 10)
    axes[1].set_ylim(0, 10)

    plt.suptitle(title, fontsize=15, fontweight='bold', y=1.02)
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved score distribution to {save_path}")

    plt.close()


def plot_confusion_matrix(predictions: np.ndarray,
                          targets: np.ndarray,
                          title: str = "Confusion Matrix",
                          save_path: Optional[str] = None,
                          figsize: Tuple[int, int] = (12, 10),
                          normalize: bool = True):
    """
    Plot confusion matrix for rounded scores

    Args:
        predictions: Predicted scores
        targets: Ground truth scores
        title: Plot title
        save_path: Path to save figure
        figsize: Figure size
        normalize: Whether to normalize by row (true class)
    """
    from sklearn.metrics import confusion_matrix

    # Round scores to nearest 0.5
    pred_rounded = np.round(predictions * 2) / 2
    target_rounded = np.round(targets * 2) / 2

    # Score bins
    score_bins = np.arange(0, 10.5, 0.5)

    # Compute confusion matrix
    cm = confusion_matrix(target_rounded, pred_rounded, labels=score_bins)

    # Normalize if requested
    if normalize:
        cm = cm.astype('float') / (cm.sum(axis=1, keepdims=True) + 1e-10)

    plt.figure(figsize=figsize)

    # Plot
    sns.heatmap(cm,
                annot=False,  # Too many cells for annotation
                fmt='.2f' if normalize else 'd',
                cmap='Blues',
                xticklabels=[f'{s:.1f}' for s in score_bins],
                yticklabels=[f'{s:.1f}' for s in score_bins],
                cbar_kws={'label': 'Proportion' if normalize else 'Count'})

    plt.xlabel('Predicted Score', fontsize=12)
    plt.ylabel('True Score', fontsize=12)
    plt.title(title + (' (Normalized)' if normalize else ''), fontsize=14, fontweight='bold')
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved confusion matrix to {save_path}")

    plt.close()


def plot_training_curves(train_losses: List[float],
                         val_losses: List[float],
                         metrics: Optional[dict] = None,
                         title: str = "Training Curves",
                         save_path: Optional[str] = None,
                         figsize: Tuple[int, int] = (14, 5)):
    """
    Plot training and validation curves

    Args:
        train_losses: List of training losses per epoch
        val_losses: List of validation losses per epoch
        metrics: Dictionary of additional metrics to plot (e.g., {'accuracy': [...], 'f1': [...]})
        title: Plot title
        save_path: Path to save figure
        figsize: Figure size
    """
    epochs = range(1, len(train_losses) + 1)

    # Determine number of subplots
    n_plots = 1 + (len(metrics) if metrics else 0)
    fig, axes = plt.subplots(1, min(n_plots, 3), figsize=figsize)

    if n_plots == 1:
        axes = [axes]

    # Plot 1: Loss curves
    axes[0].plot(epochs, train_losses, 'b-', label='Train Loss', linewidth=2)
    axes[0].plot(epochs, val_losses, 'r-', label='Val Loss', linewidth=2)
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Loss', fontsize=12)
    axes[0].set_title('Loss Curves', fontsize=13, fontweight='bold')
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # Plot additional metrics
    if metrics and len(axes) > 1:
        for idx, (metric_name, metric_values) in enumerate(list(metrics.items())[:min(2, len(axes)-1)], 1):
            axes[idx].plot(epochs, metric_values, 'g-', linewidth=2)
            axes[idx].set_xlabel('Epoch', fontsize=12)
            axes[idx].set_ylabel(metric_name.capitalize(), fontsize=12)
            axes[idx].set_title(f'{metric_name.capitalize()} Curve', fontsize=13, fontweight='bold')
            axes[idx].grid(alpha=0.3)

    plt.suptitle(title, fontsize=15, fontweight='bold', y=1.02)
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved training curves to {save_path}")

    plt.close()


def plot_per_score_metrics(per_score_f1: dict,
                           per_score_counts: dict,
                           title: str = "Per-Score F1 Scores",
                           save_path: Optional[str] = None,
                           figsize: Tuple[int, int] = (14, 6)):
    """
    Plot per-score F1 scores with sample counts

    Args:
        per_score_f1: Dictionary {score: f1_score}
        per_score_counts: Dictionary {score: count}
        title: Plot title
        save_path: Path to save figure
        figsize: Figure size
    """
    scores = sorted(per_score_f1.keys())
    f1_values = [per_score_f1[s] for s in scores]
    counts = [per_score_counts[s] for s in scores]

    fig, ax1 = plt.subplots(figsize=figsize)

    # Plot F1 scores
    color = 'tab:blue'
    ax1.set_xlabel('Score', fontsize=12)
    ax1.set_ylabel('F1 Score', color=color, fontsize=12)
    ax1.bar(scores, f1_values, alpha=0.7, color=color, label='F1 Score')
    ax1.tick_params(axis='y', labelcolor=color)
    ax1.set_ylim(0, 1.1)
    ax1.grid(alpha=0.3)

    # Plot sample counts on secondary y-axis
    ax2 = ax1.twinx()
    color = 'tab:red'
    ax2.set_ylabel('Sample Count', color=color, fontsize=12)
    ax2.plot(scores, counts, color=color, marker='o', linewidth=2, markersize=6, label='Sample Count')
    ax2.tick_params(axis='y', labelcolor=color)

    plt.title(title, fontsize=14, fontweight='bold')

    # Combined legend
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper right')

    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved per-score metrics to {save_path}")

    plt.close()


def plot_error_analysis(predictions: np.ndarray,
                        targets: np.ndarray,
                        title: str = "Error Analysis",
                        save_path: Optional[str] = None,
                        figsize: Tuple[int, int] = (14, 6)):
    """
    Plot error distribution and analysis

    Args:
        predictions: Predicted scores
        targets: Ground truth scores
        title: Plot title
        save_path: Path to save figure
        figsize: Figure size
    """
    errors = predictions - targets

    fig, axes = plt.subplots(1, 2, figsize=figsize)

    # Plot 1: Error histogram
    axes[0].hist(errors, bins=40, edgecolor='black', alpha=0.7)
    axes[0].axvline(x=0, color='r', linestyle='--', linewidth=2, label='Zero Error')
    axes[0].set_xlabel('Prediction Error', fontsize=12)
    axes[0].set_ylabel('Frequency', fontsize=12)
    axes[0].set_title('Error Distribution', fontsize=13, fontweight='bold')
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # Plot 2: Error vs true score
    axes[1].scatter(targets, errors, alpha=0.5, s=20)
    axes[1].axhline(y=0, color='r', linestyle='--', linewidth=2)
    axes[1].set_xlabel('True Score', fontsize=12)
    axes[1].set_ylabel('Prediction Error', fontsize=12)
    axes[1].set_title('Error vs True Score', fontsize=13, fontweight='bold')
    axes[1].grid(alpha=0.3)

    plt.suptitle(title, fontsize=15, fontweight='bold', y=1.02)
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved error analysis to {save_path}")

    plt.close()


if __name__ == "__main__":
    print("=== Testing Visualization ===\n")

    # Generate fake data
    np.random.seed(42)
    targets = np.random.uniform(0, 10, 200)
    predictions = targets + np.random.normal(0, 0.8, 200)  # Add noise
    predictions = np.clip(predictions, 0, 10)

    # Test score distribution
    print("1. Plotting score distribution...")
    plot_score_distribution(predictions, targets,
                           save_path="test_score_dist.png")

    # Test confusion matrix
    print("2. Plotting confusion matrix...")
    plot_confusion_matrix(predictions, targets,
                         save_path="test_confusion.png")

    # Test training curves
    print("3. Plotting training curves...")
    train_losses = [2.0, 1.5, 1.2, 1.0, 0.9, 0.8, 0.75, 0.7]
    val_losses = [2.1, 1.6, 1.3, 1.1, 1.0, 0.95, 0.92, 0.9]
    metrics = {'accuracy': [0.5, 0.6, 0.65, 0.7, 0.72, 0.74, 0.75, 0.76]}
    plot_training_curves(train_losses, val_losses, metrics,
                        save_path="test_training_curves.png")

    # Test attention heatmap
    print("4. Plotting attention heatmap...")
    attention = np.random.rand(10, 30)  # 10 audio chunks x 30 text tokens
    plot_attention_heatmap(attention,
                          title="Text-to-Audio Attention",
                          save_path="test_attention.png")

    # Test per-score metrics
    print("5. Plotting per-score metrics...")
    per_score_f1 = {i*0.5: np.random.uniform(0.3, 0.9) for i in range(21)}
    per_score_counts = {i*0.5: np.random.randint(5, 50) for i in range(21)}
    plot_per_score_metrics(per_score_f1, per_score_counts,
                          save_path="test_per_score.png")

    # Test error analysis
    print("6. Plotting error analysis...")
    plot_error_analysis(predictions, targets,
                       save_path="test_error_analysis.png")

    print("\n✅ All visualizations tested successfully!")
    print("Check the generated PNG files.")
