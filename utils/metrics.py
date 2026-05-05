"""
Evaluation Metrics for ESL Scoring System
Includes MSE, MAE, RMSE, Correlation, F1, and per-score accuracy
"""

import numpy as np
import torch
from scipy import stats
from sklearn.metrics import mean_squared_error, mean_absolute_error, f1_score, accuracy_score, confusion_matrix
from typing import Dict, List, Tuple
import pandas as pd


def compute_mse(predictions: np.ndarray, targets: np.ndarray) -> float:
    """Mean Squared Error"""
    return mean_squared_error(targets, predictions)


def compute_mae(predictions: np.ndarray, targets: np.ndarray) -> float:
    """Mean Absolute Error"""
    return mean_absolute_error(targets, predictions)


def compute_rmse(predictions: np.ndarray, targets: np.ndarray) -> float:
    """Root Mean Squared Error"""
    return np.sqrt(mean_squared_error(targets, predictions))


def compute_spearman_correlation(predictions: np.ndarray, targets: np.ndarray) -> float:
    """
    Spearman rank correlation coefficient
    Measures monotonic relationship between predictions and targets
    """
    if len(predictions) < 2:
        return 0.0
    correlation, pvalue = stats.spearmanr(predictions, targets)
    return correlation if not np.isnan(correlation) else 0.0


def compute_pearson_correlation(predictions: np.ndarray, targets: np.ndarray) -> float:
    """
    Pearson correlation coefficient
    Measures linear relationship between predictions and targets
    """
    if len(predictions) < 2:
        return 0.0
    correlation, pvalue = stats.pearsonr(predictions, targets)
    return correlation if not np.isnan(correlation) else 0.0


def round_to_half(scores: np.ndarray) -> np.ndarray:
    """Round scores to nearest 0.5"""
    return np.round(scores * 2) / 2


def compute_per_score_metrics(predictions: np.ndarray, targets: np.ndarray) -> Dict:
    """
    Compute F1 score and accuracy for each score level
    Useful for detecting bias towards certain scores
    """
    # Round to nearest 0.5
    pred_rounded = round_to_half(predictions)
    target_rounded = round_to_half(targets)

    # Get unique scores
    unique_scores = np.unique(np.concatenate([pred_rounded, target_rounded]))
    unique_scores = unique_scores[(unique_scores >= 0) & (unique_scores <= 10)]

    per_score_f1 = {}
    per_score_accuracy = {}
    per_score_counts = {}

    for score in unique_scores:
        # Binary classification: this score vs others
        pred_binary = (pred_rounded == score).astype(int)
        target_binary = (target_rounded == score).astype(int)

        # F1 score
        if target_binary.sum() > 0:
            f1 = f1_score(target_binary, pred_binary, zero_division=0)
            per_score_f1[score] = f1
        else:
            per_score_f1[score] = 0.0

        # Accuracy for this score (how many correctly predicted)
        correct = (pred_binary & target_binary).sum()
        total = target_binary.sum()
        per_score_accuracy[score] = correct / total if total > 0 else 0.0
        per_score_counts[score] = int(total)

    return {
        'per_score_f1': per_score_f1,
        'per_score_accuracy': per_score_accuracy,
        'per_score_counts': per_score_counts
    }


def compute_exact_match_accuracy(predictions: np.ndarray, targets: np.ndarray) -> float:
    """
    Compute exact match accuracy (predictions match targets exactly when rounded to 0.5)
    """
    pred_rounded = round_to_half(predictions)
    target_rounded = round_to_half(targets)
    return accuracy_score(target_rounded, pred_rounded)


def compute_within_margin_accuracy(predictions: np.ndarray, targets: np.ndarray, margin=0.5) -> float:
    """
    Compute accuracy within a margin (e.g., prediction within ±0.5 of target)
    """
    abs_errors = np.abs(predictions - targets)
    within_margin = (abs_errors <= margin).mean()
    return within_margin


def compute_confusion_matrix(predictions: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """
    Compute confusion matrix for rounded scores
    """
    pred_rounded = round_to_half(predictions)
    target_rounded = round_to_half(targets)

    # Get score bins (0, 0.5, 1, ..., 10)
    score_bins = np.arange(0, 10.5, 0.5)

    return confusion_matrix(target_rounded, pred_rounded, labels=score_bins)


def compute_score_distribution_kl(predictions: np.ndarray, targets: np.ndarray) -> float:
    """
    Compute KL divergence between predicted and target score distributions
    Measures how different the distributions are
    """
    # Round scores
    pred_rounded = round_to_half(predictions)
    target_rounded = round_to_half(targets)

    # Get score bins
    score_bins = np.arange(0, 10.5, 0.5)

    # Compute distributions
    pred_dist, _ = np.histogram(pred_rounded, bins=np.append(score_bins, 10.5))
    target_dist, _ = np.histogram(target_rounded, bins=np.append(score_bins, 10.5))

    # Normalize to probabilities (add small epsilon to avoid log(0))
    epsilon = 1e-10
    pred_dist = (pred_dist + epsilon) / (pred_dist.sum() + epsilon * len(pred_dist))
    target_dist = (target_dist + epsilon) / (target_dist.sum() + epsilon * len(target_dist))

    # KL divergence
    kl_div = np.sum(target_dist * np.log(target_dist / pred_dist))

    return kl_div


def compute_all_metrics(predictions: np.ndarray, targets: np.ndarray) -> Dict:
    """
    Compute all evaluation metrics

    Args:
        predictions: Array of predicted scores
        targets: Array of ground truth scores

    Returns:
        Dictionary containing all metrics
    """
    # Convert to numpy if torch tensors
    if isinstance(predictions, torch.Tensor):
        predictions = predictions.cpu().numpy()
    if isinstance(targets, torch.Tensor):
        targets = targets.cpu().numpy()

    # Flatten if needed
    predictions = predictions.flatten()
    targets = targets.flatten()

    # Basic regression metrics
    mse = compute_mse(predictions, targets)
    mae = compute_mae(predictions, targets)
    rmse = compute_rmse(predictions, targets)

    # Correlation metrics
    spearman = compute_spearman_correlation(predictions, targets)
    pearson = compute_pearson_correlation(predictions, targets)

    # Classification metrics
    exact_match = compute_exact_match_accuracy(predictions, targets)
    within_05 = compute_within_margin_accuracy(predictions, targets, margin=0.5)
    within_10 = compute_within_margin_accuracy(predictions, targets, margin=1.0)

    # Per-score metrics
    per_score_metrics = compute_per_score_metrics(predictions, targets)

    # Distribution metrics
    kl_divergence = compute_score_distribution_kl(predictions, targets)

    # Aggregate per-score F1 (macro average)
    macro_f1 = np.mean(list(per_score_metrics['per_score_f1'].values()))

    # Weighted F1 (by score frequency)
    weighted_f1 = 0.0
    total_count = sum(per_score_metrics['per_score_counts'].values())
    for score, f1 in per_score_metrics['per_score_f1'].items():
        count = per_score_metrics['per_score_counts'][score]
        weighted_f1 += f1 * (count / total_count)

    return {
        # Regression metrics
        'mse': float(mse),
        'mae': float(mae),
        'rmse': float(rmse),

        # Correlation metrics
        'spearman_correlation': float(spearman),
        'pearson_correlation': float(pearson),

        # Classification metrics
        'exact_match_accuracy': float(exact_match),
        'within_0.5_accuracy': float(within_05),
        'within_1.0_accuracy': float(within_10),

        # F1 scores
        'macro_f1': float(macro_f1),
        'weighted_f1': float(weighted_f1),

        # Distribution metrics
        'kl_divergence': float(kl_divergence),

        # Detailed per-score metrics
        'per_score_f1': per_score_metrics['per_score_f1'],
        'per_score_accuracy': per_score_metrics['per_score_accuracy'],
        'per_score_counts': per_score_metrics['per_score_counts']
    }


def print_metrics(metrics: Dict, title="Evaluation Metrics"):
    """
    Pretty print metrics
    """
    print(f"\n{'='*60}")
    print(f"{title:^60}")
    print(f"{'='*60}")

    # Regression metrics
    print(f"\n📊 Regression Metrics:")
    print(f"  MSE:  {metrics['mse']:.4f}")
    print(f"  MAE:  {metrics['mae']:.4f}")
    print(f"  RMSE: {metrics['rmse']:.4f}")

    # Correlation
    print(f"\n🔗 Correlation:")
    print(f"  Spearman: {metrics['spearman_correlation']:.4f}")
    print(f"  Pearson:  {metrics['pearson_correlation']:.4f}")

    # Classification
    print(f"\n✅ Classification Accuracy:")
    print(f"  Exact Match:      {metrics['exact_match_accuracy']:.4f}")
    print(f"  Within ±0.5:      {metrics['within_0.5_accuracy']:.4f}")
    print(f"  Within ±1.0:      {metrics['within_1.0_accuracy']:.4f}")

    # F1 scores
    print(f"\n🎯 F1 Scores:")
    print(f"  Macro F1:    {metrics['macro_f1']:.4f}")
    print(f"  Weighted F1: {metrics['weighted_f1']:.4f}")

    # Distribution
    print(f"\n📈 Distribution:")
    print(f"  KL Divergence: {metrics['kl_divergence']:.4f}")

    # Per-score breakdown (top 5 and bottom 5 F1 scores)
    print(f"\n🔍 Per-Score F1 (Best 5):")
    per_score_f1 = metrics['per_score_f1']
    sorted_scores = sorted(per_score_f1.items(), key=lambda x: x[1], reverse=True)
    for score, f1 in sorted_scores[:5]:
        count = metrics['per_score_counts'][score]
        print(f"  Score {score:4.1f}: F1={f1:.4f} (n={count})")

    print(f"\n🔍 Per-Score F1 (Worst 5):")
    for score, f1 in sorted_scores[-5:]:
        count = metrics['per_score_counts'][score]
        print(f"  Score {score:4.1f}: F1={f1:.4f} (n={count})")

    print(f"\n{'='*60}\n")


def create_metrics_dataframe(metrics: Dict) -> pd.DataFrame:
    """
    Create a pandas DataFrame from metrics for easy logging/saving
    """
    data = {
        'MSE': [metrics['mse']],
        'MAE': [metrics['mae']],
        'RMSE': [metrics['rmse']],
        'Spearman': [metrics['spearman_correlation']],
        'Pearson': [metrics['pearson_correlation']],
        'Exact_Match': [metrics['exact_match_accuracy']],
        'Within_0.5': [metrics['within_0.5_accuracy']],
        'Within_1.0': [metrics['within_1.0_accuracy']],
        'Macro_F1': [metrics['macro_f1']],
        'Weighted_F1': [metrics['weighted_f1']],
        'KL_Div': [metrics['kl_divergence']]
    }
    return pd.DataFrame(data)


if __name__ == "__main__":
    # Test metrics
    print("=== Testing Metrics ===")

    # Generate fake predictions and targets
    np.random.seed(42)
    targets = np.random.uniform(0, 10, 100)
    predictions = targets + np.random.normal(0, 0.5, 100)  # Add some noise
    predictions = np.clip(predictions, 0, 10)

    # Compute metrics
    metrics = compute_all_metrics(predictions, targets)

    # Print metrics
    print_metrics(metrics, title="Test Metrics")

    # Create DataFrame
    df = create_metrics_dataframe(metrics)
    print("\nMetrics DataFrame:")
    print(df)

    print("\n✅ Metrics module tested successfully!")
