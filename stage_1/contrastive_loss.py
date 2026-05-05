"""
Contrastive Loss for Stage 1: Text-Audio Alignment
Implements InfoNCE loss for CLIP-style contrastive learning
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class InfoNCELoss(nn.Module):
    """
    InfoNCE (Noise Contrastive Estimation) Loss
    Used for contrastive learning to align text and audio representations

    Reference: https://arxiv.org/abs/1807.03748
    """

    def __init__(self, temperature=0.07, use_hard_negatives=True):
        """
        Args:
            temperature: Temperature parameter for softmax (default: 0.07)
            use_hard_negatives: Whether to use hard negative mining
        """
        super().__init__()
        self.temperature = temperature
        self.use_hard_negatives = use_hard_negatives

    def forward(self, text_embeddings, audio_embeddings):
        """
        Compute bidirectional InfoNCE loss

        Args:
            text_embeddings: [batch_size, embedding_dim] - L2 normalized text embeddings
            audio_embeddings: [batch_size, embedding_dim] - L2 normalized audio embeddings

        Returns:
            loss: Scalar loss value
            metrics: Dictionary with additional metrics (accuracy, etc.)
        """
        batch_size = text_embeddings.size(0)
        device = text_embeddings.device

        # Compute cosine similarity matrix [batch, batch]
        # Since embeddings are L2-normalized, dot product = cosine similarity
        logits = torch.matmul(text_embeddings, audio_embeddings.T) / self.temperature

        # Labels: positive pairs are on the diagonal
        # For each text, the corresponding audio is at the same index
        labels = torch.arange(batch_size, device=device)

        # Text-to-Audio loss (each text retrieves its audio)
        loss_t2a = F.cross_entropy(logits, labels)

        # Audio-to-Text loss (each audio retrieves its text)
        loss_a2t = F.cross_entropy(logits.T, labels)

        # Bidirectional loss (average of both directions)
        loss = (loss_t2a + loss_a2t) / 2.0

        # Compute retrieval accuracy for monitoring
        with torch.no_grad():
            # Text-to-Audio accuracy
            pred_t2a = logits.argmax(dim=1)
            acc_t2a = (pred_t2a == labels).float().mean()

            # Audio-to-Text accuracy
            pred_a2t = logits.T.argmax(dim=1)
            acc_a2t = (pred_a2t == labels).float().mean()

            # Average accuracy
            acc = (acc_t2a + acc_a2t) / 2.0

        metrics = {
            'loss_t2a': loss_t2a.item(),
            'loss_a2t': loss_a2t.item(),
            'acc_t2a': acc_t2a.item(),
            'acc_a2t': acc_a2t.item(),
            'acc': acc.item()
        }

        return loss, metrics


class HardNegativeInfoNCELoss(nn.Module):
    """
    InfoNCE Loss with hard negative mining
    Focuses on difficult negative samples (similar scores but different candidates)
    """

    def __init__(self, temperature=0.07, hard_negative_weight=2.0):
        """
        Args:
            temperature: Temperature for softmax
            hard_negative_weight: Weight for hard negatives in loss computation
        """
        super().__init__()
        self.temperature = temperature
        self.hard_negative_weight = hard_negative_weight

    def forward(self, text_embeddings, audio_embeddings, scores):
        """
        Compute InfoNCE loss with hard negatives

        Args:
            text_embeddings: [batch_size, embedding_dim]
            audio_embeddings: [batch_size, embedding_dim]
            scores: [batch_size] - ground truth scores for identifying hard negatives

        Returns:
            loss: Scalar loss
            metrics: Dictionary with metrics
        """
        batch_size = text_embeddings.size(0)
        device = text_embeddings.device

        # Compute similarity matrix
        logits = torch.matmul(text_embeddings, audio_embeddings.T) / self.temperature

        # Identify hard negatives (samples with similar scores)
        # Score difference matrix [batch, batch]
        score_diff = torch.abs(scores.unsqueeze(1) - scores.unsqueeze(0))

        # Hard negatives: different samples (i != j) with small score difference (<= 0.5)
        hard_negative_mask = (score_diff <= 0.5) & (torch.eye(batch_size, device=device) == 0)

        # Apply hard negative weighting
        weighted_logits = logits.clone()
        weighted_logits = torch.where(
            hard_negative_mask,
            logits * self.hard_negative_weight,
            logits
        )

        # Standard InfoNCE loss with weighted logits
        labels = torch.arange(batch_size, device=device)

        loss_t2a = F.cross_entropy(weighted_logits, labels)
        loss_a2t = F.cross_entropy(weighted_logits.T, labels)

        loss = (loss_t2a + loss_a2t) / 2.0

        # Compute metrics
        with torch.no_grad():
            pred_t2a = logits.argmax(dim=1)
            acc_t2a = (pred_t2a == labels).float().mean()

            pred_a2t = logits.T.argmax(dim=1)
            acc_a2t = (pred_a2t == labels).float().mean()

            acc = (acc_t2a + acc_a2t) / 2.0

            # Count hard negatives
            num_hard_negatives = hard_negative_mask.sum().item() / batch_size

        metrics = {
            'loss_t2a': loss_t2a.item(),
            'loss_a2t': loss_a2t.item(),
            'acc_t2a': acc_t2a.item(),
            'acc_a2t': acc_a2t.item(),
            'acc': acc.item(),
            'num_hard_negatives': num_hard_negatives
        }

        return loss, metrics


class SupConLoss(nn.Module):
    """
    Supervised Contrastive Loss
    Groups samples with same score as positives

    Reference: https://arxiv.org/abs/2004.11362
    """

    def __init__(self, temperature=0.07, score_margin=0.5):
        """
        Args:
            temperature: Temperature parameter
            score_margin: Score difference to consider as same class (e.g., 0.5)
        """
        super().__init__()
        self.temperature = temperature
        self.score_margin = score_margin

    def forward(self, text_embeddings, audio_embeddings, scores):
        """
        Compute supervised contrastive loss

        Args:
            text_embeddings: [batch_size, embedding_dim]
            audio_embeddings: [batch_size, embedding_dim]
            scores: [batch_size] - ground truth scores

        Returns:
            loss: Scalar loss
            metrics: Dictionary with metrics
        """
        batch_size = text_embeddings.size(0)
        device = text_embeddings.device

        # Compute similarity matrices
        # Text-to-Audio
        sim_t2a = torch.matmul(text_embeddings, audio_embeddings.T) / self.temperature

        # Audio-to-Text
        sim_a2t = sim_t2a.T

        # Create positive mask (samples with similar scores)
        score_diff = torch.abs(scores.unsqueeze(1) - scores.unsqueeze(0))
        positive_mask = (score_diff <= self.score_margin).float()

        # Remove self (diagonal)
        positive_mask.fill_diagonal_(0)

        # Compute loss
        loss_t2a = self._compute_loss(sim_t2a, positive_mask)
        loss_a2t = self._compute_loss(sim_a2t, positive_mask)

        loss = (loss_t2a + loss_a2t) / 2.0

        # Compute metrics
        with torch.no_grad():
            # Average number of positives per sample
            num_positives = positive_mask.sum(dim=1).mean().item()

        metrics = {
            'loss_t2a': loss_t2a.item(),
            'loss_a2t': loss_a2t.item(),
            'num_positives': num_positives
        }

        return loss, metrics

    def _compute_loss(self, similarity, positive_mask):
        """Helper function to compute supervised contrastive loss"""
        # Exponential of similarities
        exp_sim = torch.exp(similarity)

        # Sum of exponentials (denominator)
        sum_exp = exp_sim.sum(dim=1, keepdim=True)

        # Log probabilities
        log_prob = similarity - torch.log(sum_exp)

        # Mask out non-positives
        masked_log_prob = log_prob * positive_mask

        # Average over positives
        num_positives = positive_mask.sum(dim=1, keepdim=True).clamp(min=1)  # Avoid division by zero
        loss = -(masked_log_prob.sum(dim=1) / num_positives.squeeze()).mean()

        return loss


# Factory function to create loss
def create_contrastive_loss(loss_type='infonce', **kwargs):
    """
    Factory function to create contrastive loss

    Args:
        loss_type: Type of loss ('infonce', 'hard_negative_infonce', 'supcon')
        **kwargs: Additional arguments for loss function

    Returns:
        loss_fn: Contrastive loss function
    """
    if loss_type == 'infonce':
        return InfoNCELoss(**kwargs)
    elif loss_type == 'hard_negative_infonce':
        return HardNegativeInfoNCELoss(**kwargs)
    elif loss_type == 'supcon':
        return SupConLoss(**kwargs)
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")


if __name__ == "__main__":
    # Test contrastive losses
    print("=== Testing Contrastive Losses ===\n")

    batch_size = 32
    embedding_dim = 512

    # Create fake embeddings (L2 normalized)
    text_embeddings = F.normalize(torch.randn(batch_size, embedding_dim), p=2, dim=-1)
    audio_embeddings = F.normalize(torch.randn(batch_size, embedding_dim), p=2, dim=-1)
    scores = torch.randint(0, 21, (batch_size,)).float() * 0.5  # Random scores 0-10

    # Test InfoNCE Loss
    print("1. InfoNCE Loss:")
    infonce_loss = InfoNCELoss(temperature=0.07)
    loss, metrics = infonce_loss(text_embeddings, audio_embeddings)
    print(f"   Loss: {loss.item():.4f}")
    print(f"   Text→Audio Acc: {metrics['acc_t2a']:.4f}")
    print(f"   Audio→Text Acc: {metrics['acc_a2t']:.4f}")
    print(f"   Average Acc: {metrics['acc']:.4f}\n")

    # Test Hard Negative InfoNCE Loss
    print("2. Hard Negative InfoNCE Loss:")
    hard_neg_loss = HardNegativeInfoNCELoss(temperature=0.07, hard_negative_weight=2.0)
    loss, metrics = hard_neg_loss(text_embeddings, audio_embeddings, scores)
    print(f"   Loss: {loss.item():.4f}")
    print(f"   Text→Audio Acc: {metrics['acc_t2a']:.4f}")
    print(f"   Audio→Text Acc: {metrics['acc_a2t']:.4f}")
    print(f"   Hard Negatives per sample: {metrics['num_hard_negatives']:.2f}\n")

    # Test Supervised Contrastive Loss
    print("3. Supervised Contrastive Loss:")
    supcon_loss = SupConLoss(temperature=0.07, score_margin=0.5)
    loss, metrics = supcon_loss(text_embeddings, audio_embeddings, scores)
    print(f"   Loss: {loss.item():.4f}")
    print(f"   Positives per sample: {metrics['num_positives']:.2f}\n")

    print("✅ All contrastive losses tested successfully!")
