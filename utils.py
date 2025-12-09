# -*- coding: utf-8 -*-
"""
Utility functions for SIMBert-GM project
Includes loss functions, evaluation metrics, and helper functions
"""

import torch
import torch.nn.functional as F
import numpy as np
import random
import os
from loguru import logger
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


def setup_logger(log_file):
    """
    Setup logger configuration

    Args:
        log_file: Path to log file

    Returns:
        Configured logger
    """
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    logger.add(log_file, rotation="500 MB", retention="10 days", level="INFO")
    return logger


def set_seed(seed=42):
    """
    Set random seeds for reproducibility

    Args:
        seed: Random seed
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def simcse_unsup_loss(y_pred: torch.Tensor, device=None) -> torch.Tensor:
    """
    Unsupervised contrastive loss for SimCSE

    Args:
        y_pred: BERT output tensor [batch_size * 2, hidden_dim]
        device: Device to compute loss on

    Returns:
        Contrastive loss
    """
    if device is None:
        device = y_pred.device

    # Create labels for contrastive learning
    y_true = torch.arange(y_pred.shape[0], device=device)
    y_true = (y_true - y_true % 2 * 2) + 1

    # Calculate similarity matrix
    sim = F.cosine_similarity(y_pred.unsqueeze(1), y_pred.unsqueeze(0), dim=-1)

    # Remove self-similarity
    sim = sim - torch.eye(y_pred.shape[0], device=device) * 1e12

    # Apply temperature scaling
    sim = sim / 0.05

    # Compute cross-entropy loss
    loss = F.cross_entropy(sim, y_true)
    return loss


def evaluate_unsup(model, dataloader, device):
    """
    Evaluate unsupervised model

    Args:
        model: Model to evaluate
        dataloader: DataLoader for evaluation data
        device: Device to run evaluation on

    Returns:
        Tuple of (accuracy, precision, recall, f1)
    """
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for source, target, label in dataloader:
            # Process source text
            source_input_ids = source.get('input_ids').squeeze(1).to(device)
            source_attention_mask = source.get('attention_mask').squeeze(1).to(device)
            source_token_type_ids = source.get('token_type_ids').squeeze(1).to(device)
            source_pred = model(source_input_ids, source_attention_mask, source_token_type_ids)

            # Process target text
            target_input_ids = target.get('input_ids').squeeze(1).to(device)
            target_attention_mask = target.get('attention_mask').squeeze(1).to(device)
            target_token_type_ids = target.get('token_type_ids').squeeze(1).to(device)
            target_pred = model(target_input_ids, target_attention_mask, target_token_type_ids)

            # Calculate cosine similarity
            sim = F.cosine_similarity(source_pred, target_pred, dim=-1)

            # Convert similarity to binary predictions
            preds = (sim > 0.5).int()

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(label.numpy())

    # Calculate metrics
    accuracy = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, zero_division=0)
    recall = recall_score(all_labels, all_preds, zero_division=0)
    f1 = f1_score(all_labels, all_preds, zero_division=0)

    return accuracy, precision, recall, f1


def evaluate_sup(model, dataloader, device, threshold=0.5):
    """
    Evaluate supervised model

    Args:
        model: Model to evaluate
        dataloader: DataLoader for evaluation data
        device: Device to run evaluation on
        threshold: Similarity threshold for binary classification

    Returns:
        Tuple of (accuracy, precision, recall, f1)
    """
    model.eval()
    all_labels = []
    all_predictions = []

    with torch.no_grad():
        for texts1, texts2, labels in dataloader:
            all_labels.extend(labels.cpu().numpy())

            # Encode sentences
            embeddings1 = model.encode(texts1, convert_to_tensor=True, device=device, show_progress_bar=False)
            embeddings2 = model.encode(texts2, convert_to_tensor=True, device=device, show_progress_bar=False)

            # Calculate cosine similarity
            from sentence_transformers import util
            cosine_scores = util.cos_sim(embeddings1, embeddings2)

            # Generate predictions based on threshold
            predictions = (cosine_scores.diag() > threshold).cpu().numpy().astype(int)
            all_predictions.extend(predictions)

    # Calculate metrics
    acc = accuracy_score(all_labels, all_predictions)
    precision = precision_score(all_labels, all_predictions, zero_division=0)
    recall = recall_score(all_labels, all_predictions, zero_division=0)
    f1 = f1_score(all_labels, all_predictions, zero_division=0)

    return acc, precision, recall, f1