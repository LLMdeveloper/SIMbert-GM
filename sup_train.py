# -*- coding: utf-8 -*-
"""
Supervised training script using pre-trained SimCSE as base model
"""

import pickle
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sentence_transformers import losses
from loguru import logger

from config.config import Config
from data_loader import load_data, custom_collate_fn
from model import SBERTModel
from utils import setup_logger, set_seed, evaluate_sup


def train(model, train_dataloader, dev_dataloader, optimizer, device, threshold=0.5):
    """
    Train supervised SBERT model

    Args:
        model: Model to train
        train_dataloader: Training DataLoader
        dev_dataloader: Validation DataLoader
        optimizer: Optimizer
        device: Training device
        threshold: Similarity threshold

    Returns:
        Tuple of (training history, best F1 score)
    """
    history_data = []
    best_f1 = -1.0
    total_batch_idx = 0

    # Initialize loss function
    train_loss = losses.CosineSimilarityLoss(model)

    logger.info("Starting training...")

    for epoch in range(Config.EPOCHS):
        model.train()

        for texts1, texts2, labels in train_dataloader:
            total_batch_idx += 1

            # Move labels to device
            labels = labels.to(device)

            # Tokenize texts
            features1 = model.tokenize(texts1)
            features2 = model.tokenize(texts2)

            # Move features to device
            for key in features1:
                features1[key] = features1[key].to(device)
            for key in features2:
                features2[key] = features2[key].to(device)

            # Calculate loss
            loss_value = train_loss([features1, features2], labels)

            # Backward pass
            optimizer.zero_grad()
            loss_value.backward()
            optimizer.step()

            current_loss = loss_value.item()

            # Evaluate periodically
            if total_batch_idx % Config.EVAL_EVERY_N_BATCHES == 0:
                logger.info(
                    f'Epoch {epoch + 1}/{Config.EPOCHS}, '
                    f'Batch {total_batch_idx}, Train Loss: {current_loss:.4f}'
                )

                # Evaluate on validation set
                acc, precision, recall, f1 = evaluate_sup(
                    model, dev_dataloader, device, threshold
                )
                history_data.append((current_loss, acc, precision, recall, f1))

                logger.info(
                    f'Batch {total_batch_idx}, Dev Acc: {acc:.4f}, '
                    f'Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}'
                )

                # Save best model
                if f1 > best_f1:
                    best_f1 = f1
                    torch.save(model.state_dict(), Config.BEST_MODEL_PATH)
                    logger.info(f"New best F1: {best_f1:.4f}. Model saved to {Config.BEST_MODEL_PATH}")

    logger.info("Training completed.")
    logger.info(f"Best F1 score: {best_f1:.4f}")
    return history_data, best_f1


def main():
    """Main supervised training function"""
    # Load configuration
    config = Config()

    # Setup logging
    logger = setup_logger(f"{config.LOG_DIR}{config.SUP_LOG_FILE}")
    logger.info("Starting supervised training...")

    # Set random seeds
    set_seed(42)

    # Create output directory
    import os
    os.makedirs(config.SUP_MODEL_OUTPUT_DIR, exist_ok=True)

    # Load data
    logger.info("Loading data...")
    train_data = load_data("sup_train")
    eval_data = load_data("eval")
    test_data = load_data("test")

    # Create data loaders
    from data_loader import SupTrainDataset
    train_dataset = SupTrainDataset(train_data, is_train=True)
    eval_dataset = SupTrainDataset(eval_data, is_train=True)
    test_dataset = SupTrainDataset(test_data, is_train=True)

    train_dataloader = DataLoader(
        train_dataset,
        shuffle=True,
        batch_size=config.BATCH_SIZE,
        collate_fn=custom_collate_fn
    )

    dev_dataloader = DataLoader(
        eval_dataset,
        shuffle=False,
        batch_size=config.BATCH_SIZE,
        collate_fn=custom_collate_fn
    )

    test_dataloader = DataLoader(
        test_dataset,
        shuffle=False,
        batch_size=config.BATCH_SIZE,
        collate_fn=custom_collate_fn
    )

    # Initialize model
    device = config.DEVICE
    logger.info(f"Using device: {device}")

    model = SBERTModel(
        pretrained_model_name=config.TRANSFORMED_MODEL_DIR,
        max_seq_length=config.MAX_SEQ_LENGTH,
        out_features=config.SUP_MODEL_OUT_FEATURES
    ).to(device)

    # Initialize optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=config.SUP_LEARNING_RATE)

    # Train model
    history_info, best_f1 = train(
        model, train_dataloader, dev_dataloader,
        optimizer, device, config.SIMILARITY_THRESHOLD
    )

    logger.info(f'Training finished. Best model F1: {best_f1:.4f}')

    # Evaluate on test set
    logger.info("Evaluating model on test set...")
    model_after_training = SBERTModel(
        pretrained_model_name=config.TRANSFORMED_MODEL_DIR,
        max_seq_length=config.MAX_SEQ_LENGTH,
        out_features=config.SUP_MODEL_OUT_FEATURES
    ).to(device)

    model_after_training.load_state_dict(torch.load(config.BEST_MODEL_PATH))

    accuracy_after, precision_after, recall_after, f1_after = evaluate_sup(
        model_after_training, test_dataloader, device, config.SIMILARITY_THRESHOLD
    )

    logger.info(
        f"Test Results - Accuracy: {accuracy_after:.4f}, "
        f"Precision: {precision_after:.4f}, Recall: {recall_after:.4f}, F1: {f1_after:.4f}"
    )

    logger.info("Supervised training completed successfully!")


if __name__ == '__main__':
    main()