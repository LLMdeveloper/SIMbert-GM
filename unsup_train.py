# -*- coding: utf-8 -*-
"""
Unsupervised training script for SimCSE model
"""

import random
import pickle
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import BertTokenizer, get_linear_schedule_with_warmup
from loguru import logger

from config.config import Config
from data_loader import load_data, UnsupTrainDataset, SupTrainDataset
from model import OptimizedSimcseModel
from utils import setup_logger, set_seed, simcse_unsup_loss, evaluate_unsup


def train(model, train_dl, dev_dl, optimizer, epochs, save_path, device):
    """
    Train unsupervised SimCSE model

    Args:
        model: Model to train
        train_dl: Training DataLoader
        dev_dl: Validation DataLoader
        optimizer: Optimizer
        epochs: Number of training epochs
        save_path: Path to save best model
        device: Training device

    Returns:
        Tuple of (training history, best F1 score)
    """
    best_f1 = -1.0
    history_data = []

    # Calculate total training steps
    total_steps = len(train_dl) * epochs
    warmup_steps = int(0.05 * total_steps)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps
    )

    logger.info(f"Total training steps: {total_steps}, Warmup steps: {warmup_steps}")

    for epoch in range(epochs):
        logger.info(f'--- Epoch {epoch + 1}/{epochs} ---')
        model.train()

        for batch_idx, source in enumerate(train_dl, start=1):
            # Reshape batch [batch, 2, seq_len] -> [batch * 2, seq_len]
            real_batch_num = source.get('input_ids').shape[0]
            input_ids = source.get('input_ids').view(real_batch_num * 2, -1).to(device)
            attention_mask = source.get('attention_mask').view(real_batch_num * 2, -1).to(device)
            token_type_ids = source.get('token_type_ids').view(real_batch_num * 2, -1).to(device)

            # Forward pass and loss calculation
            out = model(input_ids, attention_mask, token_type_ids)
            loss = simcse_unsup_loss(out, device)

            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            # Log training progress
            if batch_idx % 20 == 0:
                current_loss = loss.item()
                logger.info(f'Batch {batch_idx}, Train Loss: {current_loss:.4f}')

                # Evaluate on validation set
                model.eval()
                accuracy, precision, recall, f1 = evaluate_unsup(model, dev_dl, device)
                history_data.append((current_loss, accuracy, precision, recall, f1))

                logger.info(
                    f'Batch {batch_idx}, Dev Accuracy: {accuracy:.4f}, '
                    f'Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}'
                )

                # Save best model
                if f1 > best_f1:
                    best_f1 = f1
                    torch.save(model.state_dict(), save_path)
                    logger.info(f"New best F1 found: {best_f1:.4f}. Model saved to {save_path}")

                model.train()  # Switch back to training mode

    return history_data, best_f1


def main():
    """Main training function"""
    # Load configuration
    config = Config()

    # Setup logging
    logger = setup_logger(f"{config.LOG_DIR}{config.UNSUP_LOG_FILE}")
    logger.info("Starting unsupervised training...")

    # Set random seeds
    set_seed(42)

    # Load data
    logger.info("Loading data...")
    train_data = load_data("unsup")
    eval_data = load_data("eval")
    test_data = load_data("test")

    # Shuffle training data
    random.shuffle(train_data)

    # Initialize tokenizer
    tokenizer = BertTokenizer.from_pretrained(config.BASE_MODEL_PATH)

    # Create data loaders
    train_dataset = UnsupTrainDataset(train_data, tokenizer, config.MAX_SEQ_LENGTH)
    eval_dataset = SupTrainDataset(eval_data, tokenizer, config.MAX_SEQ_LENGTH, is_train=False)
    test_dataset = SupTrainDataset(test_data, tokenizer, config.MAX_SEQ_LENGTH, is_train=False)

    train_dataloader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE)
    eval_dataloader = DataLoader(eval_dataset, batch_size=config.BATCH_SIZE)
    test_dataloader = DataLoader(test_dataset, batch_size=config.BATCH_SIZE)

    # Evaluate model before training
    logger.info("Evaluating model BEFORE training...")
    model_before = OptimizedSimcseModel(
        pretrained_model=config.BASE_MODEL_PATH,
        pooling=config.POOLING_STRATEGY,
        use_domain_adapter=config.USE_DOMAIN_ADAPTER,
        dropout=config.DROPOUT
    ).to(config.DEVICE)

    accuracy_before, precision_before, recall_before, f1_before = evaluate_unsup(
        model_before, test_dataloader, config.DEVICE
    )

    logger.info(
        f"BEFORE Training - Test Accuracy: {accuracy_before:.4f}, "
        f"Precision: {precision_before:.4f}, Recall: {recall_before:.4f}, F1: {f1_before:.4f}"
    )
    del model_before

    # Initialize model for training
    model = OptimizedSimcseModel(
        pretrained_model=config.BASE_MODEL_PATH,
        pooling=config.POOLING_STRATEGY,
        use_domain_adapter=config.USE_DOMAIN_ADAPTER,
        dropout=config.DROPOUT
    ).to(config.DEVICE)

    # Initialize optimizer with weight decay
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.UNSUP_LEARNING_RATE, weight_decay=0.01)

    # Train model
    logger.info("Starting training...")
    history_info, best_f1 = train(
        model, train_dataloader, eval_dataloader,
        optimizer, config.EPOCHS, config.UNSUP_MODEL_SAVE_PATH, config.DEVICE
    )

    logger.info(f'Training finished. Best model saved at {config.UNSUP_MODEL_SAVE_PATH} with F1: {best_f1:.4f}')

    # Evaluate model after training
    logger.info("Evaluating model AFTER training...")
    model_after = OptimizedSimcseModel(
        pretrained_model=config.BASE_MODEL_PATH,
        pooling=config.POOLING_STRATEGY,
        use_domain_adapter=config.USE_DOMAIN_ADAPTER,
        dropout=config.DROPOUT
    ).to(config.DEVICE)

    model_after.load_state_dict(torch.load(config.UNSUP_MODEL_SAVE_PATH))
    accuracy_after, precision_after, recall_after, f1_after = evaluate_unsup(
        model_after, test_dataloader, config.DEVICE
    )

    logger.info(
        f"AFTER Training - Test Accuracy: {accuracy_after:.4f}, "
        f"Precision: {precision_after:.4f}, Recall: {recall_after:.4f}, F1: {f1_after:.4f}"
    )

    # Print performance comparison
    logger.info("\n--- Performance Comparison ---")
    logger.info(f"Metric   | Before | After  | Improvement")
    logger.info(f"---------|--------|--------|------------")
    logger.info(f"Accuracy | {accuracy_before:.4f} | {accuracy_after:.4f} | {accuracy_after - accuracy_before:+.4f}")
    logger.info(
        f"Precision| {precision_before:.4f} | {precision_after:.4f} | {precision_after - precision_before:+.4f}")
    logger.info(f"Recall   | {recall_before:.4f} | {recall_after:.4f} | {recall_after - recall_before:+.4f}")
    logger.info(f"F1 Score | {f1_before:.4f} | {f1_after:.4f} | {f1_after - f1_before:+.4f}")

    logger.info("Unsupervised training completed successfully!")


if __name__ == '__main__':
    main()