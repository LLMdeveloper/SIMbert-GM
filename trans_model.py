# -*- coding: utf-8 -*-
"""
Convert unsupervised SimCSE model to Hugging Face format
"""

import os
import torch
from transformers import BertTokenizer
from loguru import logger

from config.config import Config
from model import OptimizedSimcseModel
from utils import setup_logger


def convert_simcse_to_hf(pt_path, base_model_name, pooling_strategy, output_dir):
    """
    Convert SimCSE .pt file to Hugging Face standard format

    Args:
        pt_path: Path to input .pt file
        base_model_name: Base model name used during training
        pooling_strategy: Pooling strategy used during training
        output_dir: Output directory for Hugging Face model
    """
    if not os.path.exists(pt_path):
        logger.error(f"Cannot find .pt file: {pt_path}")
        return

    logger.info("Step 1: Initializing SimCSE model with same architecture as training...")

    # Initialize model with same architecture as training
    config = Config()
    simcse_model = OptimizedSimcseModel(
        pretrained_model=base_model_name,
        pooling=pooling_strategy,
        use_domain_adapter=config.USE_DOMAIN_ADAPTER,
        dropout=config.DROPOUT
    )

    logger.info("Step 2: Loading weights from .pt file...")
    # Load saved state_dict
    state_dict = torch.load(pt_path, map_location='cpu')
    simcse_model.load_state_dict(state_dict)
    logger.info("Weights loaded successfully.")

    logger.info(f"Step 3: Saving BERT model as Hugging Face format to: {output_dir}")
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Save internal BERT model only
    simcse_model.bert.save_pretrained(output_dir)

    logger.info("Step 4: Saving tokenizer...")
    # Save tokenizer
    tokenizer = BertTokenizer.from_pretrained(base_model_name)
    tokenizer.save_pretrained(output_dir)

    logger.info("\nConversion completed!")
    logger.info(f"Standard format model saved in '{output_dir}' directory.")
    logger.info("Directory contents should include:")
    logger.info("  - pytorch_model.bin")
    logger.info("  - config.json")
    logger.info("  - tokenizer.json")
    logger.info("  - vocab.txt")
    logger.info("  - ... (other configuration files)")
    logger.info("\nYou can now load the model directly using:")
    logger.info(f"  from transformers import BertModel, BertTokenizer")
    logger.info(f"  model = BertModel.from_pretrained('{output_dir}')")
    logger.info(f"  tokenizer = BertTokenizer.from_pretrained('{output_dir}')")


def main():
    """Main conversion function"""
    # Setup logging
    config = Config()
    logger = setup_logger(f"{config.LOG_DIR}conversion.log")
    logger.info("Starting model conversion...")

    # Conversion parameters
    simcse_pt_file = config.UNSUP_MODEL_SAVE_PATH
    base_model_name = config.BASE_MODEL_PATH
    pooling_strategy = config.POOLING_STRATEGY
    output_hf_dir = config.TRANSFORMED_MODEL_DIR

    logger.info(f"Input .pt file: {simcse_pt_file}")
    logger.info(f"Base model: {base_model_name}")
    logger.info(f"Pooling strategy: {pooling_strategy}")
    logger.info(f"Output directory: {output_hf_dir}")

    # Execute conversion
    convert_simcse_to_hf(
        pt_path=simcse_pt_file,
        base_model_name=base_model_name,
        pooling_strategy=pooling_strategy,
        output_dir=output_hf_dir
    )

    logger.info("Model conversion completed successfully!")


if __name__ == '__main__':
    main()