# -*- coding: utf-8 -*-
"""
Configuration file for SIMBert-GM project
Contains all hyperparameters, paths, and settings
"""

import torch


class Config:
    """Global configuration parameters"""

    # Device configuration
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Data paths
    DATA_DIR = "data/GP-SIM/"
    UNSUP_TRAIN_FILE = "GP-SIM-Unsup-Train.csv"
    SUP_TRAIN_FILE = "GP-SIM-Sup-Train.csv"
    EVAL_FILE = "GP-SIM-Eval.csv"
    TEST_FILE = "GP-SIM-Test.csv"
    SEARCH_TEST_FILE = "GP-SIM-Search-Test.csv"

    # Model paths
    BASE_MODEL_PATH = "pretrained_model/chinese-roberta-wwm-ext"
    UNSUP_MODEL_SAVE_PATH = "save_model/simcse_unsup.pt"
    TRANSFORMED_MODEL_DIR = "save_model/my_simcse_hf_model"
    SUP_MODEL_OUTPUT_DIR = "save_model"
    BEST_MODEL_PATH = "save_model/best_model.pt"

    # Training parameters
    EPOCHS = 10
    BATCH_SIZE = 128
    UNSUP_LEARNING_RATE = 1e-7
    SUP_LEARNING_RATE = 2e-6
    MAX_SEQ_LENGTH = 64
    DROPOUT = 0.3

    # Model architecture
    POOLING_STRATEGY = "cls"  # Options: 'cls', 'pooler', 'last-avg', 'first-last-avg'
    USE_DOMAIN_ADAPTER = True
    SUP_MODEL_OUT_FEATURES = 256

    # Evaluation
    SIMILARITY_THRESHOLD = 0.5
    EVAL_EVERY_N_BATCHES = 20

    # Logging
    LOG_DIR = "./logs/"
    UNSUP_LOG_FILE = "unsup_training.log"
    SUP_LOG_FILE = "sup_training.log"