# -*- coding: utf-8 -*-
"""
Data loading and dataset preparation for SIMBert-GM project
"""

import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer
from sentence_transformers import InputExample
from config.config import Config


class UnsupTrainDataset(Dataset):
    """Unsupervised training dataset for SimCSE"""

    def __init__(self, data: list, tokenizer, max_length=64):
        """
        Initialize dataset

        Args:
            data: List of text strings
            tokenizer: BERT tokenizer
            max_length: Maximum sequence length
        """
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def text_to_id(self, text: str):
        """Convert text to token IDs with augmentation"""
        return self.tokenizer(
            [text, text],
            max_length=self.max_length,
            truncation=True,
            padding='max_length',
            return_tensors='pt'
        )

    def __getitem__(self, index: int):
        return self.text_to_id(self.data[index])


class SupTrainDataset(Dataset):
    """Supervised training/evaluation dataset"""

    def __init__(self, data: list, tokenizer=None, max_length=64, is_train=True):
        """
        Initialize dataset

        Args:
            data: List of tuples (text1, text2, label)
            tokenizer: BERT tokenizer (optional for sentence-transformers)
            max_length: Maximum sequence length
            is_train: Whether this is for training
        """
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.is_train = is_train

    def __len__(self):
        return len(self.data)

    def text_to_id(self, text: str):
        """Convert text to token IDs"""
        if self.tokenizer:
            return self.tokenizer(
                text,
                max_length=self.max_length,
                truncation=True,
                padding='max_length',
                return_tensors='pt'
            )
        return text

    def __getitem__(self, index: int):
        if self.is_train:
            # For supervised training, return InputExample format
            da = self.data[index]
            return InputExample(
                texts=[str(da[0]), str(da[1])],
                label=float(da[2])
            )
        else:
            # For evaluation
            da = self.data[index]
            return self.text_to_id([da[0]]), self.text_to_id([da[1]]), int(da[2])


def load_data(data_type="unsup"):
    """
    Load data based on type

    Args:
        data_type: Type of data to load ('unsup', 'sup_train', 'eval', 'test')

    Returns:
        Loaded data in appropriate format
    """
    config = Config()

    if data_type == "unsup":
        # Load unsupervised training data
        df = pd.read_csv(f"{config.DATA_DIR}{config.UNSUP_TRAIN_FILE}")
        train_data = df['product_name'].values
        # Filter out invalid data
        train_data = [item for item in train_data if isinstance(item, str) and item.strip() != '']
        return train_data

    elif data_type == "sup_train":
        # Load supervised training data
        df = pd.read_csv(f"{config.DATA_DIR}{config.SUP_TRAIN_FILE}")
        train_data = df[['green_description', 'product_name', 'label']].values
        return train_data

    elif data_type == "eval":
        # Load evaluation data
        df = pd.read_csv(f"{config.DATA_DIR}{config.EVAL_FILE}")
        eval_data = df[['green_description', 'product_name', 'label']].values
        return eval_data

    elif data_type == "test":
        # Load test data
        df = pd.read_csv(f"{config.DATA_DIR}{config.TEST_FILE}")
        test_data = df[['green_description', 'product_name', 'label']].values
        return test_data

    else:
        raise ValueError(f"Unknown data type: {data_type}")


def custom_collate_fn(batch):
    """
    Custom collate function for supervised training

    Args:
        batch: List of InputExample objects

    Returns:
        Tuple of (texts1, texts2, labels)
    """
    texts1 = [example.texts[0] for example in batch]
    texts2 = [example.texts[1] for example in batch]
    labels = torch.tensor([example.label for example in batch], dtype=torch.float)
    return texts1, texts2, labels