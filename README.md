# SIMBert-GM

## Overview

SIMBert-GM is a two-stage framework for learning semantic similarity between green product descriptions and product names. The framework consists of:

1. **Unsupervised Pre-training**: Contrastive learning using SimCSE to learn generic sentence embeddings
2. **Supervised Fine-tuning**: Fine-tuning on labeled similarity data using Sentence-BERT architecture

This approach is particularly effective for domain-specific similarity tasks where labeled data is limited but unlabeled data is abundant.

## Project Structure

```
SIMBert-GM/
├── config/               # Configuration files directory
│   └── config.py        # Global configuration parameters
├── data/                # Data directory
│   └── GP-SIM/          # Green Product Dataset folder
│      ├── GP-SIM-Unsup-Train.csv  # Unsupervised training set
│      ├── GP-SIM-Sup-Train.csv    # Supervised training set
│      ├── GP-SIM-Eval.csv         # Validation set
│      ├── GP-SIM-Test.csv         # Test set
│      └── GP-SIM-Search-Test.csv  # Semantic search test set
├── pretrained_model/    # Pretrained model directory
│   └── chinese-roberta-wwm-ext    # Chinese RoBERTa-wwm-ext model files (to be downloaded from Hugging Face)
├── save_model/          # Directory for saving trained model files
├── logs/                # Log files directory
├── unsup_train.py       # Unsupervised training script
├── trans_model.py       # Model conversion script (for converting or preparing models in specific formats)
├── sup_train.py         # Supervised training script
├── model.py             # Model architecture definition
├── data_loader.py       # Data loading utilities
├── utils.py             # General utility functions
└── README.md            # Project documentation
```

### Data Files

Place the following files in `data/GP-SIM/`:
- `GP-SIM-Unsup-Train.csv`: Unsupervised training data (product names only)
- `GP-SIM-Sup-Train.csv`: Supervised training data (pairs with labels)
- `GP-SIM-Eval.csv`: Evaluation data
- `GP-SIM-Test.csv`: Test data
- `GP-SIM-Search-Test.csv`: Additional test data for search scenarios

## Quick Start

### 2. Configure Paths
Edit `config/config.py` to set appropriate paths.
Note: You first need to download it from HuggingFace into the pretrained_model folder.

### 3. Run the Training Pipeline

```bash
cd SIMBert-GM

# Step 1: Unsupervised pre-training
python unsup_train.py

# Step 2: Convert model format
python trans_model.py

# Step 3: Supervised fine-tuning
python sup_train.py
```

## Detailed Usage

### Unsupervised Training (`unsup_train.py`)

Trains a SimCSE model using contrastive learning on unlabeled product names.

**Key Features:**

- Multiple pooling strategies (CLS, first-last average, etc.)
- Domain adaptation layers
- Gradient clipping and warmup scheduling
- Automatic model saving based on F1 score

**Command:**
```bash
python unsup_train.py
```

**Outputs:**
- Model checkpoint: `save_model/simcse_unsup.pt`
- Training logs: `logs/unsup_training.log`

### Model Conversion (`trans_model.py`)

Converts the trained SimCSE model to Hugging Face format for compatibility with downstream tasks.

**Command:**

```bash
python trans_model.py
```

**Outputs:**
- Hugging Face compatible model: `my_simcse_hf_model/`
- Conversion logs: `logs/conversion.log`

### Supervised Training (`sup_train.py`)

Fine-tunes the pre-trained model on labeled similarity pairs using cosine similarity loss.

**Key Features:**
- Dynamic weighted pooling
- Cosine similarity loss
- Periodic evaluation
- Best model checkpointing

**Command:**
```bash
python sup_train.py
```

**Outputs:**
- Fine-tuned model: `sbert_output/best_model.pt`
- Training logs: `logs/sup_training.log`

## Configuration

All hyperparameters are configured in `config/config.py`:

### Model Parameters
- `BASE_MODEL_PATH`: Path to pre-trained BERT model
- `POOLING_STRATEGY`: Pooling method ('cls', 'pooler', 'last-avg', 'first-last-avg')
- `USE_DOMAIN_ADAPTER`: Whether to use domain adaptation layers
- `DROPOUT`: Dropout rate
- `SUP_MODEL_OUT_FEATURES`: Output dimension for supervised model

### Training Parameters
- `EPOCHS`: Number of training epochs (default: 10)
- `BATCH_SIZE`: Batch size (default: 128)
- `LEARNING_RATE`: Learning rate (default: 1e-7 for unsupervised, 2e-6 for supervised)
- `MAX_SEQ_LENGTH`: Maximum sequence length (default: 64)

### Evaluation Parameters
- `SIMILARITY_THRESHOLD`: Threshold for binary classification (default: 0.5)
- `EVAL_EVERY_N_BATCHES`: Frequency of evaluation (default: 20)

## Model Architectures

### OptimizedSimcseModel (Unsupervised)
- Base BERT encoder with configurable dropout
- Multiple pooling strategies
- Optional domain adaptation layer with learnable fusion weights
- Contrastive loss with temperature parameter (0.05)

### SBERTModel (Supervised)
- Transformer encoder from converted SimCSE model
- Dynamic weighted pooling with attention mechanism
- Dense projection layer with Tanh activation
- Cosine similarity loss for supervised training
