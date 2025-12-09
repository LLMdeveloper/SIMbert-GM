# -*- coding: utf-8 -*-
"""
Model definitions for SIMBert-GM project
Includes both unsupervised and supervised model architectures
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import BertConfig, BertModel
from sentence_transformers import SentenceTransformer, models


class OptimizedSimcseModel(nn.Module):
    """
    Optimized SIMCSE model for product name dataset
    Used for unsupervised contrastive learning
    """

    def __init__(self, pretrained_model, pooling='first-last-avg', use_domain_adapter=True, dropout=0.3):
        """
        Initialize SimCSE model

        Args:
            pretrained_model: Path or name of pretrained BERT model
            pooling: Pooling strategy ('cls', 'pooler', 'last-avg', 'first-last-avg')
            use_domain_adapter: Whether to use domain adaptation layers
            dropout: Dropout rate for BERT layers
        """
        super(OptimizedSimcseModel, self).__init__()
        config = BertConfig.from_pretrained(pretrained_model)
        config.attention_probs_dropout_prob = dropout
        config.hidden_dropout_prob = dropout
        self.bert = BertModel.from_pretrained(pretrained_model, config=config)
        self.pooling = pooling
        self.use_domain_adapter = use_domain_adapter

        # Learnable fusion weight
        if self.use_domain_adapter:
            self.fusion_alpha = nn.Parameter(torch.tensor(0.5))

        self.layer_norm = nn.LayerNorm(config.hidden_size)
        # Domain adaptation layer
        self.domain_adapter = nn.Sequential(
            nn.Linear(config.hidden_size, config.hidden_size),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(config.hidden_size, config.hidden_size)
        )

    def forward(self, input_ids, attention_mask, token_type_ids):
        """
        Forward pass of SimCSE model

        Args:
            input_ids: Token IDs
            attention_mask: Attention mask
            token_type_ids: Token type IDs

        Returns:
            Pooled sentence embeddings
        """
        out = self.bert(input_ids, attention_mask, token_type_ids, output_hidden_states=True)

        # Calculate original pooling result
        if self.pooling == 'cls':
            original_pooled = out.last_hidden_state[:, 0]
        elif self.pooling == 'pooler':
            original_pooled = out.pooler_output
        elif self.pooling == 'last-avg':
            last = out.last_hidden_state
            attention_mask_expanded = attention_mask.unsqueeze(-1).expand(last.size()).float()
            original_pooled = torch.sum(last * attention_mask_expanded, 1) / torch.clamp(attention_mask_expanded.sum(1),
                                                                                         min=1e-9)
        elif self.pooling == 'first-last-avg':
            first = out.hidden_states[1]
            last = out.last_hidden_state
            attention_mask_expanded = attention_mask.unsqueeze(-1).expand(first.size()).float()
            first_avg = torch.sum(first * attention_mask_expanded, 1) / torch.clamp(attention_mask_expanded.sum(1),
                                                                                    min=1e-9)
            last_avg = torch.sum(last * attention_mask_expanded, 1) / torch.clamp(attention_mask_expanded.sum(1),
                                                                                  min=1e-9)
            original_pooled = (first_avg + last_avg) / 2
        else:
            raise ValueError(f"Unknown pooling: {self.pooling}")

        # Apply domain adaptation and fuse results
        if self.use_domain_adapter:
            # Domain adaptation on original result
            adapted_pooled = self.layer_norm(original_pooled)
            adapted_pooled = self.domain_adapter(adapted_pooled)

            # Fusion with learnable weight
            alpha = torch.sigmoid(self.fusion_alpha)
            pooled = alpha * original_pooled + (1 - alpha) * adapted_pooled
        else:
            pooled = original_pooled

        return pooled


class DynamicWeightedPooling(nn.Module):
    """
    Custom dynamic weighted pooling module
    Learns importance weights for each token and performs weighted averaging
    """

    def __init__(self, word_embedding_dimension):
        """
        Initialize dynamic pooling layer

        Args:
            word_embedding_dimension: Dimension of word embeddings
        """
        super(DynamicWeightedPooling, self).__init__()
        # Lightweight attention network
        self.attention_network = nn.Sequential(
            nn.Linear(word_embedding_dimension, word_embedding_dimension // 2),
            nn.Tanh(),
            nn.Linear(word_embedding_dimension // 2, 1)
        )

    def forward(self, features):
        """
        Forward pass for dynamic pooling

        Args:
            features: Dictionary with 'token_embeddings' and 'attention_mask'

        Returns:
            Updated features dictionary with 'sentence_embedding'
        """
        token_embeddings = features['token_embeddings']
        attention_mask = features['attention_mask']

        # Calculate attention scores for each token
        attention_scores = self.attention_network(token_embeddings)

        # Apply attention mask
        expanded_mask = attention_mask.unsqueeze(-1).float()
        attention_scores = attention_scores.masked_fill(expanded_mask == 0, -1e9)

        # Convert scores to weights via softmax
        attention_weights = F.softmax(attention_scores, dim=1)

        # Weighted sum of token embeddings
        weighted_embeddings = token_embeddings * attention_weights
        sentence_embedding = torch.sum(weighted_embeddings, dim=1)

        features['sentence_embedding'] = sentence_embedding
        return features

    def get_sentence_embedding_dimension(self):
        """Get dimension of sentence embeddings"""
        return self.attention_network[0].in_features


class SBERTModel(nn.Module):
    """
    Sentence-BERT model for supervised learning
    Uses pre-trained SimCSE model as base
    """

    def __init__(self, pretrained_model_name, max_seq_length, out_features):
        """
        Initialize SBERT model

        Args:
            pretrained_model_name: Path or name of pretrained model
            max_seq_length: Maximum sequence length
            out_features: Output dimension for dense layer
        """
        super(SBERTModel, self).__init__()
        # 1. Word embedding layer
        self.word_embedding_model = models.Transformer(pretrained_model_name, max_seq_length=max_seq_length)

        # 2. Pooling layer with dynamic weighting
        word_emb_dim = self.word_embedding_model.get_word_embedding_dimension()
        self.pooling_model = DynamicWeightedPooling(word_embedding_dimension=word_emb_dim)

        # 3. Dense layer
        self.dense_model = models.Dense(
            in_features=self.pooling_model.get_sentence_embedding_dimension(),
            out_features=out_features,
            activation_function=nn.Tanh()
        )

        # 4. Integrate all modules
        self.sbert_model = SentenceTransformer(
            modules=[self.word_embedding_model, self.pooling_model, self.dense_model]
        )

    def forward(self, features):
        """
        Forward pass (called internally by loss function)

        Args:
            features: Input features

        Returns:
            Model output
        """
        return self.sbert_model(features)

    def encode(self, sentences, **kwargs):
        """
        Encode sentences to embeddings

        Args:
            sentences: List of sentences to encode
            **kwargs: Additional arguments

        Returns:
            Sentence embeddings
        """
        return self.sbert_model.encode(sentences, **kwargs)

    def tokenize(self, texts):
        """
        Tokenize texts (proxy to internal sbert_model)

        Args:
            texts: Texts to tokenize

        Returns:
            Tokenized features
        """
        return self.sbert_model.tokenize(texts)