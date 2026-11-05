# src/models/keras_models.py
"""
Keras 3 implementations of all sequence models and the proposed Hirota-BiNN architecture.
Can run on PyTorch, JAX, or TensorFlow backend via KERAS_BACKEND.
"""
import os
from typing import Optional, Tuple

# Default backend to PyTorch if not explicitly specified
if "KERAS_BACKEND" not in os.environ:
    os.environ["KERAS_BACKEND"] = "torch"

import keras
from keras import layers, ops


class HirotaBilinearFusion(layers.Layer):
    """
    Hirota Bilinear Interaction Layer in Keras 3:
    D_x(f · g) = f_x * g - f * g_x.

    Computes:
      z_diff = (W1 f) ⊙ g - f ⊙ (W2 g)
      z_mult = (Wm f) ⊙ (Wm g)
      z_skip = [f || g]
      fused = LayerNorm(W_proj [z_diff || z_mult || z_skip] + b)
      out = GELU(fused)
    """
    def __init__(
        self,
        hidden_dim: int,
        out_dim: Optional[int] = None,
        dropout: float = 0.1,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.hidden_dim = hidden_dim
        self.out_dim = out_dim or hidden_dim
        self.dropout_rate = dropout

        # Differential terms
        self.w1 = layers.Dense(hidden_dim, use_bias=False, name="w1")
        self.w2 = layers.Dense(hidden_dim, use_bias=False, name="w2")

        # Multiplicative terms
        self.wm_f = layers.Dense(hidden_dim, use_bias=False, name="wm_f")
        self.wm_g = layers.Dense(hidden_dim, use_bias=False, name="wm_g")

        # Fusion projection & regularization
        self.w_proj = layers.Dense(self.out_dim, name="w_proj")
        self.layer_norm = layers.LayerNormalization(name="layer_norm")
        self.activation = layers.Activation("gelu", name="gelu")
        self.dropout_layer = layers.Dropout(dropout, name="dropout")

    def call(self, inputs, training=None):
        f, g = inputs
        # 1. Differential term
        z_diff = self.w1(f) * g - f * self.w2(g)
        # 2. Symmetric multiplicative term
        z_mult = self.wm_f(f) * self.wm_g(g)
        # 3. Concatenated skip term
        z_skip = ops.concatenate([f, g], axis=-1)
        # 4. Concatenation and projection
        combined = ops.concatenate([z_diff, z_mult, z_skip], axis=-1)
        fused = self.w_proj(combined)
        fused = self.layer_norm(fused)
        fused = self.activation(fused)
        return self.dropout_layer(fused, training=training)

    def get_config(self):
        config = super().get_config()
        config.update({
            "hidden_dim": self.hidden_dim,
            "out_dim": self.out_dim,
            "dropout": self.dropout_rate,
        })
        return config


class SinusoidalPositionalEncoding(layers.Layer):
    """Adds standard sinusoidal positional encoding to token embeddings."""
    def __init__(self, embed_dim: int, max_len: int = 512, **kwargs):
        super().__init__(**kwargs)
        self.embed_dim = embed_dim
        self.max_len = max_len

    def build(self, input_shape):
        import numpy as np
        position = np.arange(self.max_len)[:, np.newaxis]
        div_term = np.exp(np.arange(0, self.embed_dim, 2) * -(np.log(10000.0) / self.embed_dim))
        pe = np.zeros((self.max_len, self.embed_dim), dtype="float32")
        pe[:, 0::2] = np.sin(position * div_term)
        pe[:, 1::2] = np.cos(position * div_term)
        self.pe = ops.convert_to_tensor(pe[np.newaxis, ...], dtype="float32")
        super().build(input_shape)

    def call(self, x):
        seq_len = ops.shape(x)[1]
        return x + self.pe[:, :seq_len, :]


class TransformerEncoderBlock(layers.Layer):
    """Standard pre-LN Transformer Encoder block."""
    def __init__(self, embed_dim: int, num_heads: int, dim_feedforward: int, dropout: float = 0.1, **kwargs):
        super().__init__(**kwargs)
        self.mha = layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim // num_heads, name="mha")
        self.norm1 = layers.LayerNormalization(name="norm1")
        self.norm2 = layers.LayerNormalization(name="norm2")
        self.ffn = keras.Sequential([
            layers.Dense(dim_feedforward, activation="gelu", name="ffn_dense1"),
            layers.Dropout(dropout, name="ffn_dropout"),
            layers.Dense(embed_dim, name="ffn_dense2"),
        ], name="ffn")
        self.dropout1 = layers.Dropout(dropout, name="dropout1")
        self.dropout2 = layers.Dropout(dropout, name="dropout2")

    def call(self, x, mask=None, training=None):
        # Pre-LN Self-Attention
        norm_x = self.norm1(x)
        attn_out = self.mha(norm_x, norm_x, attention_mask=mask, training=training)
        x = x + self.dropout1(attn_out, training=training)
        # Pre-LN Feed-Forward
        ffn_out = self.ffn(self.norm2(x), training=training)
        x = x + self.dropout2(ffn_out, training=training)
        return x


def build_hirota_binn(
    vocab_size: int = 5000,
    embed_dim: int = 128,
    hidden_dim: int = 128,
    num_classes: int = 3,
    seq_len: int = 32,
    dropout: float = 0.3,
) -> keras.Model:
    """Proposed Sequential Hirota Bilinear Neural Network (Hirota-BiNN)."""
    input_ids = keras.Input(shape=(seq_len,), dtype="int32", name="input_ids")

    # Embedding + regularizing dropout
    x = layers.Embedding(input_dim=vocab_size, output_dim=embed_dim, name="embedding")(input_ids)
    x = layers.Dropout(dropout, name="embedding_dropout")(x)

    # Bidirectional recurrent encoder
    bilstm_out = layers.Bidirectional(
        layers.LSTM(hidden_dim, return_sequences=True), name="bilstm"
    )(x)

    # Separate forward and backward recurrent states
    fwd = layers.Lambda(lambda t: t[:, :, :hidden_dim], name="fwd_slice")(bilstm_out)
    bwd = layers.Lambda(lambda t: t[:, :, hidden_dim:], name="bwd_slice")(bilstm_out)

    # Sequence pooling
    f_pool = layers.GlobalAveragePooling1D(name="forward_pooling")(fwd)
    g_pool = layers.GlobalAveragePooling1D(name="backward_pooling")(bwd)

    # Hirota Bilinear Fusion
    fused = HirotaBilinearFusion(hidden_dim=hidden_dim, out_dim=hidden_dim, dropout=dropout, name="hirota_fusion")(
        [f_pool, g_pool]
    )

    # Output classification head
    logits = layers.Dense(num_classes, name="classifier")(fused)

    return keras.Model(inputs=input_ids, outputs=logits, name="Hirota_BiNN")


def build_lstm_classifier(
    vocab_size: int = 5000,
    embed_dim: int = 128,
    hidden_dim: int = 128,
    num_classes: int = 3,
    seq_len: int = 32,
    dropout: float = 0.3,
) -> keras.Model:
    """Bidirectional LSTM Baseline Classifier."""
    input_ids = keras.Input(shape=(seq_len,), dtype="int32", name="input_ids")

    x = layers.Embedding(input_dim=vocab_size, output_dim=embed_dim, name="embedding")(input_ids)
    x = layers.Dropout(dropout, name="embedding_dropout")(x)

    # Bidirectional LSTM encoder
    lstm_out = layers.Bidirectional(
        layers.LSTM(hidden_dim, return_sequences=True), name="bilstm"
    )(x)

    # Global Average Pooling across sequence
    pooled = layers.GlobalAveragePooling1D(name="global_pooling")(lstm_out)
    pooled = layers.Dropout(dropout, name="dropout")(pooled)

    logits = layers.Dense(num_classes, name="classifier")(pooled)
    return keras.Model(inputs=input_ids, outputs=logits, name="LSTM_Classifier")


def build_simplernn_classifier(
    vocab_size: int = 5000,
    embed_dim: int = 128,
    hidden_dim: int = 128,
    num_classes: int = 3,
    seq_len: int = 32,
    dropout: float = 0.3,
) -> keras.Model:
    """Bidirectional SimpleRNN Baseline Classifier."""
    input_ids = keras.Input(shape=(seq_len,), dtype="int32", name="input_ids")

    x = layers.Embedding(input_dim=vocab_size, output_dim=embed_dim, name="embedding")(input_ids)
    x = layers.Dropout(dropout, name="embedding_dropout")(x)

    # Bidirectional SimpleRNN encoder
    rnn_out = layers.Bidirectional(
        layers.SimpleRNN(hidden_dim, return_sequences=True), name="birnn"
    )(x)

    pooled = layers.GlobalAveragePooling1D(name="global_pooling")(rnn_out)
    pooled = layers.Dropout(dropout, name="dropout")(pooled)

    logits = layers.Dense(num_classes, name="classifier")(pooled)
    return keras.Model(inputs=input_ids, outputs=logits, name="SimpleRNN_Classifier")


def build_transformer_classifier(
    vocab_size: int = 5000,
    embed_dim: int = 128,
    num_heads: int = 4,
    dim_feedforward: int = 512,
    num_layers: int = 2,
    num_classes: int = 3,
    seq_len: int = 32,
    dropout: float = 0.1,
) -> keras.Model:
    """Transformer Baseline Classifier."""
    input_ids = keras.Input(shape=(seq_len,), dtype="int32", name="input_ids")

    x = layers.Embedding(input_dim=vocab_size, output_dim=embed_dim, name="embedding")(input_ids)
    x = SinusoidalPositionalEncoding(embed_dim=embed_dim, name="pos_encoding")(x)
    x = layers.Dropout(dropout, name="embedding_dropout")(x)

    for i in range(num_layers):
        x = TransformerEncoderBlock(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            name=f"transformer_layer_{i+1}",
        )(x)

    x = layers.LayerNormalization(name="final_norm")(x)
    pooled = layers.GlobalAveragePooling1D(name="global_pooling")(x)
    pooled = layers.Dropout(dropout, name="dropout")(pooled)

    logits = layers.Dense(num_classes, name="classifier")(pooled)
    return keras.Model(inputs=input_ids, outputs=logits, name="Transformer_Classifier")
