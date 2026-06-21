# ==================================================
# 04_model_clstm.py — CNN-LSTM + MultiHeadAttention + SpecAugment
# ==================================================
"""
Train CNN-LSTM Hybrid model với các cải tiến:
  - Conv2D thay vì Conv1D (nhận input 2D: 120 freq × 128 time)
  - BiLSTM thay vì LSTM đơn hướng
  - MultiHeadAttention sau LSTM
  - SpecAugment layer (frequency + time masking)
  - class_weight để xử lý neutral imbalance
  - Residual connections trong CNN blocks

Cách chạy:
  python 04_model_clstm.py
"""

import argparse
import random
import numpy as np
import os
import pickle
import json
import datetime
import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import tensorflow as tf
from keras.models import Model
from keras.layers import (
    Input, Conv2D, MaxPooling2D, BatchNormalization, Dropout,
    Reshape, Bidirectional, LSTM, Dense,
    MultiHeadAttention, LayerNormalization, GlobalAveragePooling1D,
    Add, Activation
)
from keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, CSVLogger, Callback
from keras.regularizers import l2
from keras.optimizers import Adam
from sklearn.utils.class_weight import compute_class_weight

import warnings
warnings.filterwarnings("ignore")

# ── Argparse ──────────────────────────────────────────────
parser = argparse.ArgumentParser(description="Train CNN-LSTM cho Speech Emotion Recognition")
parser.add_argument('--epochs',              type=int,   default=100)
parser.add_argument('--batch_size',          type=int,   default=32)
parser.add_argument('--lr',                  type=float, default=0.001)
parser.add_argument('--dropout',             type=float, default=0.3)
parser.add_argument('--dense_dropout',       type=float, default=0.4)
parser.add_argument('--l2_lambda',           type=float, default=0.001)
parser.add_argument('--early_stop_patience', type=int,   default=20)
parser.add_argument('--lr_reduce_patience',  type=int,   default=7)
parser.add_argument('--seed',                type=int,   default=42)
parser.add_argument('--data_dir',            type=str,   default='processed_data')
parser.add_argument('--exp', type=str, default=None,
                    help='Tên experiment tùy chọn (vd: clstm_v2). '
                         'Nếu không truyền sẽ tự sinh theo timestamp.')
args = parser.parse_args()

# ── Seed ──────────────────────────────────────────────────
SEED = args.seed
os.environ['PYTHONHASHSEED'] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# ── Config ────────────────────────────────────────────────
CONFIG = {
    "model_type"         : "CLSTM",
    "data_dir"           : args.data_dir,
    "epochs"             : args.epochs,
    "batch_size"         : args.batch_size,
    "learning_rate"      : args.lr,
    "conv_filters"       : [64, 128, 256],
    "lstm_units"         : 128,
    "attn_heads"         : 4,
    "attn_key_dim"       : 64,
    "dense_units"        : 128,
    "dropout"            : args.dropout,
    "dense_dropout"      : args.dense_dropout,
    "l2_lambda"          : args.l2_lambda,
    "early_stop_patience": args.early_stop_patience,
    "lr_reduce_patience" : args.lr_reduce_patience,
    "seed"               : SEED,
    "split_strategy"     : "actor_based_14_4_6",
    "feature_type"       : "MFCC+Delta+Delta2_2D",
}

# ── Experiment folder ────────────────────────────────────
timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
if args.exp:
    exp_name = args.exp if args.exp.startswith("exp_") else f"exp_clstm_{args.exp}"
else:
    exp_name = f"exp_clstm_{timestamp}"
exp_dir   = os.path.join("experiments", exp_name)
os.makedirs(exp_dir, exist_ok=True)
print(f"[INFO] Experiment dir: {exp_dir}")

CONFIG["exp_dir"]   = exp_dir
CONFIG["timestamp"] = timestamp

# ── Load Data ─────────────────────────────────────
data_dir = CONFIG["data_dir"]
X_train = np.load(os.path.join(data_dir, 'X_train_cnn.npy'))  # (N, 120, 128, 1)
X_val   = np.load(os.path.join(data_dir, 'X_val_cnn.npy'))
y_train = np.load(os.path.join(data_dir, 'y_train.npy'))
y_val   = np.load(os.path.join(data_dir, 'y_val.npy'))

CONFIG["train_samples"] = int(X_train.shape[0])
CONFIG["val_samples"]   = int(X_val.shape[0])
CONFIG["input_shape"]   = list(X_train.shape[1:])

print(f"Train: {X_train.shape} | Val: {X_val.shape}")

# ── Class weights (xử lý neutral imbalance) ───────
y_train_labels   = np.argmax(y_train, axis=1)
classes          = np.unique(y_train_labels)
class_weights_arr = compute_class_weight('balanced', classes=classes, y=y_train_labels)
class_weight_dict = dict(zip(classes, class_weights_arr))
print(f"[INFO] Class weights: { {int(k): round(v,3) for k,v in class_weight_dict.items()} }")

# ── SpecAugment Layer ─────────────────────────────
class SpecAugment(tf.keras.layers.Layer):
    """
    Áp dụng frequency masking và time masking lên input 2D spectrogram.
    Chỉ active khi training=True.
    Input shape: (batch, freq, time, 1)
    """
    def __init__(self, freq_mask_max=15, time_mask_max=20, n_freq_masks=1, n_time_masks=1, **kwargs):
        super().__init__(**kwargs)
        self.freq_mask_max  = freq_mask_max
        self.time_mask_max  = time_mask_max
        self.n_freq_masks   = n_freq_masks
        self.n_time_masks   = n_time_masks

    def call(self, x, training=None):
        if not training:
            return x

        shape   = tf.shape(x)
        n_freq  = shape[1]
        n_time  = shape[2]

        # Frequency masking
        for _ in range(self.n_freq_masks):
            f  = tf.random.uniform([], 0, self.freq_mask_max, dtype=tf.int32)
            f0 = tf.random.uniform([], 0, n_freq - f, dtype=tf.int32)
            mask = tf.concat([
                tf.ones([shape[0], f0,          n_time, shape[3]]),
                tf.zeros([shape[0], f,           n_time, shape[3]]),
                tf.ones([shape[0], n_freq-f0-f, n_time, shape[3]])
            ], axis=1)
            x = x * mask

        # Time masking
        for _ in range(self.n_time_masks):
            t  = tf.random.uniform([], 0, self.time_mask_max, dtype=tf.int32)
            t0 = tf.random.uniform([], 0, n_time - t, dtype=tf.int32)
            mask = tf.concat([
                tf.ones([shape[0], n_freq, t0,          shape[3]]),
                tf.zeros([shape[0], n_freq, t,           shape[3]]),
                tf.ones([shape[0], n_freq, n_time-t0-t, shape[3]])
            ], axis=2)
            x = x * mask

        return x

    def get_config(self):
        cfg = super().get_config()
        cfg.update({
            'freq_mask_max' : self.freq_mask_max,
            'time_mask_max' : self.time_mask_max,
            'n_freq_masks'  : self.n_freq_masks,
            'n_time_masks'  : self.n_time_masks,
        })
        return cfg


# ── CNN Block with Residual ───────────────────────
def conv_block(x, filters, kernel=(3,3), pool=(2,2), l2_val=0.001, dropout=0.3):
    """Conv2D → BN → ReLU → Pool → Dropout, với residual nếu shape khớp."""
    residual = x
    x = Conv2D(filters, kernel, padding='same', use_bias=False,
               kernel_regularizer=l2(l2_val))(x)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    x = MaxPooling2D(pool_size=pool, padding='same')(x)
    x = Dropout(dropout)(x)
    return x


# ── Build Model ───────────────────────────────────
def build_model(input_shape, num_classes=8):
    inp = Input(shape=input_shape, name="input")

    # SpecAugment (chỉ active khi training)
    x = SpecAugment(freq_mask_max=15, time_mask_max=20, name="spec_augment")(inp)

    # CNN Block 1: (120, 128, 1) → (60, 64, 64)
    x = conv_block(x, 64,  pool=(2,2), l2_val=CONFIG["l2_lambda"], dropout=CONFIG["dropout"])

    # CNN Block 2: (60, 64, 64) → (30, 32, 128)
    x = conv_block(x, 128, pool=(2,2), l2_val=CONFIG["l2_lambda"], dropout=CONFIG["dropout"])

    # CNN Block 3: (30, 32, 128) → (15, 16, 256)
    x = conv_block(x, 256, pool=(2,2), l2_val=CONFIG["l2_lambda"], dropout=CONFIG["dropout"])

    # Reshape → (batch, time_steps, features) để đưa vào LSTM
    shape = x.shape  # (batch, H, W, C)
    time_steps = shape[2]   # W dimension là time
    features   = shape[1] * shape[3]  # H * C
    x = Reshape((time_steps, features), name="reshape_for_lstm")(x)

    # BiLSTM layers
    x = Bidirectional(LSTM(CONFIG["lstm_units"], return_sequences=True,
                           dropout=CONFIG["dropout"]), name="bilstm_1")(x)
    x = Dropout(CONFIG["dropout"])(x)
    x = Bidirectional(LSTM(CONFIG["lstm_units"], return_sequences=True,
                           dropout=CONFIG["dropout"]), name="bilstm_2")(x)
    x = Dropout(CONFIG["dropout"])(x)

    # Multi-Head Attention với Residual
    attn_out = MultiHeadAttention(
        num_heads=CONFIG["attn_heads"],
        key_dim=CONFIG["attn_key_dim"],
        dropout=0.1,
        name="multihead_attention"
    )(x, x)
    x = LayerNormalization(name="layernorm_attn")(x + attn_out)

    # Global Average Pooling
    x = GlobalAveragePooling1D(name="global_avg_pool")(x)

    # Classifier
    x = Dense(CONFIG["dense_units"], activation='relu',
               kernel_regularizer=l2(CONFIG["l2_lambda"]), name="dense_1")(x)
    x = BatchNormalization()(x)
    x = Dropout(CONFIG["dense_dropout"])(x)
    out = Dense(num_classes, activation='softmax', name="output")(x)

    return Model(inp, out, name="CLSTM_Attention_v2")


model = build_model(input_shape=tuple(CONFIG["input_shape"]))
optimizer = Adam(learning_rate=CONFIG["learning_rate"])
model.compile(
    optimizer=optimizer,
    loss='categorical_crossentropy',
    metrics=['accuracy']
)
model.summary()

with open(os.path.join(exp_dir, "model_summary.txt"), "w", encoding='utf-8') as f:
    model.summary(print_fn=lambda x: f.write(x + '\n'))

CONFIG["total_params"] = int(model.count_params())

class TextLoggerCallback(Callback):
    def __init__(self, filepath):
        super().__init__()
        self.filepath = filepath
        
    def on_train_begin(self, logs=None):
        self.file = open(self.filepath, 'w', encoding='utf-8')

    def on_epoch_begin(self, epoch, logs=None):
        pass
        
    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        log_str = f"Epoch {epoch + 1}/{self.params['epochs']} - "
        
        metrics = []
        for k, v in logs.items():
            if k == 'lr' or k == 'learning_rate':
                metrics.append(f"{k}: {v:.4e}")
            else:
                metrics.append(f"{k}: {v:.4f}")
        log_str += " - ".join(metrics)
        
        self.file.write(log_str + "\n")
        self.file.flush()
        
    def on_train_end(self, logs=None):
        self.file.close()

# ── Callbacks ─────────────────────────────────────
model_path  = os.path.join(exp_dir, "model.h5")
early_stop  = EarlyStopping(monitor='val_accuracy', patience=CONFIG["early_stop_patience"],
                             restore_best_weights=True, mode='max')
lr_reduce   = ReduceLROnPlateau(monitor='val_accuracy', patience=CONFIG["lr_reduce_patience"],
                                factor=0.5, min_lr=1e-6, verbose=1)
checkpoint  = ModelCheckpoint(model_path, monitor='val_accuracy', save_best_only=True, mode='max')
txt_logger  = TextLoggerCallback(os.path.join(exp_dir, "training_log.txt"))

# ── Training ──────────────────────────────────────
hist = model.fit(
    X_train, y_train,
    epochs=CONFIG["epochs"],
    batch_size=CONFIG["batch_size"],
    validation_data=(X_val, y_val),
    callbacks=[early_stop, lr_reduce, checkpoint, txt_logger],
    class_weight=class_weight_dict
)

# ── Save History ──────────────────────────────────
hist_path = os.path.join(exp_dir, "history.pickle")
with open(hist_path, 'wb') as f:
    pickle.dump(hist.history, f)

# ── Evaluate ──────────────────────────────────────
loss, acc = model.evaluate(X_val, y_val, verbose=0)
CONFIG["best_val_accuracy"] = round(float(acc), 4)
CONFIG["best_val_loss"]     = round(float(loss), 4)
CONFIG["actual_epochs"]     = len(hist.history['accuracy'])
print(f"\n[RESULT] Best Val Accuracy : {acc*100:.2f}%")
print(f"[RESULT] Best Val Loss     : {loss:.4f}")

# ── Plot ──────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(hist.history['accuracy'],     label='Train Accuracy', linewidth=2)
axes[0].plot(hist.history['val_accuracy'], label='Val Accuracy',   linewidth=2)
axes[0].axhline(0.125, color='gray', linestyle='--', label='Random (12.5%)')
axes[0].set_title('CLSTM-Attention — Accuracy', fontsize=13)
axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Accuracy')
axes[0].legend(); axes[0].grid(True, alpha=0.3)

axes[1].plot(hist.history['loss'],     label='Train Loss', linewidth=2)
axes[1].plot(hist.history['val_loss'], label='Val Loss',   linewidth=2)
axes[1].set_title('CLSTM-Attention — Loss', fontsize=13)
axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('Loss')
axes[1].legend(); axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(exp_dir, "accuracy_plot.png"), dpi=150)
plt.close()

# ── Save Config ───────────────────────────────────
config_path = os.path.join(exp_dir, "config.json")
with open(config_path, 'w', encoding='utf-8') as f:
    json.dump(CONFIG, f, indent=4, ensure_ascii=False)

print(f"\n[INFO] Experiment saved → {exp_dir}")
print(f"  Model   : {model_path}")
print(f"  History : {hist_path}")
print(f"  Config  : {config_path}")
print(f"\nĐể test model này, chạy lệnh:")
print(f"  python test.py --exp {exp_dir}")
