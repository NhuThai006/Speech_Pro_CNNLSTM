# ==================================================
# 03_model_lstm.py — Train BiLSTM với 2D MFCC features
# ==================================================
"""
Train BiLSTM model.
Input: (N, 128, 120) — 128 time-steps, 120 features (MFCC+Δ+ΔΔ) mỗi step.
Cải tiến so với v1:
  - Dùng 2D MFCC (128 time steps × 120 features) thay vì flat vector (2376,1)
  - Bidirectional LSTM thay vì đơn hướng
  - class_weight để xử lý neutral imbalance

Cách chạy:
  python 03_model_lstm.py
  python 03_model_lstm.py --epochs 80 --lr 0.0005 --dropout 0.3 --seed 123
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
from keras.models import Sequential
from keras.layers import (
    Bidirectional, LSTM, Dense, Dropout, BatchNormalization, Input
)
from keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, CSVLogger, Callback
from keras.regularizers import l2
from keras.optimizers import Adam
from sklearn.utils.class_weight import compute_class_weight

import warnings
warnings.filterwarnings("ignore")

# ── Argparse ──────────────────────────────────────
parser = argparse.ArgumentParser(description="Train BiLSTM cho Speech Emotion Recognition")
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
parser.add_argument('--exp',                 type=str,   default=None,
                    help='Tên experiment tùy chọn (vd: lstm_v2). '
                         'Nếu không truyền sẽ tự sinh theo timestamp.')
args = parser.parse_args()
print(f"[CONFIG] {vars(args)}")

# ── Seed ──────────────────────────────────────────
SEED = args.seed
os.environ['PYTHONHASHSEED'] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# ── Config ────────────────────────────────────────
CONFIG = {
    "model_type"          : "LSTM",
    "data_dir"            : args.data_dir,
    "epochs"              : args.epochs,
    "batch_size"          : args.batch_size,
    "learning_rate"       : args.lr,
    "lstm_units"          : 128,
    "lstm_layers"         : 3,
    "dropout"             : args.dropout,
    "dense_dropout"       : args.dense_dropout,
    "l2_lambda"           : args.l2_lambda,
    "early_stop_patience" : args.early_stop_patience,
    "lr_reduce_patience"  : args.lr_reduce_patience,
    "seed"                : SEED,
    "split_strategy"      : "actor_based_14_4_6",
    "feature_type"        : "MFCC+Delta+Delta2_2D",
    "architecture"        : "BiLSTM",
}

# ── Experiment folder ────────────────────────────────────
timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
if args.exp:
    exp_name = args.exp if args.exp.startswith("exp_") else f"exp_lstm_{args.exp}"
else:
    exp_name = f"exp_lstm_{timestamp}"
exp_dir   = os.path.join("experiments", exp_name)
os.makedirs(exp_dir, exist_ok=True)
print(f"[INFO] Experiment dir: {exp_dir}")

CONFIG["exp_dir"]   = exp_dir
CONFIG["timestamp"] = timestamp

# ── Load Data ─────────────────────────────────────
# LSTM nhận (N, 128, 120): 128 time steps, 120 features per step
data_dir = CONFIG["data_dir"]
X_train = np.load(os.path.join(data_dir, 'X_train_lstm.npy'))  # (N, 128, 120)
X_val   = np.load(os.path.join(data_dir, 'X_val_lstm.npy'))
y_train = np.load(os.path.join(data_dir, 'y_train.npy'))
y_val   = np.load(os.path.join(data_dir, 'y_val.npy'))

CONFIG["train_samples"] = int(X_train.shape[0])
CONFIG["val_samples"]   = int(X_val.shape[0])
CONFIG["input_shape"]   = list(X_train.shape[1:])  # [128, 120]

print(f"Train: {X_train.shape} | Val: {X_val.shape}")

# ── Class weights ─────────────────────────────────
y_labels          = np.argmax(y_train, axis=1)
class_weights_arr = compute_class_weight('balanced', classes=np.unique(y_labels), y=y_labels)
class_weight_dict = dict(enumerate(class_weights_arr))
print(f"[INFO] Class weights: { {int(k): round(v,3) for k,v in class_weight_dict.items()} }")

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
model_path = os.path.join(exp_dir, "model.h5")
early_stop = EarlyStopping(monitor='val_accuracy', patience=CONFIG["early_stop_patience"],
                            restore_best_weights=True, mode='max')
lr_reduce  = ReduceLROnPlateau(monitor='val_accuracy', patience=CONFIG["lr_reduce_patience"],
                               factor=0.5, min_lr=1e-6, verbose=1)
checkpoint = ModelCheckpoint(model_path, monitor='val_accuracy', save_best_only=True, mode='max')
txt_logger = TextLoggerCallback(os.path.join(exp_dir, "training_log.txt"))

# ── Model Definition ──────────────────────────────
# Input: (128, 120) — 128 time steps × 120 MFCC+delta features
model = Sequential([
    Input(shape=(X_train.shape[1], X_train.shape[2])),
    Bidirectional(LSTM(CONFIG["lstm_units"], return_sequences=True)),
    Dropout(CONFIG["dropout"]),

    Bidirectional(LSTM(CONFIG["lstm_units"], return_sequences=True)),
    Dropout(CONFIG["dropout"]),

    Bidirectional(LSTM(CONFIG["lstm_units"])),
    Dropout(CONFIG["dense_dropout"]),

    Dense(128, activation='relu', kernel_regularizer=l2(CONFIG["l2_lambda"])),
    BatchNormalization(),
    Dropout(CONFIG["dense_dropout"]),
    Dense(8, activation='softmax')
])

optimizer = Adam(learning_rate=CONFIG["learning_rate"])
model.compile(loss='categorical_crossentropy', optimizer=optimizer, metrics=['accuracy'])
model.summary()

with open(os.path.join(exp_dir, "model_summary.txt"), "w", encoding='utf-8') as f:
    model.summary(print_fn=lambda x: f.write(x + '\n'))

CONFIG["total_params"] = int(model.count_params())

# ── Training ──────────────────────────────────────
hist = model.fit(
    X_train, y_train,
    epochs=CONFIG["epochs"],
    validation_data=(X_val, y_val),
    batch_size=CONFIG["batch_size"],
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
axes[0].set_title('BiLSTM — Accuracy', fontsize=13)
axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Accuracy')
axes[0].legend(); axes[0].grid(True, alpha=0.3)

axes[1].plot(hist.history['loss'],     label='Train Loss', linewidth=2)
axes[1].plot(hist.history['val_loss'], label='Val Loss',   linewidth=2)
axes[1].set_title('BiLSTM — Loss', fontsize=13)
axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('Loss')
axes[1].legend(); axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(exp_dir, "accuracy_plot.png"), dpi=150)
plt.close()

# ── Save Config ───────────────────────────────────
config_path = os.path.join(exp_dir, "config.json")
with open(config_path, 'w', encoding='utf-8') as f:
    json.dump(CONFIG, f, indent=4, ensure_ascii=False)

print(f"\n[INFO] Experiment saved -> {exp_dir}")
print(f"  Model   : {model_path}")
print(f"  History : {hist_path}")
print(f"  Config  : {config_path}")
print(f"\nĐể test model này, chạy lệnh:")
print(f"  python test.py --exp {exp_dir}")
