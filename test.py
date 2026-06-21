#!/usr/bin/env python
# ==================================================
# test.py — Universal Test/Inference Script v2
# ==================================================
"""
Sử dụng:
  1) Evaluate toàn bộ tập TEST (tên đầy đủ):
     python test.py --exp experiments/exp_cnn_20240620_123456

  2) Evaluate tập TEST (tên ngắn → tự tìm experiment MỚI NHẤT):
     python test.py --exp cnn
     python test.py --exp lstm
     python test.py --exp clstm

  3) Inference một file .wav:
     python test.py --exp cnn --audio path/to/audio.wav

Tự động detect input shape từ config.json:
  - CNN / CLSTM : (N, 120, 128, 1)  ← 2D Conv input
  - LSTM        : (N, 128, 120)      ← BiLSTM input
"""

import argparse
import os
import json
import pickle
import numpy as np
import librosa
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from keras.models import load_model
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns

import warnings
warnings.filterwarnings("ignore")

# ── Feature extraction constants ──────────────────
N_MFCC  = 40
MAX_LEN = 128
DURATION = 3.0
OFFSET   = 0.5
SR       = 22050


# ════════════════════════════════════════════════════════
#  Feature Extraction (phải giống hệt prepro.py)
# ════════════════════════════════════════════════════════
def extract_2d(data, sr=SR, n_mfcc=N_MFCC, max_len=MAX_LEN):
    """
    Trả về MFCC + Delta + Delta-Delta dạng 2D: (3*n_mfcc, max_len).
    Giống hệt hàm extract_2d() trong prepro.py.
    """
    mfcc_feat = librosa.feature.mfcc(y=data, sr=sr, n_mfcc=n_mfcc, n_fft=2048, hop_length=512)
    delta1    = librosa.feature.delta(mfcc_feat)
    delta2    = librosa.feature.delta(mfcc_feat, order=2)
    feat_2d   = np.vstack([mfcc_feat, delta1, delta2])  # (120, T)

    T = feat_2d.shape[1]
    if T >= max_len:
        feat_2d = feat_2d[:, :max_len]
    else:
        feat_2d = np.pad(feat_2d, ((0, 0), (0, max_len - T)), mode='constant')

    return feat_2d  # (120, max_len)


# ════════════════════════════════════════════════════════
#  Load Experiment
# ════════════════════════════════════════════════════════
def load_experiment(exp_dir):
    config_path = os.path.join(exp_dir, "config.json")
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Không tìm thấy config.json trong: {exp_dir}")

    with open(config_path, 'r', encoding='utf-8') as f:
        config = json.load(f)

    model_path = os.path.join(exp_dir, "model.h5")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Không tìm thấy model.h5 trong: {exp_dir}")

    data_dir     = config.get("data_dir", "processed_data")
    scaler_path  = os.path.join(data_dir, "scaler.pickle")
    encoder_path = os.path.join(data_dir, "encoder.pickle")

    print(f"\n{'='*55}")
    print(f"  EXPERIMENT : {os.path.basename(exp_dir)}")
    print(f"  Model Type : {config.get('model_type', 'N/A')}")
    print(f"  Feature    : {config.get('feature_type', 'N/A')}")
    print(f"  Timestamp  : {config.get('timestamp', 'N/A')}")
    print(f"  Input Shape: {config.get('input_shape', 'N/A')}")
    print(f"  Val Acc    : {config.get('best_val_accuracy', 'N/A')}")
    print(f"  Val Loss   : {config.get('best_val_loss', 'N/A')}")
    print(f"  LR         : {config.get('learning_rate', 'N/A')}")
    print(f"  Split      : {config.get('split_strategy', 'N/A')}")
    print(f"{'='*55}\n")

    # Load custom objects cho CLSTM với SpecAugment
    model = load_model(model_path, compile=False)
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

    with open(scaler_path, 'rb') as f:
        scaler = pickle.load(f)
    with open(encoder_path, 'rb') as f:
        encoder = pickle.load(f)

    return model, scaler, encoder, config


# ════════════════════════════════════════════════════════
#  Mode 1: Full Evaluation trên tập TEST
# ════════════════════════════════════════════════════════
def evaluate_on_test(exp_dir, model, scaler, encoder, config):
    model_type = config.get("model_type", "CNN").upper()
    data_dir   = config.get("data_dir", "processed_data")

    # Chọn đúng định dạng dữ liệu
    if model_type == "LSTM":
        X_test = np.load(os.path.join(data_dir, "X_test_lstm.npy"))  # (N, 128, 120)
    else:
        X_test = np.load(os.path.join(data_dir, "X_test_cnn.npy"))   # (N, 120, 128, 1)

    y_test = np.load(os.path.join(data_dir, "y_test.npy"))
    print(f"[INFO] Test set shape : {X_test.shape}")

    # Evaluate
    loss, acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"\n[RESULT] Test Accuracy : {acc*100:.2f}%")
    print(f"[RESULT] Test Loss     : {loss:.4f}\n")

    # Predictions
    y_pred_proba  = model.predict(X_test, verbose=0)
    y_pred_labels = encoder.inverse_transform(y_pred_proba).flatten()
    y_true_labels = encoder.inverse_transform(y_test).flatten()

    report_str = classification_report(y_true_labels, y_pred_labels)
    print("Classification Report:")
    print("-" * 55)
    print(report_str)

    # Lưu text report
    result_txt_path = os.path.join(exp_dir, "test_result.txt")
    with open(result_txt_path, "w", encoding="utf-8") as f:
        f.write(f"=== TEST RESULT FOR {model_type} ===\n")
        f.write(f"Test Accuracy : {acc*100:.2f}%\n")
        f.write(f"Test Loss     : {loss:.4f}\n\n")
        f.write("Classification Report:\n")
        f.write("-" * 55 + "\n")
        f.write(report_str + "\n")

    # Confusion Matrix
    cm = confusion_matrix(y_true_labels, y_pred_labels, labels=encoder.categories_[0])
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(cm, annot=True, fmt='g', cmap='Blues', linewidths=0.5,
                xticklabels=encoder.categories_[0],
                yticklabels=encoder.categories_[0], ax=ax)
    ax.set_title(f'Confusion Matrix — {model_type} (Test Set)', fontsize=13)
    ax.set_xlabel('Predicted Label')
    ax.set_ylabel('True Label')
    plt.tight_layout()

    cm_path = os.path.join(exp_dir, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=150)
    plt.close()
    print(f"[INFO] Confusion matrix saved -> {cm_path}")
    print(f"[INFO] Text results saved    -> {result_txt_path}")

    # Lưu vào config
    config["test_accuracy"] = round(float(acc), 4)
    config["test_loss"]     = round(float(loss), 4)
    config_path = os.path.join(exp_dir, "config.json")
    with open(config_path, 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=4, ensure_ascii=False)


# ════════════════════════════════════════════════════════
#  Mode 2: Single-file Inference
# ════════════════════════════════════════════════════════
def predict_audio(audio_path, model, scaler, encoder, config):
    """
    Inference một file .wav. Tự động detect model type và reshape đúng.
    """
    model_type  = config.get("model_type", "CNN").upper()
    input_shape = config.get("input_shape")
    if input_shape is None:
        raise ValueError("config.json thiếu 'input_shape'. Hãy retrain model.")

    print(f"[INFO] Loading audio : {audio_path}")
    print(f"[INFO] Model type    : {model_type}")
    print(f"[INFO] Input shape   : {input_shape}")

    # 1. Load và extract 2D features
    data, sr  = librosa.load(audio_path, duration=DURATION, offset=OFFSET)
    feat_2d   = extract_2d(data, sr)    # (120, 128)
    feat_2d   = np.nan_to_num(feat_2d)

    # 2. Scale (flatten → scale → reshape)
    C, T        = feat_2d.shape
    feat_flat   = feat_2d.reshape(1, C * T)
    feat_scaled = scaler.transform(feat_flat)
    feat_2d_s   = feat_scaled.reshape(C, T)

    # 3. Reshape về đúng format model
    if model_type == "LSTM":
        # (128, 120)
        feat_input = feat_2d_s.T[np.newaxis, ...]   # (1, 128, 120)
    else:
        # CNN / CLSTM: (120, 128, 1)
        feat_input = feat_2d_s[np.newaxis, ..., np.newaxis]  # (1, 120, 128, 1)

    # 4. Predict
    pred_proba  = model.predict(feat_input, verbose=0)
    pred_label  = encoder.inverse_transform(pred_proba)[0][0]
    confidence  = float(np.max(pred_proba)) * 100

    # 5. Top-3 predictions
    top3_idx = np.argsort(pred_proba[0])[::-1][:3]
    classes  = encoder.categories_[0]

    print(f"\n{'='*45}")
    print(f"  Model    : {model_type}")
    print(f"  Audio    : {os.path.basename(audio_path)}")
    print(f"  >>  Predicted Emotion : {pred_label.upper()}")
    print(f"  >>  Confidence        : {confidence:.1f}%")
    print(f"\n  Top-3 Predictions:")
    for rank, idx in enumerate(top3_idx, 1):
        print(f"    {rank}. {classes[idx]:12s}  {pred_proba[0][idx]*100:.1f}%")
    print(f"{'='*45}\n")

    return pred_label, confidence


# ════════════════════════════════════════════════════════
#  Resolve experiment path (hỗ trợ tên ngắn: cnn / lstm / clstm)
# ════════════════════════════════════════════════════════
SHORTNAME_MAP = {
    "cnn"  : "exp_cnn_",
    "lstm" : "exp_lstm_",
    "clstm": "exp_clstm_",
}

def resolve_exp_dir(exp_arg, experiments_root="experiments"):
    """
    Nếu exp_arg là tên ngắn (cnn / lstm / clstm),
    tự động tìm subfolder exp_<model>_<timestamp> MỚI NHẤT trong experiments/.
    Nếu exp_arg đã là đường dẫn hợp lệ, trả về nguyên xi.
    """
    # Nếu đã là thư mục tồn tại → dùng luôn
    if os.path.isdir(exp_arg):
        return exp_arg

    # Kiểm tra xem có phải tên ngắn không
    key = exp_arg.strip().lower()
    prefix = SHORTNAME_MAP.get(key)
    if prefix is None:
        # Có thể tên ngắn không có trong map nhưng vẫn là prefix hợp lệ
        # Thử match bất kỳ folder bắt đầu bằng exp_<key>_
        prefix = f"exp_{key}_"

    if not os.path.isdir(experiments_root):
        return exp_arg  # để main() báo lỗi

    # Tìm tất cả folder khớp prefix
    matches = [
        d for d in os.listdir(experiments_root)
        if d.startswith(prefix) and os.path.isdir(os.path.join(experiments_root, d))
    ]

    if not matches:
        print(f"[ERROR] Không tìm thấy experiment nào với prefix '{prefix}' trong '{experiments_root}/'.")
        print(f"[INFO]  Các experiment hiện có:")
        all_exps = sorted(os.listdir(experiments_root))
        for e in all_exps:
            print(f"          {e}")
        return None

    # Sắp xếp theo tên (timestamp dạng YYYYMMDD_HHMMSS nên sort tên = sort thời gian)
    latest = sorted(matches)[-1]
    resolved = os.path.join(experiments_root, latest)
    print(f"[INFO] Resolved '{exp_arg}' → '{resolved}'")
    return resolved


# ════════════════════════════════════════════════════════
#  Main
# ════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(
        description="Test Speech Emotion Recognition model từ experiment folder."
    )
    parser.add_argument(
        '--exp', type=str, required=True,
        help=(
            'Experiment folder hoặc tên ngắn model. '
            'Ví dụ: experiments/exp_cnn_20240620_123456  HOẶC  cnn / lstm / clstm '
            '(tự động tìm experiment MỚI NHẤT của model đó)'
        )
    )
    parser.add_argument('--audio', type=str, default=None,
                        help='(Tùy chọn) File .wav để inference. Bỏ qua → evaluate tập TEST.')
    args = parser.parse_args()

    # ── Auto-resolve tên ngắn ──────────────────────────
    exp_dir = resolve_exp_dir(args.exp)
    if exp_dir is None:
        return

    if not os.path.isdir(exp_dir):
        print(f"[ERROR] Không tìm thấy experiment folder: {exp_dir}")
        return

    model, scaler, encoder, config = load_experiment(exp_dir)

    if args.audio:
        if not os.path.exists(args.audio):
            print(f"[ERROR] Không tìm thấy file audio: {args.audio}")
            return
        predict_audio(args.audio, model, scaler, encoder, config)
    else:
        evaluate_on_test(exp_dir, model, scaler, encoder, config)


if __name__ == "__main__":
    main()