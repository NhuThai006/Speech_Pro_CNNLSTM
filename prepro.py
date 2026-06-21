# ==================================================
# prepro.py — Data Preprocessing v2
# ==================================================
"""
Load RAVDESS, split by actor (train/val/test), augment train,
extract 2D features (MFCC + Delta + Delta-Delta), and save to `processed_data/`.

Feature format:
  - CNN / CLSTM : (N, 120, 128, 1)   ← 2D image for Conv2D
  - LSTM        : (N, 128, 120)       ← 128 time-steps, 120 features each

Thay đổi so với v1:
  * Không còn flatten MFCC → giữ nguyên cấu trúc 2D (freq × time)
  * Thêm delta + delta-delta → 120 kênh thay vì 20
  * Thêm time-stretch augmentation
  * Oversample neutral (chỉ có 24 mẫu/split vs 48 của các lớp khác)
  * StandardScaler fit trên từng sample theo axis=-1 (MinMaxScaler per feature)
"""

import pandas as pd
import numpy as np
import os
import pickle
import librosa
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from tqdm import tqdm
import timeit
import warnings
warnings.filterwarnings("ignore")

# ── Paths ────────────────────────────────────────
data_dir   = r"D:\university\HKII_25_26\02\SP\final_project\CNN_LSTM\Speech-Emotion-Recognition-with-CNN-LSTM-CLSTM\data"
output_dir = "processed_data"
os.makedirs(output_dir, exist_ok=True)

# ── Tìm thư mục RAVDESS ──────────────────────────
sub_dir = os.path.join(data_dir, 'audio_speech_actors_01-24')
ravdess = sub_dir if (os.path.exists(sub_dir) and len(os.listdir(sub_dir)) > 0) else data_dir
print("Reading data from:", ravdess)

# ── Đọc file paths ────────────────────────────────
file_emotion, file_path, file_actor = [], [], []
actors = [d for d in os.listdir(ravdess) if d.startswith('Actor_')]
for actor_dir in actors:
    actor_path = os.path.join(ravdess, actor_dir)
    if not os.path.isdir(actor_path):
        continue
    actor_id = int(actor_dir.split('_')[1])
    for f in os.listdir(actor_path):
        if not f.endswith('.wav'):
            continue
        part = f.split('.')[0].split('-')
        file_emotion.append(int(part[2]))
        file_path.append(os.path.join(actor_path, f))
        file_actor.append(actor_id)

df = pd.DataFrame({'Emotions': file_emotion, 'Path': file_path, 'Actor': file_actor})
emotions_map = {1:'neutral',2:'calm',3:'happy',4:'sad',5:'angry',6:'fear',7:'disgust',8:'surprise'}
df['Emotions'] = df['Emotions'].replace(emotions_map)
print(df['Emotions'].value_counts())

# ── Actor split (gender-stratified) ──────────────
np.random.seed(42)
males   = [i for i in range(1, 25) if i % 2 != 0]  # actors 1..23 odd
females = [i for i in range(1, 25) if i % 2 == 0]  # actors 2..24 even
np.random.shuffle(males)
np.random.shuffle(females)

train_actors = males[:7]  + females[:7]   # 14 actors
val_actors   = males[7:9] + females[7:9]  # 4 actors
test_actors  = males[9:]  + females[9:]   # 6 actors

print(f"Train actors: {sorted(train_actors)}")
print(f"Val   actors: {sorted(val_actors)}")
print(f"Test  actors: {sorted(test_actors)}")

train_data = df[df['Actor'].isin(train_actors)].reset_index(drop=True)
val_data   = df[df['Actor'].isin(val_actors)].reset_index(drop=True)
test_data  = df[df['Actor'].isin(test_actors)].reset_index(drop=True)
print(f"Train: {len(train_data)} | Val: {len(val_data)} | Test: {len(test_data)}")

# ── Hyperparams feature extraction ───────────────
N_MFCC   = 40    # 40 MFCC coefficients
MAX_LEN  = 128   # số time frames cố định (axis=1 của output)
DURATION = 3.0   # giây load mỗi file
OFFSET   = 0.5   # bỏ qua 0.5s đầu (silence)
SR       = 22050

# ── Augmentation helpers ──────────────────────────
def _noise(data):
    amp = 0.035 * np.random.uniform() * np.amax(np.abs(data))
    return data + amp * np.random.normal(size=data.shape[0])

def _pitch(data, sr, n_steps=2.0):
    return librosa.effects.pitch_shift(y=data, sr=sr, n_steps=n_steps)

def _time_stretch(data, rate=None):
    rate = rate if rate is not None else np.random.uniform(0.85, 1.15)
    return librosa.effects.time_stretch(y=data, rate=rate)

# ── Feature extraction ────────────────────────────
def extract_2d(data, sr=SR, n_mfcc=N_MFCC, max_len=MAX_LEN):
    """
    Trả về ma trận 2D shape (3*n_mfcc, max_len):
      - Hàng 0..n_mfcc-1       : MFCC
      - Hàng n_mfcc..2*n_mfcc-1: Delta MFCC
      - Hàng 2*n_mfcc..3*n-1   : Delta-Delta MFCC
    """
    mfcc_feat  = librosa.feature.mfcc(y=data, sr=sr, n_mfcc=n_mfcc, n_fft=2048, hop_length=512)
    delta1     = librosa.feature.delta(mfcc_feat)
    delta2     = librosa.feature.delta(mfcc_feat, order=2)
    feat_2d    = np.vstack([mfcc_feat, delta1, delta2])   # (120, T)

    # Pad / truncate time axis
    T = feat_2d.shape[1]
    if T >= max_len:
        feat_2d = feat_2d[:, :max_len]
    else:
        feat_2d = np.pad(feat_2d, ((0, 0), (0, max_len - T)), mode='constant')

    return feat_2d  # (120, max_len)


def get_features(path, augment=False):
    """Load file và trả về list các 2D feature arrays."""
    data, sr = librosa.load(path, duration=DURATION, offset=OFFSET)
    results  = [extract_2d(data, sr)]

    if augment:
        # Noise
        results.append(extract_2d(_noise(data), sr))
        # Pitch up
        results.append(extract_2d(_pitch(data, sr, n_steps=2.0), sr))
        # Pitch down
        results.append(extract_2d(_pitch(data, sr, n_steps=-2.0), sr))
        # Time stretch slow
        results.append(extract_2d(_time_stretch(data, rate=0.9), sr))
        # Time stretch fast
        results.append(extract_2d(_time_stretch(data, rate=1.1), sr))

    return results  # 1 item (no aug) or 6 items (with aug)


def process_dataset(df_data, augment=False, extra_neutral=False):
    """
    Trích xuất features cho toàn bộ dataset.
    extra_neutral=True → augment thêm x2 cho class neutral để cân bằng.
    """
    X, Y = [], []
    for path, emotion in tqdm(zip(df_data.Path, df_data.Emotions), total=len(df_data)):
        try:
            do_aug   = augment
            n_copies = 1  # bao nhiêu lần augment thêm cho neutral
            feats = get_features(path, augment=do_aug)
            for feat in feats:
                X.append(feat)
                Y.append(emotion)

            # Oversample neutral thêm 1 lần nữa với noise khác
            if extra_neutral and emotion == 'neutral':
                data, sr = librosa.load(path, duration=DURATION, offset=OFFSET)
                extra = extract_2d(_noise(_pitch(data, sr, n_steps=1.0)), sr)
                X.append(extra)
                Y.append(emotion)

        except Exception as e:
            print(f"[WARN] Bỏ qua {path}: {e}")

    return np.array(X), np.array(Y)


# ── Extract features ──────────────────────────────
start = timeit.default_timer()

print("\nProcessing training data (augmentation ON + neutral oversample)...")
X_train_raw, Y_train_raw = process_dataset(train_data, augment=True,  extra_neutral=True)

print("Processing validation data (no augmentation)...")
X_val_raw,   Y_val_raw   = process_dataset(val_data,   augment=False, extra_neutral=False)

print("Processing testing data (no augmentation)...")
X_test_raw,  Y_test_raw  = process_dataset(test_data,  augment=False, extra_neutral=False)

print(f"\nExtraction time: {timeit.default_timer() - start:.1f}s")
print(f"X_train shape: {X_train_raw.shape}")   # (N_train, 120, 128)
print(f"X_val   shape: {X_val_raw.shape}")
print(f"X_test  shape: {X_test_raw.shape}")

# ── NaN / Inf cleanup ─────────────────────────────
X_train_raw = np.nan_to_num(X_train_raw)
X_val_raw   = np.nan_to_num(X_val_raw)
X_test_raw  = np.nan_to_num(X_test_raw)

# ── Label encoding ────────────────────────────────
encoder = OneHotEncoder(sparse_output=False)
y_train = encoder.fit_transform(Y_train_raw.reshape(-1, 1))
y_val   = encoder.transform(Y_val_raw.reshape(-1, 1))
y_test  = encoder.transform(Y_test_raw.reshape(-1, 1))
print(f"\nClasses: {encoder.categories_[0]}")
print(f"y_train shape: {y_train.shape} | y_val: {y_val.shape} | y_test: {y_test.shape}")

# ── Normalize: StandardScaler per feature channel ─
# Flatten → scale → reshape back
N_train, C, T = X_train_raw.shape   # (N, 120, 128)
X_tr_flat = X_train_raw.reshape(N_train, -1)          # (N, 120*128)
X_va_flat = X_val_raw.reshape(X_val_raw.shape[0], -1)
X_te_flat = X_test_raw.reshape(X_test_raw.shape[0], -1)

scaler    = StandardScaler()
X_tr_flat = scaler.fit_transform(X_tr_flat)
X_va_flat = scaler.transform(X_va_flat)
X_te_flat = scaler.transform(X_te_flat)

x_train   = X_tr_flat.reshape(N_train, C, T)
x_val     = X_va_flat.reshape(X_val_raw.shape[0], C, T)
x_test    = X_te_flat.reshape(X_test_raw.shape[0], C, T)

# ── Reshape cho các model ─────────────────────────
# CNN / CLSTM: (N, 120, 128, 1)  → Conv2D input (channels_last)
X_train_cnn = x_train[..., np.newaxis]
X_val_cnn   = x_val[..., np.newaxis]
X_test_cnn  = x_test[..., np.newaxis]

# LSTM: (N, 128, 120) → 128 time-steps, 120 features per step
X_train_lstm = x_train.transpose(0, 2, 1)   # swap axes: (N, T, C)
X_val_lstm   = x_val.transpose(0, 2, 1)
X_test_lstm  = x_test.transpose(0, 2, 1)

print(f"\nCNN/CLSTM shape : {X_train_cnn.shape}")   # (N, 120, 128, 1)
print(f"LSTM shape      : {X_train_lstm.shape}")    # (N, 128, 120)

# ── Lưu files ─────────────────────────────────────
np.save(os.path.join(output_dir, 'X_train_cnn.npy'),  X_train_cnn)
np.save(os.path.join(output_dir, 'X_val_cnn.npy'),    X_val_cnn)
np.save(os.path.join(output_dir, 'X_test_cnn.npy'),   X_test_cnn)

np.save(os.path.join(output_dir, 'X_train_lstm.npy'), X_train_lstm)
np.save(os.path.join(output_dir, 'X_val_lstm.npy'),   X_val_lstm)
np.save(os.path.join(output_dir, 'X_test_lstm.npy'),  X_test_lstm)

np.save(os.path.join(output_dir, 'y_train.npy'), y_train)
np.save(os.path.join(output_dir, 'y_val.npy'),   y_val)
np.save(os.path.join(output_dir, 'y_test.npy'),  y_test)

with open(os.path.join(output_dir, 'encoder.pickle'), 'wb') as f:
    pickle.dump(encoder, f)
with open(os.path.join(output_dir, 'scaler.pickle'), 'wb') as f:
    pickle.dump(scaler, f)

# ── Kiểm tra phân phối nhãn sau augmentation ──────
unique, counts = np.unique(Y_train_raw, return_counts=True)
print("\nTrain label distribution (sau augmentation):")
for cls, cnt in zip(unique, counts):
    print(f"  {cls:10s}: {cnt}")

print("\n✅ All data saved to processed_data/ successfully!")
print(f"   CNN/CLSTM input shape: {X_train_cnn.shape}")
print(f"   LSTM input shape     : {X_train_lstm.shape}")
