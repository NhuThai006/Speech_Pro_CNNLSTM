import pandas as pd
import numpy as np
import os
import librosa
import tensorflow as tf
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from keras.models import Sequential
from keras.layers import Dense, BatchNormalization, Dropout, Flatten, Conv1D, MaxPooling1D
from keras.callbacks import EarlyStopping, ReduceLROnPlateau
from keras.regularizers import l2

import warnings
warnings.filterwarnings("ignore")

# Define data paths
data_dir = r"D:\university\HKII_25_26\02\SP\final_project\CNN_LSTM\Speech-Emotion-Recognition-with-CNN-LSTM-CLSTM\data"
sub_dir = os.path.join(data_dir, 'audio_speech_actors_01-24')
if os.path.exists(sub_dir) and len(os.listdir(sub_dir)) > 0:
    ravdess = sub_dir
else:
    ravdess = data_dir

file_emotion = []
file_path = []
file_actor = []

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
emotions_map = {1:'neutral', 2:'calm', 3:'happy', 4:'sad', 5:'angry', 6:'fear', 7:'disgust', 8:'surprise'}
df['Emotions'] = df['Emotions'].replace(emotions_map)

# Augmentation functions
def noise(data):
    noise_amp = 0.035*np.random.uniform()*np.amax(data)
    return data + noise_amp*np.random.normal(size=data.shape[0])

def pitch(data, sampling_rate, pitch_factor=0.7):
    return librosa.effects.pitch_shift(y=data, sr=sampling_rate, n_steps=pitch_factor)

def zcr(data, frame_length, hop_length):
    zcr_feat = librosa.feature.zero_crossing_rate(y=data, frame_length=frame_length, hop_length=hop_length)
    return np.squeeze(zcr_feat)

def rmse(data, frame_length=2048, hop_length=512):
    rms_feat = librosa.feature.rms(y=data, frame_length=frame_length, hop_length=hop_length)
    return np.squeeze(rms_feat)

def mfcc(data, sr, frame_length=2048, hop_length=512, flatten=True):
    mfcc_feat = librosa.feature.mfcc(y=data, sr=sr)
    return np.squeeze(mfcc_feat.T) if not flatten else np.ravel(mfcc_feat.T)

def extract_features(data, sr=22050, frame_length=2048, hop_length=512):
    result = np.array([])
    result = np.hstack((result,
                      zcr(data, frame_length, hop_length),
                      rmse(data, frame_length, hop_length),
                      mfcc(data, sr, frame_length, hop_length)
                     ))
    return result

def get_features(path, augment=False, duration=2.5, offset=0.6):
    data, sr = librosa.load(path, duration=duration, offset=offset)
    audio_features = [extract_features(data)]
    if augment:
        noised_audio = noise(data)
        audio_features.append(extract_features(noised_audio))
        pitched_audio = pitch(data, sr)
        audio_features.append(extract_features(pitched_audio))
        pitched_noised_audio = noise(pitch(data, sr))
        audio_features.append(extract_features(pitched_noised_audio))
    return audio_features

def process_dataset(df_data, augment=False):
    X, Y = [], []
    for path, emotion in zip(df_data.Path, df_data.Emotions):
        try:
            features = get_features(path, augment=augment)
            for feat in features:
                if len(feat) > 2376:
                    feat = feat[:2376]
                elif len(feat) < 2376:
                    feat = np.pad(feat, (0, 2376 - len(feat)), 'constant')
                X.append(feat)
                Y.append(emotion)
        except Exception:
            pass
    return np.array(X), np.array(Y)

def get_cnn_model(input_shape):
    model = Sequential([
        Conv1D(64, kernel_size=5, strides=1, padding='same', activation='relu', kernel_regularizer=l2(0.001), input_shape=input_shape),
        BatchNormalization(),
        MaxPooling1D(pool_size=5, strides=2, padding='same'),
        Dropout(0.4),
        
        Conv1D(64, kernel_size=5, strides=1, padding='same', activation='relu', kernel_regularizer=l2(0.001)),
        BatchNormalization(),
        MaxPooling1D(pool_size=5, strides=2, padding='same'),
        Dropout(0.4),
        
        Conv1D(32, kernel_size=5, strides=1, padding='same', activation='relu', kernel_regularizer=l2(0.001)),
        BatchNormalization(),
        MaxPooling1D(pool_size=5, strides=2, padding='same'),
        Dropout(0.4),
        
        Flatten(),
        Dense(64, activation='relu', kernel_regularizer=l2(0.001)),
        BatchNormalization(),
        Dropout(0.5),
        Dense(8, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

males = [i for i in range(1, 25) if i % 2 != 0]
females = [i for i in range(1, 25) if i % 2 == 0]

np.random.seed(42)
np.random.shuffle(males)
np.random.shuffle(females)

# 4 folds: 3 males + 3 females per fold
folds = []
for i in range(4):
    val_m = males[i*3 : (i+1)*3]
    val_f = females[i*3 : (i+1)*3]
    folds.append(val_m + val_f)

results = []

for fold_idx, val_actors in enumerate(folds):
    print(f"\n--- FOLD {fold_idx + 1} ---")
    print("Val actors:", val_actors)
    train_actors = [a for a in range(1, 25) if a not in val_actors]
    
    train_data = df[df['Actor'].isin(train_actors)].reset_index(drop=True)
    val_data = df[df['Actor'].isin(val_actors)].reset_index(drop=True)
    
    print("Extracting features...")
    X_train_raw, Y_train_raw = process_dataset(train_data, augment=True)
    X_val_raw, Y_val_raw = process_dataset(val_data, augment=False)
    
    X_train_raw = np.nan_to_num(X_train_raw)
    X_val_raw = np.nan_to_num(X_val_raw)
    
    encoder = OneHotEncoder()
    y_train = encoder.fit_transform(Y_train_raw.reshape(-1, 1)).toarray()
    y_val = encoder.transform(Y_val_raw.reshape(-1, 1)).toarray()
    
    scaler = StandardScaler()
    x_train = scaler.fit_transform(X_train_raw)
    x_val = scaler.transform(X_val_raw)
    
    X_train_cnn = np.expand_dims(x_train, axis=2)
    X_val_cnn = np.expand_dims(x_val, axis=2)
    
    model = get_cnn_model((X_train_cnn.shape[1], 1))
    
    early_stop = EarlyStopping(monitor='val_accuracy', patience=15, restore_best_weights=True)
    lr_reduction = ReduceLROnPlateau(monitor='val_accuracy', patience=5, factor=0.5, min_lr=0.00001)
    
    print("Training model...")
    hist = model.fit(X_train_cnn, y_train, epochs=80, validation_data=(X_val_cnn, y_val), batch_size=64, callbacks=[early_stop, lr_reduction], verbose=0)
    
    loss, acc = model.evaluate(X_val_cnn, y_val, verbose=0)
    print(f"Fold {fold_idx+1} Val Accuracy: {acc*100:.2f}%")
    results.append(acc)

print("\n=== K-FOLD RESULTS ===")
for i, acc in enumerate(results):
    print(f"Fold {i+1}: {acc*100:.2f}%")
print(f"Mean Val Accuracy: {np.mean(results)*100:.2f}% ± {np.std(results)*100:.2f}%")
