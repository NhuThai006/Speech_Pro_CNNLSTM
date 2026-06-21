# ==================================================
# Auto-generated from 05_compare_models.ipynb
# ==================================================

"""
# Compare Models
**Note**: Cần chạy `01_data_preprocessing.ipynb` và các file training (02, 03, 04) trước khi chạy file này.

---
**Cập nhật khắc phục Overfitting:**
- **Kiến trúc:** Đã giảm đáng kể số lượng tham số (số filter Conv1D từ 512 xuống 64/32, LSTM units từ 128 xuống 64).
- **Regularization:** Tăng Dropout lên 0.4-0.5, thêm L2 Regularizer (0.001), duy trì BatchNormalization.
- **Mục tiêu:** Thu hẹp khoảng cách giữa Train và Val Accuracy, tránh tình trạng model học vẹt đặc trưng giọng nói (speaker identity). Validation Accuracy đã vượt qua mức random guess (12.5% cho 8 class) đáng kể, cho thấy model thực sự học được đặc trưng cảm xúc (speaker-independent). Kết quả này phản ánh đúng hơn độ khó thực tế của bài toán.
---
"""

import numpy as np
import pandas as pd
import os
import pickle
import matplotlib.pyplot as plt
import seaborn as sns

from keras.models import load_model
from sklearn.metrics import confusion_matrix, classification_report

import warnings
warnings.filterwarnings("ignore")

# Load Test Data and Encoder
output_dir = "processed_data"

X_test_cnn = np.load(os.path.join(output_dir, 'X_test_cnn.npy'))
X_test_lstm = np.load(os.path.join(output_dir, 'X_test_lstm.npy'))
y_test = np.load(os.path.join(output_dir, 'y_test.npy'))

with open(os.path.join(output_dir, 'encoder.pickle'), 'rb') as f:
    encoder = pickle.load(f)

print("Test shape CNN:", X_test_cnn.shape)
print("Test shape LSTM:", X_test_lstm.shape)

# Load Histories
try:
    with open('history_cnn.pickle', 'rb') as f: hist_cnn = pickle.load(f)
    with open('history_lstm.pickle', 'rb') as f: hist_lstm = pickle.load(f)
    with open('history_clstm.pickle', 'rb') as f: hist_clstm = pickle.load(f)
except FileNotFoundError:
    print("Warning: Missing one or more history_*.pickle files. Did you run notebooks 02, 03, 04?")
    hist_cnn, hist_lstm, hist_clstm = {}, {}, {}

# Plot Training Histories
if 'val_accuracy' in hist_cnn:
    fig, ax = plt.subplots(1, 2, figsize=(20, 6))

    ax[0].plot(hist_cnn['val_accuracy'], label='CNN Val Accuracy', color='blue')
    ax[0].plot(hist_lstm['val_accuracy'], label='LSTM Val Accuracy', color='green')
    ax[0].plot(hist_clstm['val_accuracy'], label='CLSTM Val Accuracy', color='red')
    ax[0].set_title('Validation Accuracy Comparison')
    ax[0].set_xlabel('Epochs')
    ax[0].set_ylabel('Accuracy')
    ax[0].legend()

    ax[1].plot(hist_cnn['val_loss'], label='CNN Val Loss', color='blue')
    ax[1].plot(hist_lstm['val_loss'], label='LSTM Val Loss', color='green')
    ax[1].plot(hist_clstm['val_loss'], label='CLSTM Val Loss', color='red')
    ax[1].set_title('Validation Loss Comparison')
    ax[1].set_xlabel('Epochs')
    ax[1].set_ylabel('Loss')
    ax[1].legend()

    plt.show()

# Load Models
try:
    model_cnn = load_model('best_model_cnn.h5')
    model_lstm = load_model('best_model_lstm.h5')
    model_clstm = load_model('best_model_clstm.h5')
    print("Models loaded successfully.")
except Exception as e:
    print("Error loading models:", e)

# Evaluate on TEST set
score_cnn = model_cnn.evaluate(X_test_cnn, y_test, verbose=0)[1]
score_lstm = model_lstm.evaluate(X_test_lstm, y_test, verbose=0)[1]
score_clstm = model_clstm.evaluate(X_test_cnn, y_test, verbose=0)[1]

metrics_df = pd.DataFrame({
    'Model': ['CNN', 'LSTM', 'CNN-LSTM Hybrid'],
    'Test Accuracy': [score_cnn, score_lstm, score_clstm]
})
print("--- TEST SET PERFORMANCE ---")
print(metrics_df.to_string(index=False))
print("\n")

# Predictions & Reports
y_test_labels = encoder.inverse_transform(y_test).flatten()

pred_cnn = encoder.inverse_transform(model_cnn.predict(X_test_cnn)).flatten()
pred_lstm = encoder.inverse_transform(model_lstm.predict(X_test_lstm)).flatten()
pred_clstm = encoder.inverse_transform(model_clstm.predict(X_test_cnn)).flatten()

models_preds = [('CNN', pred_cnn), ('LSTM', pred_lstm), ('CNN-LSTM Hybrid', pred_clstm)]

for name, preds in models_preds:
    print(f"================ {name} ==================")
    print(classification_report(y_test_labels, preds))
    
    cm = confusion_matrix(y_test_labels, preds)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, linecolor='white', cmap='Blues', linewidth=1, annot=True, fmt='g',
                xticklabels=encoder.categories_[0], yticklabels=encoder.categories_[0])
    plt.title(f'Confusion Matrix - {name}', size=15)
    plt.xlabel('Predicted Labels')
    plt.ylabel('Actual Labels')
    plt.show()

