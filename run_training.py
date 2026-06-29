import os
# Set environment variables to suppress TensorFlow log warnings and oneDNN messages
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
import warnings
warnings.filterwarnings('ignore')

# ===== 1. Memuat Data =====
tf.random.set_seed(42)
np.random.seed(42)

df = pd.read_excel('Tabular Tabel.xlsx')
df = df.dropna()
print("Data berhasil dimuat.")
print(df.head())
print("Total data:", len(df))

# ===== 2. Preprocessing =====
le_jenis = LabelEncoder()
le_frek = LabelEncoder()

df['Jenis_Alat_Encoded'] = le_jenis.fit_transform(df['Jenis Alat'])
df['Frekuensi_Encoded'] = le_frek.fit_transform(df['Frekuensi'].astype(str))

features = ['Jenis_Alat_Encoded', 'Frekuensi_Encoded', 'Level Input', 'Nilai Ukur']
target = ['Nilai Ukur']

scaler_X = MinMaxScaler()
scaler_y = MinMaxScaler()

# Fit scalers separately on original data
scaler_X.fit(df[features])
scaler_y.fit(df[target])

# Transform using a copy to avoid double-scaling of overlapping 'Nilai Ukur' column
df_scaled = df.copy()
df_scaled[features] = scaler_X.transform(df[features])
df_scaled[target] = scaler_y.transform(df[target])
df = df_scaled

joblib.dump(scaler_X, 'scaler_X.pkl')
joblib.dump(scaler_y, 'scaler_y.pkl')
joblib.dump(le_jenis, 'encoder_jenis.pkl')
joblib.dump(le_frek, 'encoder_frek.pkl')
print("Scaler dan Encoder berhasil disimpan.")

# ===== 3. Pembuatan Sequence =====
def create_sequences(data, target_data, seq_length=2):
    X, y = [], []
    if len(data) <= seq_length:
        return np.array(X), np.array(y)
    for i in range(len(data) - seq_length):
        X.append(data[i:(i + seq_length)])
        y.append(target_data[i + seq_length])
    return np.array(X), np.array(y)

X_all, y_all = [], []
groups = df.groupby(['Jenis_Alat_Encoded', 'Frekuensi_Encoded', 'Level Input'])
for name, group in groups:
    group = group.sort_values(by='Tahun')
    data_features = group[features].values
    data_target = group[target].values
    X_seq, y_seq = create_sequences(data_features, data_target, seq_length=2)
    if len(X_seq) > 0:
        X_all.append(X_seq)
        y_all.append(y_seq)

X = np.vstack(X_all)
y = np.vstack(y_all)
print("Shape X:", X.shape, " -> (samples, time_steps, features)")
print("Shape y:", y.shape)

# ===== 4. Melatih Model LSTM =====
model = Sequential()
model.add(LSTM(64, activation='relu', input_shape=(X.shape[1], X.shape[2])))
model.add(Dense(32, activation='relu'))
model.add(Dense(1))
model.compile(optimizer='adam', loss='mse')
model.summary()
history = model.fit(X, y, epochs=100, batch_size=8, verbose=1)

# ===== 5. Evaluasi Model =====
y_pred_scaled = model.predict(X)
y_actual = scaler_y.inverse_transform(y)
y_pred = scaler_y.inverse_transform(y_pred_scaled)

mae = mean_absolute_error(y_actual, y_pred)
mse = mean_squared_error(y_actual, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_actual, y_pred)

mask = y_actual.flatten() != 0
if mask.sum() > 0:
    mape = np.mean(np.abs((y_actual.flatten()[mask] - y_pred.flatten()[mask]) / y_actual.flatten()[mask])) * 100
else:
    mape = float('nan')

print('=' * 45)
print('         METRIK EVALUASI MODEL LSTM')
print('=' * 45)
print(f'  MAE  (Mean Absolute Error)  : {mae:.4f}')
print(f'  MSE  (Mean Squared Error)   : {mse:.4f}')
print(f'  RMSE (Root Mean Sq. Error)  : {rmse:.4f}')
print(f'  MAPE (Mean Abs. % Error)    : {mape:.2f}%')
print(f'  R\u00b2   (R-Squared Score)       : {r2:.4f}')
print('=' * 45)

# ===== 6. Visualisasi 4 Panel =====
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle('Evaluasi Model LSTM - Visualisasi Prediksi', fontsize=16, fontweight='bold')

ax1 = axes[0, 0]
ax1.plot(y_actual, label='Aktual', color='#2196F3', linewidth=1.5, alpha=0.8)
ax1.plot(y_pred, label='Prediksi', color='#FF5722', linewidth=1.5, alpha=0.8, linestyle='--')
ax1.set_title('Perbandingan Nilai Aktual vs Prediksi', fontsize=12)
ax1.set_xlabel('Sample')
ax1.set_ylabel('Nilai Ukur')
ax1.legend()
ax1.grid(True, alpha=0.3)

ax2 = axes[0, 1]
ax2.scatter(y_actual, y_pred, alpha=0.6, color='#4CAF50', edgecolors='k', linewidth=0.5, s=40)
min_val = min(y_actual.min(), y_pred.min())
max_val = max(y_actual.max(), y_pred.max())
ax2.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Garis Ideal')
ax2.set_title(f'Scatter Plot Aktual vs Prediksi (R\u00b2 = {r2:.4f})', fontsize=12)
ax2.set_xlabel('Nilai Aktual')
ax2.set_ylabel('Nilai Prediksi')
ax2.legend()
ax2.grid(True, alpha=0.3)

ax3 = axes[1, 0]
residuals = y_actual.flatten() - y_pred.flatten()
ax3.hist(residuals, bins=30, color='#9C27B0', alpha=0.7, edgecolor='black')
ax3.axvline(x=0, color='red', linestyle='--', linewidth=2, label='Nol')
ax3.set_title(f'Distribusi Residual (MAE = {mae:.4f})', fontsize=12)
ax3.set_xlabel('Residual (Aktual - Prediksi)')
ax3.set_ylabel('Frekuensi')
ax3.legend()
ax3.grid(True, alpha=0.3)

ax4 = axes[1, 1]
ax4.plot(history.history['loss'], color='#FF9800', linewidth=2)
ax4.set_title('Training Loss (MSE) per Epoch', fontsize=12)
ax4.set_xlabel('Epoch')
ax4.set_ylabel('Loss (MSE)')
ax4.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('evaluasi_lstm.png', dpi=150, bbox_inches='tight')
print('Grafik evaluasi disimpan sebagai evaluasi_lstm.png')

# ===== 6.1 Tabel Perbandingan Nilai Ukur =====
df_perbandingan = pd.DataFrame({
    'No': range(1, len(y_actual) + 1),
    'Nilai Ukur (Aktual)': y_actual.flatten().round(4),
    'Nilai Ukur (Prediksi)': y_pred.flatten().round(4),
    'Selisih (Error)': (y_actual.flatten() - y_pred.flatten()).round(4),
    'Abs Error': np.abs(y_actual.flatten() - y_pred.flatten()).round(4)
})
df_perbandingan = df_perbandingan.set_index('No')

print('\nTabel Perbandingan Nilai Ukur: Aktual vs Prediksi')
print('=' * 70)
print(df_perbandingan.head(20).to_string())
print('=' * 70)
print(f'\nRata-rata Absolute Error: {df_perbandingan["Abs Error"].mean():.4f}')
print(f'Max Absolute Error     : {df_perbandingan["Abs Error"].max():.4f}')
print(f'Min Absolute Error     : {df_perbandingan["Abs Error"].min():.4f}')

# ===== 6.2 Grafik Bar Prediksi vs Aktual =====
x_range = np.arange(len(y_actual))

fig2, ax = plt.subplots(figsize=(16, 6))
ax.bar(x_range - 0.2, y_actual.flatten(), width=0.4, label='Aktual', color='#2196F3', alpha=0.8)
ax.bar(x_range + 0.2, y_pred.flatten(), width=0.4, label='Prediksi', color='#FF5722', alpha=0.8)
ax.set_title('Perbandingan Nilai Ukur: Aktual vs Prediksi (Per Sample)', fontsize=14, fontweight='bold')
ax.set_xlabel('Sample ke-', fontsize=12)
ax.set_ylabel('Nilai Ukur', fontsize=12)
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig('prediksi_vs_aktual.png', dpi=150, bbox_inches='tight')
print('Grafik prediksi_vs_aktual.png berhasil disimpan.')

# ===== 6.3 Grafik Error Per Sample =====
fig3, ax3 = plt.subplots(figsize=(16, 4))
errors = y_actual.flatten() - y_pred.flatten()
colors = ['#4CAF50' if abs(e) < 5 else '#F44336' for e in errors]
ax3.bar(x_range, errors, color=colors, alpha=0.8)
ax3.axhline(y=5, color='red', linestyle='--', linewidth=1, alpha=0.7, label='Batas +5')
ax3.axhline(y=-5, color='red', linestyle='--', linewidth=1, alpha=0.7, label='Batas -5')
ax3.axhline(y=0, color='black', linewidth=0.8)
ax3.set_title('Error (Selisih Aktual - Prediksi) Per Sample', fontsize=14, fontweight='bold')
ax3.set_xlabel('Sample ke-', fontsize=12)
ax3.set_ylabel('Error', fontsize=12)
ax3.legend(fontsize=10)
ax3.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig('error_per_sample.png', dpi=150, bbox_inches='tight')
print('Grafik error_per_sample.png berhasil disimpan.')

# ===== 7. Menyimpan Model =====
model.save('model_lstm.keras')
model.save('model_lstm.h5')
print("\nModel berhasil disimpan sebagai model_lstm.keras and model_lstm.h5")
