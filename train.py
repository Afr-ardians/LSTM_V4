import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
import joblib
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
import re
import warnings
warnings.filterwarnings('ignore')

print("Starting model training pipeline...")

# 1. Load Data
df = pd.read_excel('Tabular Tabel.xlsx')
print(f"Loaded dataset with shape: {df.shape}")

# 2. Parse Frekuensi to numeric (MHz)
def parse_frekuensi(val):
    if not isinstance(val, str):
        return float(val)
    val_clean = val.strip().replace(' ', '').replace(',', '.')
    match = re.match(r"([0-9.]+)(k|M|G)?Hz", val_clean, re.IGNORECASE)
    if match:
        num = float(match.group(1))
        unit = match.group(2)
        if unit == 'G' or unit == 'g':
            return num * 1000.0
        elif unit == 'M' or unit == 'm':
            return num
        elif unit == 'k' or unit == 'K':
            return num / 1000.0
    try:
        return float(val_clean)
    except:
        return None

df['Frekuensi_Num'] = df['Frekuensi'].apply(parse_frekuensi)

# 3. Label encode Jenis Alat
le_jenis = LabelEncoder()
df['Jenis_Alat_Encoded'] = le_jenis.fit_transform(df['Jenis Alat'])

# 4. Fit and save MinMaxScaler
features = ['Jenis_Alat_Encoded', 'Level Input', 'Frekuensi_Num', 'Nilai Ukur']
target = ['Nilai Ukur']

scaler_X = MinMaxScaler()
scaler_y = MinMaxScaler()

scaler_X.fit(df[features].values)
scaler_y.fit(df[target].values)

joblib.dump(scaler_X, 'scaler_X.pkl')
joblib.dump(scaler_y, 'scaler_y.pkl')
joblib.dump(le_jenis, 'encoder_jenis.pkl')
print("Scalers and LabelEncoder saved successfully.")

# 5. Round Level Input for grouping
df['Level_Input_Rounded'] = (df['Level Input'] / 5.0).round() * 5.0

# 6. Scale df columns for sequence generation
df_scaled = df.copy()
df_scaled[features] = scaler_X.transform(df[features].values)
df_scaled['Nilai_Ukur_Target_Scaled'] = scaler_y.transform(df[target].values)

# 7. Generate Sequences
X_all, y_all = [], []
for name, group in df_scaled.groupby(['Jenis Alat', 'Frekuensi_Num', 'Level_Input_Rounded']):
    group_sorted = group.sort_values('Tahun')
    if len(group_sorted) >= 3:
        data_features = group_sorted[features].values
        data_target = group_sorted['Nilai_Ukur_Target_Scaled'].values
        
        for i in range(len(data_features) - 2):
            X_all.append(data_features[i:(i + 2)])
            y_all.append(data_target[i + 2])

X = np.array(X_all)
y = np.array(y_all)

print(f"Generated X shape: {X.shape} -> (samples, time_steps, features)")
print(f"Generated y shape: {y.shape}")

# 8. Define LSTM Model
model = Sequential()
model.add(LSTM(64, activation='relu', input_shape=(X.shape[1], X.shape[2])))
model.add(Dense(32, activation='relu'))
model.add(Dense(1))

model.compile(optimizer='adam', loss='mse')
print(model.summary())

# 9. Train Model
print("Training LSTM model...")
model.fit(X, y, epochs=150, batch_size=4, verbose=1)

# 10. Save Model
model.save('model_lstm.h5')
print("Model saved as model_lstm.h5 successfully.")
