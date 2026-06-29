import json

with open('model_lstm.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

# 1. Patch preprocessing cell (cell index 6)
preprocessing_cell = nb['cells'][6]
preprocessing_cell['source'] = [
    "le_jenis = LabelEncoder()\n",
    "le_frek = LabelEncoder()\n",
    "\n",
    "df['Jenis_Alat_Encoded'] = le_jenis.fit_transform(df['Jenis Alat'])\n",
    "df['Frekuensi_Encoded'] = le_frek.fit_transform(df['Frekuensi'].astype(str))\n",
    "\n",
    "features = ['Jenis_Alat_Encoded', 'Frekuensi_Encoded', 'Level Input', 'Nilai Ukur']\n",
    "target = ['Nilai Ukur']\n",
    "\n",
    "scaler_X = MinMaxScaler()\n",
    "scaler_y = MinMaxScaler()\n",
    "\n",
    "# Fit scalers separately on original data to avoid double-scaling\n",
    "scaler_X.fit(df[features])\n",
    "scaler_y.fit(df[target])\n",
    "\n",
    "# Transform using a copy to avoid double-scaling of overlapping 'Nilai Ukur' column.\n",
    "# We do NOT assign df = df_scaled to prevent Jupyter state bug on multiple cell runs.\n",
    "df_scaled = df.copy()\n",
    "df_scaled[features] = scaler_X.transform(df[features])\n",
    "df_scaled[target] = scaler_y.transform(df[target])\n",
    "\n",
    "joblib.dump(scaler_X, 'scaler_X.pkl')\n",
    "joblib.dump(scaler_y, 'scaler_y.pkl')\n",
    "joblib.dump(le_jenis, 'encoder_jenis.pkl')\n",
    "joblib.dump(le_frek, 'encoder_frek.pkl')\n",
    "print(\"Scaler dan Encoder berhasil disimpan.\")"
]

# 2. Patch sequence creation cell (cell index 8)
sequence_cell = nb['cells'][8]
sequence_cell['source'] = [
    "def create_sequences(data, target_data, seq_length=2):\n",
    "    X, y = [], []\n",
    "    if len(data) <= seq_length:\n",
    "        return np.array(X), np.array(y)\n",
    "    for i in range(len(data) - seq_length):\n",
    "        X.append(data[i:(i + seq_length)])\n",
    "        y.append(target_data[i + seq_length])\n",
    "    return np.array(X), np.array(y)\n",
    "\n",
    "X_all, y_all = [], []\n",
    "\n",
    "# Grouping menggunakan df_scaled (yang sudah dinormalisasi)\n",
    "groups = df_scaled.groupby(['Jenis_Alat_Encoded', 'Frekuensi_Encoded', 'Level Input'])\n",
    "for name, group in groups:\n",
    "    group = group.sort_values(by='Tahun')\n",
    "    data_features = group[features].values\n",
    "    data_target = group[target].values\n",
    "    \n",
    "    X_seq, y_seq = create_sequences(data_features, data_target, seq_length=2)\n",
    "    if len(X_seq) > 0:\n",
    "        X_all.append(X_seq)\n",
    "        y_all.append(y_seq)\n",
    "\n",
    "X = np.vstack(X_all)\n",
    "y = np.vstack(y_all)\n",
    "\n",
    "print(\"Shape X:\", X.shape, \" -> (samples, time_steps, features)\")\n",
    "print(\"Shape y:\", y.shape)"
]

# 3. Patch example simulation cell (cell index 18 - "Contoh Simulasi Prediksi 5 Tahun Ke Depan")
# Let's search for this cell using query
sim_cell_idx = -1
for i, cell in enumerate(nb['cells']):
    if cell['cell_type'] == 'code' and 'contoh_alat =' in ''.join(cell['source']) and 'df_original =' in ''.join(cell['source']):
        sim_cell_idx = i
        break

if sim_cell_idx != -1:
    nb['cells'][sim_cell_idx]['source'] = [
        "# Contoh Simulasi Prediksi 5 Tahun ke Depan untuk Kombinasi Spesifik\n",
        "contoh_alat = 'SPA 1'\n",
        "contoh_frek = '500  MHz' # Pastikan spasi sesuai data\n",
        "contoh_level = -20.0\n",
        "\n",
        "print(f\"Menjalankan simulasi prediksi untuk {contoh_alat} - {contoh_frek} - Level {contoh_level}\")\n",
        "\n",
        "# 1. Filter data dari df original (tidak perlu inverse transform karena df tidak ditimpa oleh df_scaled)\n",
        "df_contoh_orig = df[(df['Jenis Alat'] == contoh_alat) &\n",
        "                    (df['Frekuensi'].astype(str) == contoh_frek) &\n",
        "                    (df['Level Input'] == contoh_level)].sort_values(by='Tahun')\n",
        "\n",
        "if len(df_contoh_orig) < 2:\n",
        "    print(\"Data tidak cukup untuk melakukan prediksi sequence length = 2.\")\n",
        "else:\n",
        "    last_2_years = df_contoh_orig.tail(2)\n",
        "    tahun_terakhir = int(last_2_years['Tahun'].values[-1])\n",
        "    \n",
        "    # Ambil data scaled dari df_scaled menggunakan index yang bersesuaian\n",
        "    df_contoh_scaled = df_scaled.loc[last_2_years.index].sort_values(by='Tahun')\n",
        "    \n",
        "    initial_seq = df_contoh_scaled[features].values\n",
        "    current_seq = initial_seq.copy()\n",
        "    \n",
        "    preds_scaled = []\n",
        "    future_years = list(range(tahun_terakhir + 1, tahun_terakhir + 6))\n",
        "    \n",
        "    jenis_enc = le_jenis.transform([contoh_alat])[0]\n",
        "    frek_enc = le_frek.transform([contoh_frek])[0]\n",
        "    \n",
        "    for i in range(5):\n",
        "        X_input = np.array([current_seq])\n",
        "        pred_val_scaled = model.predict(X_input, verbose=0)\n",
        "        preds_scaled.append(pred_val_scaled[0][0])\n",
        "        \n",
        "        pred_val_actual = scaler_y.inverse_transform(pred_val_scaled)[0][0]\n",
        "        \n",
        "        new_step_actual = [jenis_enc, frek_enc, contoh_level, pred_val_actual]\n",
        "        new_step_scaled = scaler_X.transform([new_step_actual])[0]\n",
        "        current_seq = np.vstack((current_seq[1:], new_step_scaled))\n",
        "        \n",
        "    preds_actual = scaler_y.inverse_transform(np.array(preds_scaled).reshape(-1, 1)).flatten()\n",
        "    hist_actuals = df_contoh_orig['Nilai Ukur'].values\n",
        "    hist_years = df_contoh_orig['Tahun'].values\n",
        "    \n",
        "    print(\"\\n--- Hasil Prediksi 5 Tahun Ke Depan ---\")\n",
        "    for yr, val in zip(future_years, preds_actual):\n",
        "        print(f\"Tahun {yr}: {val:.4f}\")\n",
        "        \n",
        "    # Visualisasi\n",
        "    plt.figure(figsize=(10, 5))\n",
        "    plt.plot(hist_years, hist_actuals, marker='o', label='Aktual (Historis)', color='#2196F3', linewidth=2)\n",
        "    \n",
        "    # Hubungkan titik akhir historis ke awal prediksi\n",
        "    plt.plot([hist_years[-1], future_years[0]], [hist_actuals[-1], preds_actual[0]], linestyle='--', color='#FF5722')\n",
        "    \n",
        "    plt.plot(future_years, preds_actual, marker='s', linestyle='--', label='Prediksi', color='#FF5722', linewidth=2)\n",
        "    plt.title(f'Simulasi Prediksi 5 Tahun ke Depan: {contoh_alat} ({contoh_frek}) Level {contoh_level}', fontsize=12, fontweight='bold')\n",
        "    plt.xlabel('Tahun')\n",
        "    plt.ylabel('Nilai Ukur')\n",
        "    plt.legend()\n",
        "    plt.grid(True, alpha=0.3)\n",
        "    plt.show()"
    ]

with open('model_lstm.ipynb', 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)

print("Notebook state bug patched successfully.")
