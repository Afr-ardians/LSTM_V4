import os
# Set environment variables to suppress TensorFlow log warnings and oneDNN messages
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import streamlit as st
import pandas as pd
import numpy as np
from tensorflow.keras.models import load_model
import joblib
import matplotlib.pyplot as plt
import warnings

# Mengabaikan warning tampilan dari scikit-learn
warnings.filterwarnings('ignore', category=UserWarning)

st.set_page_config(page_title="Prediksi Nilai Ukur LSTM", layout="wide")

st.title("📈 Dashboard Prediksi Nilai Ukur (LSTM)")
st.write("Dashboard analisis dan proyeksi nilai ukur alat menggunakan algoritma Deep Learning LSTM (Long Short-Term Memory).")

# Fungsi untuk memuat model dan scaler
@st.cache_resource
def load_assets():
    try:
        # Mencoba memuat format .keras terlebih dahulu (rekomendasi Keras baru)
        if os.path.exists('model_lstm.keras'):
            model = load_model('model_lstm.keras')
        else:
            model = load_model('model_lstm.h5')
        scaler_X = joblib.load('scaler_X.pkl')
        scaler_y = joblib.load('scaler_y.pkl')
        le_jenis = joblib.load('encoder_jenis.pkl')
        le_frek = joblib.load('encoder_frek.pkl')
        return model, scaler_X, scaler_y, le_jenis, le_frek
    except Exception as e:
        return None, None, None, None, None

model, scaler_X, scaler_y, le_jenis, le_frek = load_assets()

if model is None:
    st.error("⚠️ Model atau scaler belum ditemukan! Silakan jalankan `model_lstm.ipynb` terlebih dahulu untuk melatih dan menyimpan model.")
else:
    # --- SIDEBAR CONFIGURATION ---
    st.sidebar.header("Pengaturan File & Peringatan")
    uploaded_file = st.sidebar.file_uploader("Upload Data Excel (.xlsx) (Opsional)", type=["xlsx"])
    
    @st.cache_data
    def load_data(file):
        try:
            if file is not None:
                return pd.read_excel(file).dropna()
            else:
                return pd.read_excel('Tabular Tabel.xlsx').dropna()
        except:
            return pd.DataFrame()
            
    df = load_data(uploaded_file)
    
    # Deteksi perubahan file untuk mereset hasil pemindaian global
    if 'uploaded_file_name' not in st.session_state:
        st.session_state.uploaded_file_name = None
        
    current_file_id = uploaded_file.name if uploaded_file is not None else "default"
    if st.session_state.uploaded_file_name != current_file_id:
        st.session_state.uploaded_file_name = current_file_id
        st.session_state.scan_results = None  # Reset hasil scan
    
    st.sidebar.markdown("---")
    st.sidebar.subheader("Sistem Peringatan (Warning)")
    # Batas toleransi penyimpangan terhadap Level Input masing-masing
    ambang_toleransi = st.sidebar.number_input(
        "Ambang Batas Penyimpangan", 
        value=5.0, 
        help="Warning dipicu jika selisih prediksi dengan nilai Level Input >= ambang ini.",
        format="%.1f"
    )
    
    # --- TABS LAYOUT ---
    tab1, tab2 = st.tabs(["🔮 Proyeksi Alat Spesifik", "🚨 Laporan Penyimpangan Global"])
    
    # === TAB 1: SPESIFIK ALAT ===
    with tab1:
        st.subheader("Filter Alat & Frekuensi")
        
        if df.empty:
            st.error("⚠️ Data excel tidak ditemukan.")
            jenis_list = le_jenis.classes_
            frek_list = le_frek.classes_
        else:
            jenis_list = sorted(df['Jenis Alat'].unique())
            
        col1, col2 = st.columns(2)
        with col1:
            jenis_alat = st.selectbox("Pilih Jenis Alat", jenis_list)
        with col2:
            if not df.empty:
                df_filtered = df[df['Jenis Alat'] == jenis_alat]
                frek_list = sorted(df_filtered['Frekuensi'].astype(str).unique())
            else:
                frek_list = le_frek.classes_
            frekuensi = st.selectbox("Pilih Frekuensi", frek_list)
            
        start_prediction = st.button("🔮 Mulai Analisis & Prediksi", type="primary")
        
        if start_prediction:
            if df.empty:
                st.error("Data Historis Kosong! Harap pastikan file Excel telah termuat dengan benar.")
            else:
                # Filter data berdasarkan pilihan
                df_group = df[(df['Jenis Alat'] == jenis_alat) & (df['Frekuensi'].astype(str) == frekuensi)]
                
                if df_group.empty:
                    st.error("Tidak ada data historis yang cocok untuk kombinasi tersebut.")
                else:
                    # Temukan Level Input yang memiliki data lengkap (minimal 2 tahun untuk sequence input)
                    levels = sorted(df_group['Level Input'].unique())
                    valid_levels = []
                    for lvl in levels:
                        if len(df_group[df_group['Level Input'] == lvl]) >= 2:
                            valid_levels.append(lvl)
                    
                    # Batasi maksimal 4 level input sesuai spesifikasi
                    display_levels = valid_levels[:4]
                    
                    if not display_levels:
                        st.warning("Tidak ditemukan Level Input dengan data historis minimal 2 tahun.")
                    else:
                        jenis_encoded = le_jenis.transform([jenis_alat])[0]
                        frek_encoded = le_frek.transform([frekuensi])[0]
                        
                        st.markdown("---")
                        st.subheader(f"📊 Hasil Prediksi Multi-Level Input untuk {jenis_alat} ({frekuensi})")
                        
                        # Persiapan Visualisasi
                        fig, ax = plt.subplots(figsize=(12, 6))
                        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728'] # 4 warna primer representatif
                        
                        prediction_data = {}
                        warning_messages = []
                        features = ['Jenis_Alat_Encoded', 'Frekuensi_Encoded', 'Level Input', 'Nilai Ukur']
                        
                        for idx, lvl in enumerate(display_levels):
                            df_lvl = df_group[df_group['Level Input'] == lvl].sort_values(by='Tahun')
                            
                            hist_years = df_lvl['Tahun'].values
                            hist_values = df_lvl['Nilai Ukur'].values
                            
                            # A. Hitung Prediksi Historis (Backtest)
                            hist_preds_years = hist_years[2:]
                            hist_preds_values = []
                            
                            for i in range(2, len(df_lvl)):
                                f_data_hist = []
                                for j in [i-2, i-1]:
                                    row = df_lvl.iloc[j]
                                    f_data_hist.append([jenis_encoded, frek_encoded, lvl, row['Nilai Ukur']])
                                
                                # Mengubah list ke DataFrame berlabel agar tidak memicu UserWarning dari MinMaxScaler
                                f_data_hist_df = pd.DataFrame(f_data_hist, columns=features)
                                f_data_hist_scaled = scaler_X.transform(f_data_hist_df)
                                pred_scaled_hist = model.predict(np.array([f_data_hist_scaled]), verbose=0)
                                pred_actual_hist = scaler_y.inverse_transform(pred_scaled_hist)[0][0]
                                hist_preds_values.append(pred_actual_hist)
                                
                            # B. Hitung Prediksi Masa Depan (5 Tahun Ke Depan secara rekursif)
                            last_2 = df_lvl.tail(2)
                            f_data_future = []
                            for _, row in last_2.iterrows():
                                f_data_future.append([jenis_encoded, frek_encoded, lvl, row['Nilai Ukur']])
                            
                            f_data_future_df = pd.DataFrame(f_data_future, columns=features)
                            f_data_future_scaled = scaler_X.transform(f_data_future_df)
                            current_sequence = f_data_future_scaled.copy()
                            
                            future_preds_values = []
                            future_years = np.arange(hist_years[-1] + 1, hist_years[-1] + 6)
                            
                            for step in range(5):
                                X_input = np.array([current_sequence])
                                pred_scaled = model.predict(X_input, verbose=0)
                                pred_actual = scaler_y.inverse_transform(pred_scaled)[0][0]
                                future_preds_values.append(pred_actual)
                                
                                # Update sequence dengan sliding window
                                new_step = [jenis_encoded, frek_encoded, lvl, pred_actual]
                                new_step_df = pd.DataFrame([new_step], columns=features)
                                new_step_scaled = scaler_X.transform(new_step_df)[0]
                                current_sequence = np.vstack((current_sequence[1:], new_step_scaled))
                            
                            # Gabungkan Prediksi Historis & Masa Depan untuk digambar
                            all_pred_years = list(hist_preds_years) + list(future_years)
                            all_pred_values = list(hist_preds_values) + list(future_preds_values)
                            
                            prediction_data[f"Level Input: {lvl}"] = future_preds_values
                            color = colors[idx % len(colors)]
                            
                            # Plot 1: Garis Historis Aktual (Solid Line)
                            ax.plot(hist_years, hist_values, marker='o', label=f'Aktual (Level {lvl})', color=color, linewidth=2)
                            
                            # Plot 2: Garis Prediksi Keseluruhan (Dashed Line)
                            ax.plot(all_pred_years, all_pred_values, marker='s', linestyle='--', label=f'Prediksi (Level {lvl})', color=color, linewidth=1.5, alpha=0.85)
                            
                            # Pengecekan Peringatan Selisih terhadap Level Input Masing-Masing (Hanya untuk Proyeksi Masa Depan)
                            for yr_idx, val in enumerate(future_preds_values):
                                deviation = abs(val - lvl)
                                if deviation >= ambang_toleransi:
                                    warning_messages.append(
                                        f"⚠️ **Level Input {lvl}** pada **Tahun {future_years[yr_idx]}**: "
                                        f"Nilai Prediksi ({val:.3f}) menyimpang {deviation:.3f} dari nominal Level Input ({lvl})."
                                    )
                        
                        # Konfigurasi Tampilan Grafik
                        ax.set_title(f"Historis & Proyeksi 5 Tahun ke Depan - {jenis_alat} ({frekuensi})", fontsize=14, fontweight='bold')
                        ax.set_xlabel("Tahun", fontsize=12)
                        ax.set_ylabel("Nilai Ukur", fontsize=12)
                        ax.legend(bbox_to_anchor=(1.02, 1), loc='upper left')
                        ax.grid(True, alpha=0.3)
                        plt.tight_layout()
                        
                        # Render grafik ke Streamlit
                        st.pyplot(fig)
                        
                        # Menampilkan detail nilai tabel
                        st.subheader("📋 Tabel Hasil Proyeksi (5 Tahun Ke Depan)")
                        actual_last_year = int(hist_years[-1])
                        years_cols = [f"Tahun ke-{i} (T+{i} / {actual_last_year + i})" for i in range(1, 6)]
                        
                        df_table = pd.DataFrame(prediction_data).T
                        df_table.columns = years_cols
                        st.dataframe(df_table.style.format("{:.3f}"), use_container_width=True)
                        
                        # Menampilkan Notifikasi Warning
                        st.subheader("🚨 Hasil Pemantauan Peringatan (Warning System)")
                        if warning_messages:
                            for msg in warning_messages:
                                st.warning(msg)
                        else:
                            st.success(f"✅ Semua nilai proyeksi aman! Tidak ada penyimpangan >= {ambang_toleransi} terhadap nilai Level Input masing-masing.")
        else:
            st.info("💡 Silakan tentukan filter Alat & Frekuensi di atas dan tekan tombol **Mulai Analisis & Prediksi**.")

    # === TAB 2: LAPORAN PENYIMPANGAN GLOBAL ===
    with tab2:
        st.subheader("🔍 Pindai & Deteksi Penyimpangan Global")
        st.write(f"Menu ini akan memindai seluruh kombinasi Jenis Alat, Frekuensi, dan Level Input yang ada di database untuk mendeteksi penyimpangan $\\ge$ {ambang_toleransi} pada proyeksi 5 tahun ke depan.")
        
        # Inisialisasi session state untuk menyimpan hasil scan agar filter berjalan cepat tanpa scan ulang
        if 'scan_results' not in st.session_state:
            st.session_state.scan_results = None
            
        scan_global = st.button("🚀 Mulai Pemindaian Seluruh Alat", type="secondary")
        
        if scan_global:
            if df.empty:
                st.error("⚠️ Database kosong. Silakan muat file Excel terlebih dahulu.")
            else:
                with st.spinner("Sedang memindai seluruh data sensor... Mohon tunggu..."):
                    # Kelompokkan data asli berdasarkan kombinasi
                    groups = df.groupby(['Jenis Alat', 'Frekuensi', 'Level Input'])
                    deviations_list = []
                    features = ['Jenis_Alat_Encoded', 'Frekuensi_Encoded', 'Level Input', 'Nilai Ukur']
                    
                    for (jenis, frek, lvl), group in groups:
                        if len(group) >= 2:
                            df_lvl = group.sort_values(by='Tahun')
                            hist_years = df_lvl['Tahun'].values
                            
                            try:
                                jenis_encoded = le_jenis.transform([jenis])[0]
                                frek_encoded = le_frek.transform([str(frek)])[0]
                            except Exception:
                                continue
                                
                            last_2 = df_lvl.tail(2)
                            f_data = []
                            for _, row in last_2.iterrows():
                                f_data.append([jenis_encoded, frek_encoded, lvl, row['Nilai Ukur']])
                            
                            f_data_df = pd.DataFrame(f_data, columns=features)
                            f_data_scaled = scaler_X.transform(f_data_df)
                            current_sequence = f_data_scaled.copy()
                            
                            future_years = np.arange(hist_years[-1] + 1, hist_years[-1] + 6)
                            
                            for step in range(5):
                                X_input = np.array([current_sequence])
                                pred_scaled = model.predict(X_input, verbose=0)
                                pred_actual = scaler_y.inverse_transform(pred_scaled)[0][0]
                                
                                deviation = abs(pred_actual - lvl)
                                if deviation >= ambang_toleransi:
                                    deviations_list.append({
                                        "Jenis Alat": jenis,
                                        "Frekuensi": frek,
                                        "Level Input (Nominal)": lvl,
                                        "Tahun Proyeksi": future_years[step],
                                        "Nilai Prediksi": round(pred_actual, 3),
                                        "Penyimpangan": round(deviation, 3)
                                    })
                                
                                new_step = [jenis_encoded, frek_encoded, lvl, pred_actual]
                                new_step_df = pd.DataFrame([new_step], columns=features)
                                new_step_scaled = scaler_X.transform(new_step_df)[0]
                                current_sequence = np.vstack((current_sequence[1:], new_step_scaled))
                                
                    if deviations_list:
                        df_devs = pd.DataFrame(deviations_list)
                        df_devs = df_devs.sort_values(by="Penyimpangan", ascending=False).reset_index(drop=True)
                        st.session_state.scan_results = df_devs
                    else:
                        st.session_state.scan_results = pd.DataFrame() # Simpan DF kosong untuk menandakan scan selesai tanpa temuan
                        
        # Render hasil scan dari session state jika ada
        if st.session_state.scan_results is not None:
            if st.session_state.scan_results.empty:
                st.success(f"✅ **Deteksi Selesai!** Seluruh sensor/alat aman. Tidak ditemukan satupun titik proyeksi yang menyimpang >= {ambang_toleransi} di masa depan.")
            else:
                st.markdown("---")
                st.subheader("🎯 Hasil Pemindaian Global")
                
                # Filter dropdown dinamis berdasarkan Jenis Alat yang menyimpang
                alat_options = ["Semua"] + sorted(list(st.session_state.scan_results["Jenis Alat"].unique()))
                filter_alat = st.selectbox("🔍 Filter Hasil Berdasarkan Jenis Alat:", alat_options)
                
                # Proses filter tabel
                if filter_alat == "Semua":
                    df_to_show = st.session_state.scan_results
                else:
                    df_to_show = st.session_state.scan_results[st.session_state.scan_results["Jenis Alat"] == filter_alat]
                    
                st.warning(f"⚠️ Menampilkan **{len(df_to_show)}** dari total **{len(st.session_state.scan_results)}** titik penyimpangan yang terdeteksi.")
                st.dataframe(df_to_show.reset_index(drop=True), use_container_width=True)
