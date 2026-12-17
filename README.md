# Klasifikasi Kemiskinan 34 Provinsi (Streamlit)

Aplikasi ini mengulang alur notebook UAS: EDA, preprocessing (winsorizing, VIF, PCA), uji asumsi (Shapiro-Wilk, Q-Q plot, Box's M, Mardia), dan evaluasi 5 model dengan Leave-One-Out CV.

## Menjalankan

```bash
pip install -r requirements.txt
streamlit run app.py
```

File `master_data_34provinsi_2024.csv` sudah disertakan. Bisa juga mengunggah CSV lain dari sidebar.

## Struktur tab
- **EDA**: info data, statistik deskriptif, outlier IQR, boxplot, histogram, korelasi.
- **Preprocessing**: label kelas (ambang 9,03%), winsorizing, outlier Mahalanobis, VIF, PCA, Shapiro-Wilk, Q-Q plot.
- **Uji Asumsi**: Box's M dengan grafik chi-square dan sebaran PC1-PC2, serta Mardia dan Box's M versi regularisasi.
- **Model & Evaluasi**: LOOCV, tabel metrik, confusion matrix, laporan klasifikasi, kurva ROC.
