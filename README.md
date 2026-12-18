---
title: LoanCheck
emoji: 💳
colorFrom: blue
colorTo: green
sdk: gradio
app_file: app.py
pinned: false
---

# LoanCheck — Dashboard Keuangan Persetujuan Pinjaman

Proyek UAS **Lab Teknologi Keuangan**, FEB Universitas Diponegoro, 2026/2027.

Dashboard Gradio untuk:
- **monitoring portofolio pengajuan pinjaman**: jumlah pengajuan, tingkat persetujuan, total dan rata-rata pinjaman, median pendapatan, rasio pinjaman/pendapatan, skor CIBIL, dengan filter segmen
- **penilaian pengajuan kredit**: Logistic Regression, KNN, dan Random Forest menilai pengajuan satu per satu atau sekaligus dari file, lengkap dengan dasar penilaian dan evaluasi model

## Data
*Loan-Approval-Prediction-Dataset* oleh Archit Sharma, Kaggle:
https://www.kaggle.com/datasets/architsharma01/loan-approval-prediction-dataset

4.269 pengajuan, 12 kolom + target `loan_status`. Satuan uang rupee India (INR). Data statis, tanpa kolom tanggal.

File `loan_approval_dataset.csv` harus diunduh dari Kaggle dan diletakkan di folder yang sama dengan `app.py`.

## Struktur folder
```
├── app.py                        # aplikasi Gradio (versi script)
├── loancheck_dashboard.ipynb     # notebook lengkap dengan penjelasan, untuk Google Colab
├── loan_approval_dataset.csv     # data dari Kaggle (unduh sendiri)
├── requirements.txt
├── validasi/
│   └── validasi_manual.xlsx      # KPI dan satu prediksi LR dihitung ulang dengan rumus Excel
└── screenshots/                  # tangkapan layar tiap tab dashboard
```

## Cara menjalankan
**Google Colab (paling mudah)**
1. Buka notebook di Colab: [https://colab.research.google.com/github/shaulaputri-tech/loancheck/blob/main/loancheck_dashboard.ipynb](https://colab.research.google.com/github/shaulaputri-tech/loancheck/blob/main/loancheck_dashboard.ipynb)
2. Runtime → Run all (data otomatis diunduh dari repo ini)
3. Tunggu 1–2 menit. Dashboard muncul di bawah sel terakhir, dan link publik `*.gradio.live` bisa dibuka di tab baru (berlaku sekitar 72 jam)

**Komputer sendiri**
```bash
pip install -r requirements.txt
python app.py
```
Buka http://127.0.0.1:7860

**Hugging Face Spaces (link permanen)**
1. Buat Space baru, pilih SDK **Gradio**
2. Upload `app.py`, `requirements.txt`, `README.md`, dan `loan_approval_dataset.csv`
3. Tunggu proses build selesai, Space langsung bisa dibuka

## Tab dashboard
| Tab | Isi |
|---|---|
| Portofolio | 8 KPI, persetujuan per rentang skor CIBIL, matriks skor × tenor, sebaran nilai pinjaman, tabel segmen; bisa difilter |
| Penilaian Pengajuan | penilaian satu pemohon oleh 3 model, dasar penilaian, kurva peluang jika skor atau tenor diubah |
| Antrian Pengajuan | upload CSV/Excel berformat sama dengan data Kaggle, hasil diurutkan dari peluang terendah dan bisa diunduh |
| Model | akurasi, presisi, recall, F1, AUC, 5-fold CV, kurva ROC, permutation importance, odds ratio, analisis threshold |
| Data & Metode | sumber data, langkah pengolahan, dan validasi perhitungan |
