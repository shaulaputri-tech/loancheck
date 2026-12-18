"""LoanCheck: dashboard keuangan persetujuan pinjaman (Gradio).
Versi script dari loancheck_dashboard.ipynb. Jalankan: python app.py"""


import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import gradio as gr

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, roc_curve, confusion_matrix)

SEED = 42
FILE_DATA = "loan_approval_dataset.csv"
URL_SUMBER = "https://www.kaggle.com/datasets/architsharma01/loan-approval-prediction-dataset"

NAVY, TEAL, KUNING, MERAH, ABU = "#0F2A44", "#0D9488", "#F59E0B", "#E11D48", "#94A3B8"
WARNA_MODEL = {"Logistic Regression": "#0D9488", "KNN": "#F59E0B", "Random Forest": "#1E40AF"}

plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "bold", "axes.titlesize": 11, "font.size": 9.5,
    "axes.edgecolor": "#CBD5E1", "axes.labelcolor": "#334155",
    "xtick.color": "#475569", "ytick.color": "#475569",
})


URL_SALINAN = "https://raw.githubusercontent.com/shaulaputri-tech/loancheck/main/loan_approval_dataset.csv"
if not os.path.exists(FILE_DATA):
    # File belum ada di folder ini: ambil salinan file Kaggle yang disimpan di repo GitHub proyek
    try:
        import urllib.request
        urllib.request.urlretrieve(URL_SALINAN, FILE_DATA)
        print("Data diunduh dari repo GitHub proyek (salinan file Kaggle).")
    except Exception as e:
        raise FileNotFoundError(
            f"File {FILE_DATA} belum ada dan gagal diunduh ({e}). Unduh dari {URL_SUMBER} lalu upload ke folder yang sama.")

mentah = pd.read_csv(FILE_DATA)
print(f"Ukuran data mentah : {mentah.shape[0]:,} baris x {mentah.shape[1]} kolom")
print(f"Missing value      : {int(mentah.isna().sum().sum())}")
print(f"Baris duplikat     : {int(mentah.duplicated().sum())}")
print("Contoh nama kolom  :", [repr(c) for c in mentah.columns[:3]])
# mentah.head()


KOLOM_UANG = ["income_annum", "loan_amount", "residential_assets_value",
              "commercial_assets_value", "luxury_assets_value", "bank_asset_value"]
KOLOM_ASET = ["residential_assets_value", "commercial_assets_value", "luxury_assets_value", "bank_asset_value"]

def siapkan_data(df_mentah, catat=False):
    df = df_mentah.copy()
    df.columns = df.columns.str.strip()
    for c in df.select_dtypes(include=["object", "string"]).columns:
        df[c] = df[c].astype(str).str.strip()

    log = {}
    if "loan_id" in df.columns:
        df = df.drop(columns="loan_id")

    df["education"] = (df["education"] == "Graduate").astype(int)
    df["self_employed"] = (df["self_employed"] == "Yes").astype(int)
    if "loan_status" in df.columns:
        df["loan_status"] = (df["loan_status"] == "Approved").astype(int)

    for c in KOLOM_ASET:
        negatif = df[c] < 0
        log[c] = int(negatif.sum())
        df.loc[negatif, c] = 0

    df[KOLOM_UANG] = df[KOLOM_UANG] / 1_000_000

    df["rasio_pinjaman_pendapatan"] = df["loan_amount"] / df["income_annum"]
    df["total_aset"] = df[KOLOM_ASET].sum(axis=1)
    df["rasio_aset_pinjaman"] = df["total_aset"] / df["loan_amount"]

    if catat:
        return df, log
    return df

df, LOG_NEGATIF = siapkan_data(mentah, catat=True)
print("Nilai aset negatif yang diubah jadi 0:", {k: v for k, v in LOG_NEGATIF.items() if v})
print(f"Ukuran setelah diproses: {df.shape[0]:,} baris x {df.shape[1]} kolom")
# df.head()


# nama_kolom: (label, min, max, step, nilai_awal)  -> dipakai untuk label grafik dan slider dashboard
FITUR_INPUT = {
    "no_of_dependents":         ("Jumlah tanggungan",                 0,   5,    1,    2),
    "education":                ("Pendidikan",                        0,   1,    1,    1),
    "self_employed":            ("Wiraswasta",                        0,   1,    1,    0),
    "income_annum":             ("Pendapatan tahunan (juta INR)",     0.2, 9.9,  0.1,  5.0),
    "loan_amount":              ("Jumlah pinjaman (juta INR)",        0.3, 39.5, 0.1, 15.0),
    "loan_term":                ("Tenor (tahun)",                     2,   20,   2,   10),
    "cibil_score":              ("Skor CIBIL",                      300,  900,   1,  600),
    "residential_assets_value": ("Aset rumah (juta INR)",             0,  29.1,  0.1,  7.0),
    "commercial_assets_value":  ("Aset komersial (juta INR)",         0,  19.4,  0.1,  4.5),
    "luxury_assets_value":      ("Aset mewah (juta INR)",           0.3,  39.2,  0.1, 14.5),
    "bank_asset_value":         ("Simpanan bank (juta INR)",          0,  14.7,  0.1,  4.6),
}
FITUR_TURUNAN = {
    "rasio_pinjaman_pendapatan": "Rasio pinjaman/pendapatan",
    "total_aset":                "Total aset (juta INR)",
    "rasio_aset_pinjaman":       "Rasio aset/pinjaman",
}
LABEL = {**{k: v[0] for k, v in FITUR_INPUT.items()}, **FITUR_TURUNAN}
TARGET = "loan_status"
FITUR = list(FITUR_INPUT) + list(FITUR_TURUNAN)

PENDIDIKAN = [("Sarjana (Graduate)", "1"), ("Bukan sarjana", "0")]
WIRASWASTA = [("Tidak", "0"), ("Ya", "1")]

# df[FITUR + [TARGET]].describe().T.round(2)


def filter_data(pendidikan="Semua", wiraswasta="Semua", skor_min=300, skor_max=900):
    d = df[(df["cibil_score"] >= skor_min) & (df["cibil_score"] <= skor_max)]
    if pendidikan != "Semua":
        d = d[d["education"] == (1 if pendidikan == "Sarjana" else 0)]
    if wiraswasta != "Semua":
        d = d[d["self_employed"] == (1 if wiraswasta == "Ya" else 0)]
    return d

def hitung_kpi(d):
    if len(d) == 0:
        return None
    setuju = d[d[TARGET] == 1]
    tolak = d[d[TARGET] == 0]
    return {
        "jumlah_pengajuan":         len(d),
        "tingkat_persetujuan":      d[TARGET].mean(),
        "total_diajukan":           d["loan_amount"].sum(),
        "total_disetujui":          setuju["loan_amount"].sum(),
        "rata_pinjaman":            d["loan_amount"].mean(),
        "median_pendapatan":        d["income_annum"].median(),
        "rata_rasio_pinj_pend":     d["rasio_pinjaman_pendapatan"].mean(),
        "rata_cibil_disetujui":     setuju["cibil_score"].mean() if len(setuju) else np.nan,
        "rata_cibil_ditolak":       tolak["cibil_score"].mean() if len(tolak) else np.nan,
    }

KPI_SEMUA = hitung_kpi(df)
# pd.Series(KPI_SEMUA).round(3).to_frame("nilai")


BAND = pd.cut(df["cibil_score"], bins=range(300, 951, 50), right=False)
PER_BAND = df.groupby(BAND, observed=True)[TARGET].agg(jumlah="count", tingkat_setuju="mean")
print(PER_BAND.round(3))

# Batas skor dicari dari data: band 50 poin pertama yang tingkat persetujuannya >= 90%
BATAS_CIBIL = int(PER_BAND[PER_BAND["tingkat_setuju"] >= 0.9].index[0].left)
SETUJU_BAWAH = df.loc[df["cibil_score"] < BATAS_CIBIL, TARGET].mean()
SETUJU_ATAS = df.loc[df["cibil_score"] >= BATAS_CIBIL, TARGET].mean()
print(f"Skor < {BATAS_CIBIL}: {SETUJU_BAWAH:.1%} disetujui | skor >= {BATAS_CIBIL}: {SETUJU_ATAS:.1%} disetujui")

# Di antara skor rendah, apakah tenor berpengaruh?
skor_rendah = df[df["cibil_score"] < BATAS_CIBIL]
print(skor_rendah.groupby("loan_term")[TARGET].agg(jumlah="count", tingkat_setuju="mean").round(3))
SETUJU_RENDAH_PENDEK = skor_rendah.loc[skor_rendah["loan_term"] <= 4, TARGET].mean()
SETUJU_RENDAH_PANJANG = skor_rendah.loc[skor_rendah["loan_term"] > 4, TARGET].mean()
print(f"Skor < {BATAS_CIBIL} dan tenor <= 4 th: {SETUJU_RENDAH_PENDEK:.1%} disetujui | tenor > 4 th: {SETUJU_RENDAH_PANJANG:.1%}")


X, y = df[FITUR], df[TARGET]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)

MODEL = {
    "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "KNN":                 make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=11)),
    "Random Forest":       RandomForestClassifier(n_estimators=200, max_depth=8, random_state=SEED),
}

def hitung_metrik(y_asli, prob, threshold=0.5):
    pred = (prob >= threshold).astype(int)
    return {
        "Akurasi":  accuracy_score(y_asli, pred),
        "Presisi":  precision_score(y_asli, pred, zero_division=0),
        "Recall":   recall_score(y_asli, pred, zero_division=0),
        "F1-Score": f1_score(y_asli, pred, zero_division=0),
        "AUC":      roc_auc_score(y_asli, prob),
    }

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
PROB, baris = {}, []
for nama, model in MODEL.items():
    skor_cv = cross_validate(model, X_tr, y_tr, cv=cv, scoring=["accuracy", "roc_auc"])
    model.fit(X_tr, y_tr)
    PROB[nama] = model.predict_proba(X_te)[:, 1]
    baris.append({"Model": nama, **hitung_metrik(y_te, PROB[nama]),
                  "CV Akurasi": skor_cv["test_accuracy"].mean(),
                  "CV Akurasi (sd)": skor_cv["test_accuracy"].std(),
                  "CV AUC": skor_cv["test_roc_auc"].mean()})

TABEL = pd.DataFrame(baris).set_index("Model")
TERBAIK = TABEL["AUC"].idxmax()
print("Model dengan AUC tertinggi di data uji:", TERBAIK)
# TABEL.round(4)


lr = MODEL["Logistic Regression"].named_steps["logisticregression"]
ODDS = (pd.DataFrame({"fitur": [LABEL[f] for f in FITUR],
                      "koefisien": lr.coef_[0],
                      "odds_ratio": np.exp(lr.coef_[0])})
          .sort_values("odds_ratio", ascending=False).reset_index(drop=True))
print(ODDS.round(3))

IMPORTANCE = {}
for nama, model in MODEL.items():
    hasil = permutation_importance(model, X_te, y_te, scoring="roc_auc", n_repeats=10, random_state=SEED, n_jobs=-1)
    IMPORTANCE[nama] = pd.Series(hasil.importances_mean, index=FITUR)
# pd.DataFrame(IMPORTANCE).rename(index=LABEL).round(4).sort_values(TERBAIK, ascending=False)


# 1) KPI manual
n = len(df)
n_setuju = sum(1 for v in df[TARGET] if v == 1)
manual = {
    "jumlah_pengajuan": n,
    "tingkat_persetujuan": n_setuju / n,
    "total_diajukan": sum(df["loan_amount"]),
    "rata_pinjaman": sum(df["loan_amount"]) / n,
}
cek_kpi = pd.DataFrame({"dashboard": [KPI_SEMUA[k] for k in manual], "manual": list(manual.values())}, index=list(manual))
cek_kpi["selisih"] = (cek_kpi["dashboard"] - cek_kpi["manual"]).abs()
print(cek_kpi)

# 2) Satu prediksi LR manual (pemohon pertama di data uji)
scaler = MODEL["Logistic Regression"].named_steps["standardscaler"]
contoh_uji = X_te.iloc[[0]]
z_manual = lr.intercept_[0] + np.sum(lr.coef_[0] * (contoh_uji.values[0] - scaler.mean_) / scaler.scale_)
p_manual = 1 / (1 + np.exp(-z_manual))
p_model = MODEL["Logistic Regression"].predict_proba(contoh_uji)[0, 1]
print(f"z manual = {z_manual:.6f} | p manual = {p_manual:.6f} | p dari model = {p_model:.6f} | selisih = {abs(p_manual - p_model):.2e}")


BIRU, ABU_TUA, ABU_MUDA, HIJAU, MERAH, KUNING = "#1F4E79", "#6B7280", "#D1D5DB", "#1A7F37", "#C62828", "#B26A00"
WARNA_MODEL = {"Logistic Regression": "#1F4E79", "KNN": "#9CA3AF", "Random Forest": "#B26A00"}
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#9CA3AF",
    "axes.labelcolor": "#374151", "xtick.color": "#4B5563", "ytick.color": "#4B5563",
    "axes.grid": True, "grid.color": "#EEF0F2", "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "legend.fontsize": 8,
})

def _fig(w=5.2, h=2.6):
    return plt.subplots(figsize=(w, h), dpi=110)

def _rapikan(fig):
    fig.tight_layout(pad=0.6)
    plt.close(fig)
    return fig

def _kosong():
    fig, ax = _fig()
    ax.text(0.5, 0.5, "Tidak ada data untuk filter ini", ha="center", va="center", color=ABU_TUA)
    ax.axis("off")
    return _rapikan(fig)

# ---------- portofolio ----------
def plot_band_cibil(d):
    if len(d) == 0:
        return _kosong()
    band = pd.cut(d["cibil_score"], bins=range(300, 951, 50), right=False)
    g = d.groupby(band, observed=True)[TARGET].agg(["mean", "count"])
    fig, ax = _fig()
    x = [str(b.left) for b in g.index]
    ax.bar(x, g["mean"] * 100, color=[BIRU if b.left >= BATAS_CIBIL else ABU_MUDA for b in g.index], width=0.75)
    ax.axhline(d[TARGET].mean() * 100, color=ABU_TUA, lw=0.8, ls="--")
    ax.text(-0.4, d[TARGET].mean() * 100 + 2, f"rata-rata {d[TARGET].mean():.0%}", ha="left", fontsize=7.5, color=ABU_TUA)
    ax.set_ylim(0, 105)
    ax.set_ylabel("% disetujui")
    ax.set_xlabel("Skor CIBIL (awal rentang 50 poin)")
    ax.tick_params(axis="x", labelsize=7.5)
    ax.grid(axis="x", visible=False)
    return _rapikan(fig)

def plot_nilai_pinjaman(d):
    if len(d) == 0:
        return _kosong()
    fig, ax = _fig()
    bins = np.linspace(0, 40, 21)
    ax.hist(d.loc[d[TARGET] == 0, "loan_amount"], bins=bins, color=ABU_MUDA, label="Ditolak")
    ax.hist(d.loc[d[TARGET] == 1, "loan_amount"], bins=bins, histtype="step", lw=1.6, color=BIRU, label="Disetujui")
    ax.set_xlabel("Jumlah pinjaman (juta INR)")
    ax.set_ylabel("Pengajuan")
    ax.legend(loc="upper right")
    return _rapikan(fig)

BAND_MATRIKS = [(300, 400), (400, 500), (500, BATAS_CIBIL), (BATAS_CIBIL, 650), (650, 750), (750, 901)]

def html_matriks(d):
    if len(d) == 0:
        return '<div class="lc-muted">Tidak ada data.</div>'
    tenor = sorted(df["loan_term"].unique())
    kepala = "".join(f"<th>{t}</th>" for t in tenor)
    baris = []
    for lo, hi in BAND_MATRIKS:
        sel = []
        for t in tenor:
            s = d[(d["cibil_score"] >= lo) & (d["cibil_score"] < hi) & (d["loan_term"] == t)]
            if len(s) == 0:
                sel.append('<td class="kosong">–</td>')
                continue
            r = s[TARGET].mean()
            alpha = 0.08 + 0.72 * r
            warna = "#fff" if r > 0.6 else "#111827"
            sel.append(f'<td style="background:rgba(31,78,121,{alpha:.2f});color:{warna}" title="{len(s)} pengajuan">{r*100:.0f}</td>')
        label = f"{lo}–{min(hi, 900) - (0 if hi > 900 else 1)}"
        baris.append(f"<tr><th class='rh'>{label}</th>{''.join(sel)}</tr>")
    return (f'<table class="lc-matrix"><thead><tr><th class="rh">Skor \\ Tenor (th)</th>{kepala}</tr></thead>'
            f'<tbody>{"".join(baris)}</tbody></table>'
            '<div class="lc-note">Angka = % pengajuan disetujui di sel tersebut. Arahkan kursor ke sel untuk melihat jumlah pengajuan.</div>')

def html_segmen(d):
    if len(d) == 0:
        return ""
    rows = []
    for (e, s), g in d.groupby(["education", "self_employed"]):
        rows.append(f"<tr><td>{'Sarjana' if e else 'Bukan sarjana'}</td><td>{'Wiraswasta' if s else 'Bukan wiraswasta'}</td>"
                    f"<td class='num'>{len(g):,}</td><td class='num'>{g[TARGET].mean():.1%}</td>"
                    f"<td class='num'>{g['loan_amount'].mean():.1f}</td></tr>")
    return ('<table class="lc-table"><thead><tr><th>Pendidikan</th><th>Pekerjaan</th><th class="num">Pengajuan</th>'
            '<th class="num">% disetujui</th><th class="num">Rata-rata pinjaman (jt)</th></tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table>')

# ---------- model ----------
def plot_roc():
    fig, ax = _fig(4.2, 3.0)
    for nama in MODEL:
        fpr, tpr, _ = roc_curve(y_te, PROB[nama])
        ax.plot(fpr, tpr, lw=1.6, color=WARNA_MODEL[nama], label=f"{nama} · AUC {TABEL.loc[nama, 'AUC']:.3f}")
    ax.plot([0, 1], [0, 1], ls=":", color=ABU_TUA, lw=0.8)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.legend(loc="lower right")
    return _rapikan(fig)

def plot_importance(nama):
    imp = IMPORTANCE[nama].sort_values().tail(8)
    fig, ax = _fig(4.2, 3.0)
    ax.barh([LABEL[f] for f in imp.index], imp.values, color=[BIRU if v == imp.max() else ABU_MUDA for v in imp.values], height=0.6)
    ax.set_xlabel("Penurunan AUC jika variabel diacak")
    ax.tick_params(axis="y", labelsize=7.5)
    ax.grid(axis="y", visible=False)
    return _rapikan(fig)

def plot_threshold(nama, threshold=0.5):
    grid = np.linspace(0.05, 0.95, 91)
    kurva = pd.DataFrame([hitung_metrik(y_te, PROB[nama], t) for t in grid], index=grid)
    fig, ax = _fig(4.2, 3.0)
    ax.plot(grid, kurva["Presisi"], color=BIRU, lw=1.6, label="Presisi")
    ax.plot(grid, kurva["Recall"], color=KUNING, lw=1.6, label="Recall")
    ax.axvline(threshold, color=MERAH, lw=1)
    ax.set_xlabel("Threshold peluang disetujui")
    ax.set_ylim(0, 1.02)
    ax.legend(loc="lower left")
    return _rapikan(fig)


BATAS_SETUJU, BATAS_TINJAU = 0.65, 0.40
MEDIAN_RASIO = df["rasio_pinjaman_pendapatan"].median()

def fmt_juta(juta):
    return f"{juta/1000:,.1f} miliar" if juta >= 1000 else f"{juta:,.1f} jt"

def html_kpi(k):
    if k is None:
        return '<div class="lc-muted">Tidak ada pengajuan yang cocok dengan filter ini.</div>'
    sel = [
        ("Pengajuan", f"{k['jumlah_pengajuan']:,}", ""),
        ("Disetujui", f"{k['tingkat_persetujuan']:.1%}", ""),
        ("Nilai diajukan", f"INR {fmt_juta(k['total_diajukan'])}", ""),
        ("Nilai disetujui", f"INR {fmt_juta(k['total_disetujui'])}", f"{k['total_disetujui']/k['total_diajukan']:.0%} dari diajukan"),
        ("Rata-rata pinjaman", f"INR {k['rata_pinjaman']:.1f} jt", ""),
        ("Median pendapatan/th", f"INR {k['median_pendapatan']:.1f} jt", ""),
        ("Pinjaman ÷ pendapatan", f"{k['rata_rasio_pinj_pend']:.2f}x", "rata-rata"),
        ("CIBIL disetujui / ditolak", f"{k['rata_cibil_disetujui']:.0f} / {k['rata_cibil_ditolak']:.0f}", "rata-rata"),
    ]
    isi = "".join(f'<div class="cell"><div class="lbl">{a}</div><div class="val">{b}</div><div class="sub">{c}</div></div>' for a, b, c in sel)
    return f'<div class="lc-kpi">{isi}</div>'

def update_portofolio(pendidikan, wiraswasta, skor_min, skor_max):
    if skor_min > skor_max:
        skor_min, skor_max = skor_max, skor_min
    d = filter_data(pendidikan, wiraswasta, skor_min, skor_max)
    return html_kpi(hitung_kpi(d)), plot_band_cibil(d), html_matriks(d), plot_nilai_pinjaman(d), html_segmen(d)

def ke_baris(nilai):
    d = dict(zip(FITUR_INPUT, map(float, nilai)))
    d["rasio_pinjaman_pendapatan"] = d["loan_amount"] / d["income_annum"]
    d["total_aset"] = sum(d[c] for c in KOLOM_ASET)
    d["rasio_aset_pinjaman"] = d["total_aset"] / d["loan_amount"]
    return pd.DataFrame([d])[FITUR]

def keputusan(p):
    if p >= BATAS_SETUJU:
        return "Disetujui", "ok"
    if p >= BATAS_TINJAU:
        return "Perlu ditinjau", "warn"
    return "Ditolak", "bad"

def dasar_penilaian(b):
    s = []
    if b["cibil_score"] >= BATAS_CIBIL:
        s.append(f"Skor CIBIL {b['cibil_score']:.0f} ≥ {BATAS_CIBIL}. Di portofolio, {SETUJU_ATAS:.0%} pengajuan dengan skor ini disetujui.")
    else:
        s.append(f"Skor CIBIL {b['cibil_score']:.0f} < {BATAS_CIBIL}. Di portofolio, hanya {SETUJU_BAWAH:.0%} pengajuan dengan skor ini disetujui.")
        if b["loan_term"] <= 4:
            s.append(f"Tenor {b['loan_term']:.0f} tahun. Untuk skor di bawah {BATAS_CIBIL}, tenor ≤ 4 tahun disetujui {SETUJU_RENDAH_PENDEK:.0%}.")
        else:
            s.append(f"Tenor {b['loan_term']:.0f} tahun. Untuk skor di bawah {BATAS_CIBIL}, tenor > 4 tahun disetujui {SETUJU_RENDAH_PANJANG:.0%}.")
    pct_skor = (df["cibil_score"] < b["cibil_score"]).mean()
    pct_pinj = (df["loan_amount"] < b["loan_amount"]).mean()
    s.append(f"Skor lebih tinggi dari {pct_skor:.0%} pemohon; pinjaman lebih besar dari {pct_pinj:.0%} pemohon.")
    s.append(f"Pinjaman {b['rasio_pinjaman_pendapatan']:.1f}x pendapatan tahunan (median portofolio {MEDIAN_RASIO:.1f}x).")
    return "".join(f"<li>{t}</li>" for t in s)

def html_hasil(semua, model_pilih, b):
    p = semua[model_pilih]
    teks, kelas = keputusan(p)
    baris = "".join(
        f"<tr{' class=sel' if n == model_pilih else ''}><td>{n}</td><td class='num'>{v:.1%}</td><td>{keputusan(v)[0]}</td></tr>"
        for n, v in semua.items())
    return f'''
    <div class="lc-result">
      <div class="head"><span class="tag {kelas}">{teks}</span>
        <span class="prob">{p:.0%}</span><span class="lc-muted">peluang disetujui · {model_pilih}</span></div>
      <table class="lc-table compact"><thead><tr><th>Model</th><th class="num">Peluang</th><th>Keputusan</th></tr></thead><tbody>{baris}</tbody></table>
      <div class="lbl2">Dasar penilaian</div><ul>{dasar_penilaian(b)}</ul>
      <div class="lc-note">Disetujui ≥ {BATAS_SETUJU:.2f} · ditinjau {BATAS_TINJAU:.2f}–{BATAS_SETUJU:.2f} · ditolak &lt; {BATAS_TINJAU:.2f}</div>
    </div>'''

def _kurva(model_pilih, dasar, fitur, xs, xlabel, garis=None):
    rows = pd.concat([ke_baris([x if k == fitur else v for k, v in dasar.items()]) for x in xs], ignore_index=True)
    prob = MODEL[model_pilih].predict_proba(rows)[:, 1]
    fig, ax = _fig(4.0, 2.3)
    ax.axhspan(BATAS_SETUJU, 1, color="#E8F3EC", zorder=0)
    ax.axhspan(0, BATAS_TINJAU, color="#FBECEC", zorder=0)
    ax.plot(xs, prob, color=BIRU, lw=1.6, drawstyle="steps-mid" if len(xs) < 15 else "default")
    ax.scatter([dasar[fitur]], [MODEL[model_pilih].predict_proba(ke_baris(list(dasar.values())))[0, 1]], color=MERAH, s=22, zorder=5)
    if garis:
        ax.axvline(garis, color=ABU_TUA, lw=0.8, ls="--")
    if len(xs) < 15:
        ax.set_xticks(xs)
    ax.set_ylim(0, 1)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Peluang")
    return _rapikan(fig)

def nilai_penilaian(model_pilih, *nilai):
    b = ke_baris(nilai)
    semua = {n: float(m.predict_proba(b)[0, 1]) for n, m in MODEL.items()}
    dasar = dict(zip(FITUR_INPUT, map(float, nilai)))
    return (html_hasil(semua, model_pilih, b.iloc[0]),
            _kurva(model_pilih, dasar, "cibil_score", np.arange(300, 901, 5), "Skor CIBIL (pemohon lain tetap)", BATAS_CIBIL),
            _kurva(model_pilih, dasar, "loan_term", np.arange(2, 21, 2), "Tenor, tahun (pemohon lain tetap)"))

def evaluasi_threshold(nama, threshold):
    pred = (PROB[nama] >= threshold).astype(int)
    cm = confusion_matrix(y_te, pred)
    m = hitung_metrik(y_te, PROB[nama], threshold)
    tabel_cm = f'''<table class="lc-table cm"><thead><tr><th></th><th class="num">Prediksi ditolak</th><th class="num">Prediksi disetujui</th></tr></thead>
      <tbody><tr><th>Aktual ditolak</th><td class="num">{cm[0,0]}</td><td class="num bad-t">{cm[0,1]}</td></tr>
      <tr><th>Aktual disetujui</th><td class="num bad-t">{cm[1,0]}</td><td class="num">{cm[1,1]}</td></tr></tbody></table>
      <div class="lc-note">Threshold {threshold:.2f}: {pred.mean():.0%} pengajuan uji disetujui · presisi {m["Presisi"]:.1%} · recall {m["Recall"]:.1%}.
      Angka merah = keputusan salah ({cm[0,1]} pengajuan berisiko ikut disetujui, {cm[1,0]} pemohon layak ikut ditolak).</div>'''
    return tabel_cm, plot_threshold(nama, threshold)

def html_metrik():
    kolom = ["Akurasi", "Presisi", "Recall", "F1-Score", "AUC", "CV Akurasi", "CV AUC"]
    kepala = "".join(f"<th class='num'>{k}</th>" for k in kolom)
    baris = ""
    for n, r in TABEL.iterrows():
        sel = "".join(f"<td class='num'>{r[k]:.3f}</td>" if "AUC" in k else f"<td class='num'>{r[k]:.1%}</td>" for k in kolom)
        baris += f"<tr><td>{n}</td>{sel}</tr>"
    return (f'<table class="lc-table"><thead><tr><th>Model</th>{kepala}</tr></thead><tbody>{baris}</tbody></table>'
            f'<div class="lc-note">Data uji {len(X_te):,} pengajuan (20%), threshold 0,5. CV = rata-rata 5-fold cross-validation di data latih.</div>')

def html_odds():
    top = pd.concat([ODDS.head(4), ODDS.tail(3)])
    baris = "".join(f"<tr><td>{r.fitur}</td><td class='num'>{r.odds_ratio:.2f}</td><td>{'naik' if r.odds_ratio > 1 else 'turun'}</td></tr>"
                    for r in top.itertuples())
    return ('<table class="lc-table compact"><thead><tr><th>Variabel</th><th class="num">Odds ratio</th><th>Peluang disetujui</th></tr></thead>'
            f'<tbody>{baris}</tbody></table><div class="lc-note">Logistic Regression, per kenaikan 1 simpangan baku.</div>')

def prediksi_massal(file, model_pilih):
    if file is None:
        raise gr.Error("Upload file CSV atau Excel dulu.")
    path = file if isinstance(file, str) else file.name
    data = pd.read_excel(path) if path.lower().endswith((".xlsx", ".xls")) else pd.read_csv(path)
    kurang = [c for c in FITUR_INPUT if c not in data.columns.str.strip()]
    if kurang:
        raise gr.Error("Kolom berikut tidak ada di file: " + ", ".join(kurang))
    siap = siapkan_data(data)
    prob = MODEL[model_pilih].predict_proba(siap[FITUR])[:, 1]
    hasil = data.copy()
    hasil.columns = hasil.columns.str.strip()
    hasil["peluang"] = prob.round(3)
    hasil["keputusan"] = [keputusan(p)[0] for p in prob]
    out = "hasil_penilaian_loancheck.csv"
    hasil.to_csv(out, index=False)
    tampil = hasil[[c for c in ["loan_id", "cibil_score", "loan_term", "income_annum", "loan_amount", "peluang", "keputusan"] if c in hasil.columns]].copy()
    for c in ["income_annum", "loan_amount"]:
        if c in tampil:
            tampil[c] = (tampil[c] / 1e6).round(1)
    tampil = tampil.rename(columns={"loan_id": "ID", "cibil_score": "Skor", "loan_term": "Tenor", "income_annum": "Pendapatan (jt)",
                                    "loan_amount": "Pinjaman (jt)", "peluang": "Peluang", "keputusan": "Keputusan"}).sort_values("Peluang")
    ring = []
    for k in ["Disetujui", "Perlu ditinjau", "Ditolak"]:
        s = hasil[hasil["keputusan"] == k]
        nilai = s["loan_amount"].sum() / 1e6 if "loan_amount" in s else 0
        ring.append(f'<div class="cell"><div class="lbl">{k}</div><div class="val">{len(s)}</div><div class="sub">INR {nilai:,.1f} jt</div></div>')
    return f'<div class="lc-kpi three">{"".join(ring)}</div>', tampil, out

def html_validasi():
    nama = {"jumlah_pengajuan": "Jumlah pengajuan", "tingkat_persetujuan": "Tingkat persetujuan",
            "total_diajukan": "Total diajukan (jt INR)", "rata_pinjaman": "Rata-rata pinjaman (jt INR)"}
    baris = "".join(f"<tr><td>{nama.get(i, i)}</td><td class='num'>{r.dashboard:,.4f}</td><td class='num'>{r.manual:,.4f}</td><td class='num'>{r.selisih:.6f}</td></tr>"
                    for i, r in cek_kpi.iterrows())
    return ('<table class="lc-table compact"><thead><tr><th>KPI</th><th class="num">Fungsi dashboard</th><th class="num">Hitung manual</th>'
            f'<th class="num">Selisih</th></tr></thead><tbody>{baris}</tbody></table>'
            f'<div class="lc-note">Prediksi Logistic Regression pemohon pertama data uji: manual {p_manual:.6f}, model {p_model:.6f}. '
            'Rincian lengkap di validasi_manual.xlsx.</div>')

# Template antrian: 10 baris mentah dari data uji, format persis seperti file Kaggle, tanpa loan_status
TEMPLATE = "template_pengajuan.csv"
mentah.loc[X_te.index[:10]].drop(columns=[c for c in mentah.columns if c.strip() == "loan_status"]).to_csv(TEMPLATE, index=False)

uji = X_te.assign(status=y_te)
CONTOH = {
    "Skor tinggi": uji[(uji.status == 1) & (uji.cibil_score >= BATAS_CIBIL)].iloc[0],
    "Skor rendah, tenor panjang": uji[(uji.status == 0) & (uji.cibil_score < BATAS_CIBIL) & (uji.loan_term > 4)].iloc[0],
    "Skor rendah, tenor pendek": uji[(uji.status == 1) & (uji.cibil_score < BATAS_CIBIL) & (uji.loan_term <= 4)].iloc[0],
}
def isi_contoh(nama):
    r = CONTOH[nama]
    return [str(int(r[f])) if f in ("education", "self_employed") else round(float(r[f]), 1) for f in FITUR_INPUT]

AWAL = [FITUR_INPUT[f][4] for f in FITUR_INPUT]
print(nilai_penilaian(TERBAIK, *AWAL)[0][:120])


CSS = '''
.gradio-container {max-width: 1240px !important; margin: auto; font-size: 13px;}
.lc-header {display:flex; justify-content:space-between; align-items:baseline; border-bottom:2px solid #1F2937; padding:4px 2px 8px; margin-bottom:4px;}
.lc-header .name {font-size:20px; font-weight:700; color:#111827; letter-spacing:-.2px;}
.lc-header .desc {font-size:13px; color:#4B5563; margin-left:10px;}
.lc-header .src {font-size:11.5px; color:#6B7280;}
.lc-kpi {display:grid; grid-template-columns:repeat(8,1fr); border:1px solid #D1D5DB; background:#fff;}
.lc-kpi.three {grid-template-columns:repeat(3,1fr); max-width:620px;}
.lc-kpi .cell {padding:8px 10px; border-right:1px solid #E5E7EB;}
.lc-kpi .cell:last-child {border-right:none;}
.lc-kpi .lbl {font-size:11px; color:#6B7280; text-transform:uppercase; letter-spacing:.3px;}
.lc-kpi .val {font-size:17px; font-weight:700; color:#111827; margin-top:2px; white-space:nowrap;}
.lc-kpi .sub {font-size:11px; color:#6B7280; min-height:14px;}
.lc-panel-title {font-size:12px; font-weight:700; color:#111827; text-transform:uppercase; letter-spacing:.4px; margin:2px 0 4px;}
.lc-panel-title span {font-weight:400; text-transform:none; letter-spacing:0; color:#6B7280; margin-left:6px;}
.lc-table {border-collapse:collapse; width:100%; font-size:12.5px; background:#fff;}
.lc-table th, .lc-table td {border:0 !important; border-bottom:1px solid #E5E7EB !important; padding:5px 8px; text-align:left; white-space:nowrap;}
.lc-table thead th {background:#F3F4F6; color:#374151; font-weight:600; border-bottom:1px solid #D1D5DB !important;}
footer {display:none !important;}
.lc-table, .lc-matrix, .prose table {border:none !important;}
.lc-table tr, .lc-table thead, .lc-table tbody {border:none !important;}
.lc-table .num {text-align:right; font-variant-numeric:tabular-nums;}
.lc-table tr.sel td {font-weight:700; background:#F8FAFC;}
.lc-table.compact th, .lc-table.compact td {padding:3px 8px;}
.lc-table.cm td {font-size:15px; font-weight:700;}
.lc-table .bad-t {color:#C62828;}
.lc-matrix {border-collapse:collapse; width:100%; font-size:12px; font-variant-numeric:tabular-nums;}
.lc-matrix th, .lc-matrix td {border:1px solid #fff; padding:5px 4px; text-align:center;}
.lc-matrix thead th {background:#F3F4F6; color:#374151; font-weight:600;}
.lc-matrix th.rh {text-align:left; background:#F3F4F6; color:#374151; font-weight:600; white-space:nowrap; padding-right:8px;}
.lc-matrix td.kosong {color:#9CA3AF; background:#FAFAFA;}
.lc-note {font-size:11.5px; color:#6B7280; margin-top:5px; line-height:1.45;}
.lc-muted {color:#6B7280; font-size:12px; margin-left:6px;}
.lc-result {border:1px solid #D1D5DB; background:#fff; padding:10px 12px;}
.lc-result .head {display:flex; align-items:baseline; gap:8px; margin-bottom:8px;}
.lc-result .tag {font-weight:700; font-size:13px; padding:2px 8px; border:1px solid; text-transform:uppercase; letter-spacing:.4px;}
.lc-result .tag.ok {color:#1A7F37; border-color:#1A7F37;}
.lc-result .tag.warn {color:#B26A00; border-color:#B26A00;}
.lc-result .tag.bad {color:#C62828; border-color:#C62828;}
.lc-result .prob {font-size:26px; font-weight:700; color:#111827;}
.lc-result .lbl2 {font-size:11px; color:#6B7280; text-transform:uppercase; letter-spacing:.3px; margin-top:10px;}
.lc-result ul {margin:4px 0 0 16px; padding:0; font-size:12.5px; line-height:1.5;}
.lc-text {font-size:13px; line-height:1.55; color:#1F2937;}
.lc-text h4 {font-size:12px; text-transform:uppercase; letter-spacing:.4px; margin:12px 0 4px;}
.lc-text ol, .lc-text ul {margin:2px 0 0 18px; padding:0;}
'''
TEMA = gr.themes.Base(primary_hue="slate", neutral_hue="gray", radius_size="none", text_size="sm", spacing_size="sm",
                      font=[gr.themes.Font("Segoe UI"), gr.themes.Font("Helvetica Neue"), gr.themes.Font("Arial"), gr.themes.Font("sans-serif")]).set(
    block_shadow="none", block_border_width="1px", block_label_background_fill="transparent",
    block_label_text_color="#4B5563", block_title_text_color="#4B5563", block_label_text_weight="600",
    button_primary_background_fill="#1F2937", button_primary_background_fill_hover="#111827", button_primary_text_color="#ffffff",
    button_secondary_background_fill="#ffffff", button_secondary_border_color="#9CA3AF",
    slider_color="#1F4E79", checkbox_label_background_fill_selected="#1F2937", checkbox_label_text_color_selected="#FFFFFF",
)

def judul(teks, ket=""):
    return gr.HTML(f'<div class="lc-panel-title">{teks}{f"<span>{ket}</span>" if ket else ""}</div>')

def input_angka(f):
    label, lo, hi, step, awal = FITUR_INPUT[f]
    if f == "education":
        return gr.Dropdown(PENDIDIKAN, value=str(awal), label=label, min_width=120)
    if f == "self_employed":
        return gr.Dropdown(WIRASWASTA, value=str(awal), label=label, min_width=120)
    return gr.Number(value=awal, minimum=lo, maximum=hi, step=step, label=label, min_width=120)

with gr.Blocks(title="LoanCheck") as demo:
    gr.HTML('<div class="lc-header"><div><span class="name">LoanCheck</span>'
            '<span class="desc">Monitoring portofolio dan penilaian pengajuan pinjaman</span></div>'
            f'<div class="src">Data: Loan Approval Prediction Dataset (Kaggle) · {len(df):,} pengajuan · nilai dalam INR</div></div>')

    # ---------------- 1. Portofolio ----------------
    with gr.Tab("Portofolio"):
        with gr.Row(equal_height=True):
            f_pend = gr.Dropdown(["Semua", "Sarjana", "Bukan sarjana"], value="Semua", label="Pendidikan", scale=1)
            f_wira = gr.Dropdown(["Semua", "Ya", "Tidak"], value="Semua", label="Wiraswasta", scale=1)
            f_min = gr.Number(value=300, minimum=300, maximum=900, step=10, label="Skor CIBIL dari", scale=1)
            f_max = gr.Number(value=900, minimum=300, maximum=900, step=10, label="sampai", scale=1)
        out_kpi = gr.HTML()
        with gr.Row():
            with gr.Column(scale=1):
                judul("Persetujuan per rentang skor CIBIL", f"biru = skor ≥ {BATAS_CIBIL}")
                out_band = gr.Plot(show_label=False)
            with gr.Column(scale=1):
                judul("Persetujuan menurut skor dan tenor", "% disetujui")
                out_matriks = gr.HTML()
        with gr.Row():
            with gr.Column(scale=1):
                judul("Sebaran nilai pinjaman")
                out_nilai = gr.Plot(show_label=False)
            with gr.Column(scale=1):
                judul("Segmen pemohon")
                out_segmen = gr.HTML()
                gr.HTML(f'<div class="lc-note">Temuan utama: keputusan hampir sepenuhnya ditentukan skor CIBIL. Skor &lt; {BATAS_CIBIL} hanya '
                        f'{SETUJU_BAWAH:.0%} disetujui, dan yang disetujui semuanya bertenor ≤ 4 tahun. Pendidikan dan status '
                        'wiraswasta hampir tidak berpengaruh.</div>')
        filt = [f_pend, f_wira, f_min, f_max]
        keluar = [out_kpi, out_band, out_matriks, out_nilai, out_segmen]
        for k in filt:
            k.change(update_portofolio, filt, keluar)
        demo.load(update_portofolio, filt, keluar)

    # ---------------- 2. Penilaian ----------------
    with gr.Tab("Penilaian Pengajuan"):
        with gr.Row():
            with gr.Column(scale=6):
                with gr.Row():
                    model_pilih = gr.Radio(list(MODEL), value=TERBAIK, label="Model", scale=3)
                    contoh_pilih = gr.Dropdown(list(CONTOH), value=None, label="Isi dengan contoh dari data uji", scale=2)
                komp = {}
                kelompok = [("Pemohon", ["no_of_dependents", "education", "self_employed"]),
                            ("Pinjaman", ["income_annum", "loan_amount", "loan_term", "cibil_score"]),
                            ("Aset", ["residential_assets_value", "commercial_assets_value", "luxury_assets_value", "bank_asset_value"])]
                for nama_k, daftar in kelompok:
                    judul(nama_k)
                    with gr.Row():
                        for f in daftar:
                            komp[f] = input_angka(f)
                tombol = gr.Button("Nilai pengajuan", variant="primary")
            with gr.Column(scale=5):
                out_hasil = gr.HTML('<div class="lc-result lc-muted">Isi data pemohon lalu klik <b>Nilai pengajuan</b>.</div>')
        with gr.Row():
            with gr.Column():
                judul("Jika skor CIBIL berbeda", "titik merah = pemohon ini")
                out_k1 = gr.Plot(show_label=False)
            with gr.Column():
                judul("Jika tenor berbeda", "titik merah = pemohon ini")
                out_k2 = gr.Plot(show_label=False)
        semua_input = [komp[f] for f in FITUR_INPUT]
        tombol.click(nilai_penilaian, [model_pilih] + semua_input, [out_hasil, out_k1, out_k2])
        contoh_pilih.change(isi_contoh, contoh_pilih, semua_input)

    # ---------------- 3. Antrian ----------------
    with gr.Tab("Antrian Pengajuan"):
        gr.HTML('<div class="lc-note" style="margin-top:0">Nilai banyak pengajuan sekaligus. File CSV/Excel memakai format kolom '
                'yang sama dengan file Kaggle (kolom loan_status boleh tidak ada). Hasil diurutkan dari peluang terendah.</div>')
        with gr.Row(equal_height=True):
            file_in = gr.File(label="File pengajuan", file_types=[".csv", ".xlsx", ".xls"], elem_id="upload-data", scale=3, height=120)
            gr.File(value=TEMPLATE, label="Contoh format (10 pengajuan)", interactive=False, scale=2, height=120)
            with gr.Column(scale=2):
                model_m = gr.Radio(list(MODEL), value=TERBAIK, label="Model")
                tombol_m = gr.Button("Proses", variant="primary")
        out_ring = gr.HTML()
        out_tabel = gr.Dataframe(show_label=False, interactive=False, max_height=360)
        file_out = gr.File(label="Unduh hasil lengkap (CSV)")
        tombol_m.click(prediksi_massal, [file_in, model_m], [out_ring, out_tabel, file_out])

    # ---------------- 4. Model ----------------
    with gr.Tab("Model"):
        judul("Kinerja model")
        gr.HTML(html_metrik())
        with gr.Row():
            with gr.Column():
                judul("Kurva ROC", "data uji")
                gr.Plot(plot_roc(), show_label=False)
            with gr.Column():
                judul("Variabel paling berpengaruh", "permutation importance")
                model_imp = gr.Radio(list(MODEL), value=TERBAIK, show_label=False)
                plot_imp = gr.Plot(plot_importance(TERBAIK), show_label=False)
                model_imp.change(plot_importance, model_imp, plot_imp)
            with gr.Column():
                judul("Arah pengaruh")
                gr.HTML(html_odds())
        judul("Threshold keputusan", "geser untuk melihat dampaknya ke kesalahan keputusan")
        with gr.Row():
            with gr.Column(scale=2):
                model_th = gr.Radio(list(MODEL), value="Logistic Regression", label="Model")
                slider_th = gr.Slider(0.1, 0.9, value=0.5, step=0.05, label="Threshold")
                out_cm = gr.HTML()
            with gr.Column(scale=2):
                out_th = gr.Plot(show_label=False)
        for k in (model_th, slider_th):
            k.change(evaluasi_threshold, [model_th, slider_th], [out_cm, out_th])
        demo.load(evaluasi_threshold, [model_th, slider_th], [out_cm, out_th])
        gr.HTML(f'<div class="lc-note">Catatan: Random Forest hampir sempurna karena keputusan di data ini mengikuti pola tegas '
                f'(skor {BATAS_CIBIL} dan tenor). Angka ini kemungkinan tidak tercapai pada data kredit sungguhan.</div>')

    # ---------------- 5. Data & Metode ----------------
    with gr.Tab("Data & Metode"):
        with gr.Row():
            with gr.Column():
                gr.HTML(f'''<div class="lc-text">
                <h4>Sumber data</h4>
                Loan-Approval-Prediction-Dataset, Archit Sharma, Kaggle.<br>{URL_SUMBER}<br>
                {len(df):,} pengajuan · 11 variabel penjelas + status (Approved/Rejected) · nilai uang dalam rupee India ·
                data statis tanpa kolom tanggal · asal lembaga tidak dijelaskan pengunggah.
                <h4>Pengolahan</h4>
                <ol><li>Rapikan spasi di nama kolom dan isi teks</li><li>Buang loan_id (hanya nomor urut)</li>
                <li>Encoding: Graduate, Yes, Approved = 1</li><li>{LOG_NEGATIF["residential_assets_value"]} nilai aset rumah negatif diubah jadi 0</li>
                <li>Uang dibagi 1.000.000 (juta INR)</li><li>Tambah rasio pinjaman/pendapatan, total aset, rasio aset/pinjaman</li></ol>
                <h4>Model</h4>
                Split 80/20 stratified · 5-fold cross-validation · Logistic Regression dan KNN (k = 11) dengan StandardScaler ·
                Random Forest 200 pohon, kedalaman maks. 8.
                <h4>Batas keputusan</h4>
                Peluang ≥ {BATAS_SETUJU:.2f} disetujui, {BATAS_TINJAU:.2f}–{BATAS_SETUJU:.2f} ditinjau manual, &lt; {BATAS_TINJAU:.2f} ditolak.
                </div>''')
            with gr.Column():
                judul("Validasi perhitungan")
                gr.HTML(html_validasi())


if __name__ == "__main__":
    demo.launch(theme=TEMA, css=CSS)
