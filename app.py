"""
Aplikasi Streamlit: Klasifikasi Multivariat Tingkat Kemiskinan 34 Provinsi.
Logika mengikuti notebook UAS (urutan EDA -> preprocessing -> uji asumsi -> model -> evaluasi).
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from matplotlib.patches import Ellipse
from scipy import stats
from scipy.stats import chi2
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools.tools import add_constant
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

NASIONAL = 9.03
CAND = ["X1b_PengangguranPer1000Penduduk", "X2_PartisipasiSekolah16_18", "X3_AngkaHarapanHidup",
        "X4_IPM", "log_X5_PengeluaranPerKapita", "X6_AksesAirBersih", "X7_AksesListrik", "X9_RasioGini"]
FITUR = ["X1b_PengangguranPer1000Penduduk", "X2_PartisipasiSekolah16_18", "X3_AngkaHarapanHidup",
         "log_X5_PengeluaranPerKapita", "X6_AksesAirBersih", "X7_AksesListrik", "X9_RasioGini", "X10_JawaBali"]
MODEL_NAMES = ["LDA", "QDA", "Regresi Logistik", "Naive Bayes", "GMM"]
DEFAULT_CSV = Path(__file__).parent / "master_data_34provinsi_2024.csv"


# ----------------------------------------------------------------------------
# Model GMM (sama dengan notebook: GMM tanpa label, cluster dipetakan ke label mayoritas)
# ----------------------------------------------------------------------------
class ModelGMM(BaseEstimator, ClassifierMixin):
    def __init__(self, n_components=2, random_state=42):
        self.n_components = n_components
        self.random_state = random_state

    def fit(self, X, y):
        self.gmm = GaussianMixture(n_components=self.n_components, random_state=self.random_state)
        self.gmm.fit(X)
        cluster = self.gmm.predict(X)
        self.classes_ = np.unique(y)
        self.mapping_ = {}
        for c in np.unique(cluster):
            self.mapping_[c] = np.bincount(y[cluster == c]).argmax()
        return self

    def predict(self, X):
        cluster = self.gmm.predict(X)
        return np.array([self.mapping_[c] for c in cluster])

    def predict_proba(self, X):
        proba_cluster = self.gmm.predict_proba(X)
        proba_kelas = np.zeros((X.shape[0], 2))
        for c, label in self.mapping_.items():
            proba_kelas[:, label] += proba_cluster[:, c]
        return proba_kelas


def create_model(nama):
    clf = {"LDA": LinearDiscriminantAnalysis(),
           "QDA": QuadraticDiscriminantAnalysis(reg_param=0.1),
           "Regresi Logistik": LogisticRegression(max_iter=2000),
           "Naive Bayes": GaussianNB(),
           "GMM": ModelGMM()}[nama]
    return Pipeline([("scaler", StandardScaler()), ("clf", clf)])


# ----------------------------------------------------------------------------
# Fungsi statistik (sama dengan notebook)
# ----------------------------------------------------------------------------
def winsorize_iqr(s, k=1.5):
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    return s.clip(q1 - k * iqr, q3 + k * iqr)


def iqr_outliers(df_raw):
    kolom_angka = df_raw.select_dtypes(include="number").columns
    hasil = []
    for col in kolom_angka:
        q1, q3 = df_raw[col].quantile(0.25), df_raw[col].quantile(0.75)
        iqr = q3 - q1
        bawah, atas = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        pencilan = df_raw[(df_raw[col] < bawah) | (df_raw[col] > atas)]
        hasil.append({"Variabel": col, "Jumlah pencilan": len(pencilan),
                      "Provinsi": ", ".join(pencilan["Provinsi"]) if len(pencilan) > 0 else "-"})
    return pd.DataFrame(hasil), list(kolom_angka)


def hitung_vif(df, cols):
    Z = add_constant(StandardScaler().fit_transform(df[cols]))
    return pd.DataFrame({"Variabel": cols,
                         "VIF": [round(variance_inflation_factor(Z, i + 1), 2) for i in range(len(cols))]})


def box_m_test(X, y):
    """Box's M tanpa regularisasi (dipakai untuk grafik chi-square di notebook)."""
    classes = np.unique(y)
    g = len(classes)
    N, p = X.shape
    covs, ns = [], []
    for c in classes:
        Xi = X[y == c]
        covs.append(np.cov(Xi, rowvar=False))
        ns.append(Xi.shape[0])
    S_pooled = sum((ni - 1) * Si for ni, Si in zip(ns, covs)) / (N - g)
    M = (N - g) * np.log(np.linalg.det(S_pooled)) - sum(
        (ni - 1) * np.log(np.linalg.det(Si)) for ni, Si in zip(ns, covs))
    c_fac = ((2 * p**2 + 3 * p - 1) / (6 * (p + 1) * (g - 1))) * (
        sum(1 / (ni - 1) for ni in ns) - 1 / (N - g))
    chi_stat = M * (1 - c_fac)
    dof = p * (p + 1) * (g - 1) / 2
    return chi_stat, dof, 1 - chi2.cdf(chi_stat, dof)


def box_m_reg(X, y):
    """Box's M dengan regularisasi kecil (versi yang dipakai di cell Evaluation notebook)."""
    g = np.unique(y)
    n, k, p = len(y), len(g), X.shape[1]
    reg = 1e-6 * np.eye(p)
    Ss = [np.cov(X[y == c], rowvar=False) + reg for c in g]
    ns = [(y == c).sum() for c in g]
    Sp = sum((ni - 1) * Si for ni, Si in zip(ns, Ss)) / (n - k)
    M = (n - k) * np.log(np.linalg.det(Sp)) - sum((ni - 1) * np.log(np.linalg.det(Si)) for ni, Si in zip(ns, Ss))
    c = ((2 * p**2 + 3 * p - 1) / (6 * (p + 1) * (k - 1))) * (sum(1 / (ni - 1) for ni in ns) - 1 / (n - k))
    chi = M * (1 - c)
    dfree = p * (p + 1) * (k - 1) / 2
    return {"chi2": chi, "df": dfree, "p": stats.chi2.sf(chi, dfree)}


def mardia(X):
    n, p = X.shape
    Xc = X - X.mean(axis=0)
    S = np.cov(X, rowvar=False)
    D = Xc @ np.linalg.pinv(S) @ Xc.T
    b1 = (D ** 3).sum() / n**2
    b2 = np.mean(np.diag(D) ** 2)
    chi_skew = n * b1 / 6
    df_skew = p * (p + 1) * (p + 2) / 6
    z_kurt = (b2 - p * (p + 2)) / np.sqrt(8 * p * (p + 2) / n)
    return {"skewness": b1, "p_skew": stats.chi2.sf(chi_skew, df_skew),
            "kurtosis": b2, "p_kurt": 2 * stats.norm.sf(abs(z_kurt))}


@st.cache_data(show_spinner="Menjalankan LOOCV untuk 5 model...")
def jalankan_loocv(X, y):
    loo = LeaveOneOut()
    pred, prob = {}, {}
    for nama in MODEL_NAMES:
        model = create_model(nama)
        pred[nama] = cross_val_predict(model, X, y, cv=loo)
        prob[nama] = cross_val_predict(model, X, y, cv=loo, method="predict_proba")[:, 1]
    return pred, prob


def tabel_metrik(y, pred, prob):
    rows = []
    for nama in MODEL_NAMES:
        p, pr = pred[nama], prob[nama]
        rows.append({"Model": nama,
                     "Akurasi": accuracy_score(y, p),
                     "Presisi": precision_score(y, p, zero_division=0),
                     "Recall": recall_score(y, p, zero_division=0),
                     "F1": f1_score(y, p, zero_division=0),
                     "AUC": roc_auc_score(y, pr)})
    return pd.DataFrame(rows).sort_values("Akurasi", ascending=False).round(3).reset_index(drop=True)


@st.cache_data(show_spinner=False)
def proses_data(df_raw):
    """Mengulang urutan preprocessing notebook dan mengembalikan semua hasil antara."""
    out = {}
    df = df_raw.copy()

    outlier_df, kolom_angka = iqr_outliers(df_raw)
    out["outlier_iqr"] = outlier_df.rename(columns={"Jumlah pencilan": "Jumlah pencilan"})
    out["kolom_angka"] = kolom_angka

    df["y"] = (df["Y_PersentaseMiskin"] > NASIONAL).astype(int)
    df["log_X5_PengeluaranPerKapita"] = np.log(df["X5_PengeluaranPerKapita"])
    df["X10_JawaBali"] = (df["X10_KlasifikasiWilayah"] == "Jawa-Bali").astype(int)

    X_num = df[CAND].values
    mean_vec = X_num.mean(axis=0)
    inv_cov = np.linalg.pinv(np.cov(X_num, rowvar=False))
    diff = X_num - mean_vec
    mahal = np.einsum("ij,jk,ik->i", diff, inv_cov, diff)
    df["mahalanobis_d2"] = mahal
    ambang = chi2.ppf(0.975, df=len(CAND))
    out["mahal_outlier"] = df.loc[df["mahalanobis_d2"] > ambang, ["Provinsi", "mahalanobis_d2"]]
    out["ambang_mahal"] = ambang
    out["mahal_dist"] = mahal

    kolom_outlier = outlier_df.loc[outlier_df["Jumlah pencilan"] > 0, "Variabel"].tolist()
    kolom_outlier = [c for c in kolom_outlier if c != "Y_PersentaseMiskin"]
    out["kolom_winsor"] = kolom_outlier
    df_before = df.copy()
    for c in kolom_outlier:
        df[c] = winsorize_iqr(df[c])
    out["df_before_winsor"] = df_before
    out["df"] = df

    out["vif_all"] = hitung_vif(df, CAND)
    out["vif_final"] = hitung_vif(df, FITUR)
    X = df[FITUR].values
    y = df["y"].values
    out["X"], out["y"] = X, y

    Z = StandardScaler().fit_transform(X)
    pca = PCA().fit(Z)
    out["pca_ratio"] = pca.explained_variance_ratio_
    out["pca_cum"] = np.cumsum(pca.explained_variance_ratio_)
    out["Z_pca"] = PCA().fit_transform(Z)

    shapiro = []
    for c in FITUR:
        if df[c].nunique() > 2:
            w, pv = stats.shapiro(df[c])
            shapiro.append({"Variabel": c, "W": round(w, 3), "p-value": round(pv, 4),
                            "Keputusan": "tidak normal" if pv < 0.05 else "normal"})
    out["shapiro"] = pd.DataFrame(shapiro)
    out["class_counts"] = df["y"].value_counts().sort_index()
    return out


# ----------------------------------------------------------------------------
# Tampilan
# ----------------------------------------------------------------------------
def muat_data():
    st.sidebar.header("Data")
    upload = st.sidebar.file_uploader("Unggah CSV (opsional)", type="csv")
    if upload is not None:
        return pd.read_csv(upload)
    if DEFAULT_CSV.exists():
        st.sidebar.caption(f"Memakai file: {DEFAULT_CSV.name}")
        return pd.read_csv(DEFAULT_CSV)
    st.sidebar.error("Unggah file CSV terlebih dahulu.")
    return None


def tab_eda(df_raw, hasil):
    st.subheader("Info data dan missing value")
    st.write(f"Jumlah baris: {df_raw.shape[0]}, kolom: {df_raw.shape[1]}")
    missing = df_raw.isna().sum()
    st.write("Kolom yang kosong:", missing[missing > 0].to_dict() if missing.sum() > 0 else "Tidak ada")

    st.subheader("Statistik deskriptif")
    st.dataframe(df_raw.describe().T.round(2))

    st.subheader("Deteksi outlier univariat (IQR)")
    st.dataframe(hasil["outlier_iqr"], use_container_width=True)

    st.subheader("Boxplot variabel numerik")
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.5))
    for i, col in enumerate(["X5_PengeluaranPerKapita", "X8_JumlahPenduduk_000", "X7_AksesListrik"]):
        sns.boxplot(y=df_raw[col], ax=axes[i], color="#d6e6f5")
        axes[i].set_title(col)
    plt.tight_layout()
    st.pyplot(fig)

    st.subheader("Histogram")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    sns.histplot(df_raw["Y_PersentaseMiskin"], bins=12, kde=True, ax=axes[0], color="#1f4e79")
    axes[0].axvline(NASIONAL, ls="--", color="grey")
    axes[0].set_title("Persentase Miskin (Nasional = 9,03%)")
    sns.histplot(np.log(df_raw["X5_PengeluaranPerKapita"]), bins=12, kde=True, ax=axes[1], color="#2e86c1")
    axes[1].set_title("Log Pengeluaran per Kapita")
    plt.tight_layout()
    st.pyplot(fig)

    st.subheader("Korelasi antarvariabel numerik")
    korelasi = df_raw[hasil["kolom_angka"]].corr()
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(korelasi, annot=True, fmt=".2f", cmap="RdBu_r", center=0, annot_kws={"size": 7}, ax=ax)
    ax.set_title("Korelasi Variabel Numerik")
    plt.tight_layout()
    st.pyplot(fig)


def tab_preprocessing(hasil):
    st.subheader("Pelabelan target")
    st.write(f"Tinggi (y=1): {int(hasil['class_counts'].get(1, 0))}, "
             f"Rendah (y=0): {int(hasil['class_counts'].get(0, 0))}")
    fig, ax = plt.subplots(figsize=(4, 3))
    sns.countplot(x="y", data=hasil["df"], palette="Blues", ax=ax)
    ax.set_xticks([0, 1], ["Rendah", "Tinggi"])
    ax.set_title("Distribusi Kelas Target")
    st.pyplot(fig)

    st.subheader("Winsorizing variabel outlier")
    st.write("Variabel yang di-winsorize:", hasil["kolom_winsor"])
    if hasil["kolom_winsor"]:
        fig, axes = plt.subplots(1, len(hasil["kolom_winsor"]), figsize=(4 * len(hasil["kolom_winsor"]), 4))
        axes = np.atleast_1d(axes)
        for ax, c in zip(axes, hasil["kolom_winsor"]):
            sns.boxplot(y=hasil["df"][c], ax=ax, color="#aed6f1")
            ax.set_title(f"Sesudah: {c}", fontsize=9)
        plt.tight_layout()
        st.pyplot(fig)

    st.subheader("Jarak Mahalanobis (outlier multivariat)")
    st.write(f"Ambang chi-square (0,975; df={len(CAND)}): {hasil['ambang_mahal']:.2f}")
    st.dataframe(hasil["mahal_outlier"], use_container_width=True)

    st.subheader("Seleksi fitur dengan VIF")
    c1, c2 = st.columns(2)
    c1.write("VIF kandidat awal")
    c1.dataframe(hasil["vif_all"], use_container_width=True)
    c2.write("VIF fitur final")
    c2.dataframe(hasil["vif_final"], use_container_width=True)
    st.write(f"Dimensi X: {hasil['X'].shape}, dimensi y: {hasil['y'].shape}")

    st.subheader("PCA")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].bar(range(1, len(hasil["pca_ratio"]) + 1), hasil["pca_ratio"], color="#2e86c1")
    ax[0].set_title("Scree Plot")
    ax[0].set_xlabel("Komponen")
    ax[0].set_ylabel("Proporsi Varians")
    ax[1].plot(range(1, len(hasil["pca_cum"]) + 1), hasil["pca_cum"], marker="o", color="#1f4e79")
    ax[1].axhline(0.8, ls="--", color="grey")
    ax[1].set_title("Kumulatif Varians Dijelaskan")
    plt.tight_layout()
    st.pyplot(fig)

    st.subheader("Normalitas univariat (Shapiro-Wilk)")
    st.dataframe(hasil["shapiro"], use_container_width=True)

    st.subheader("Q-Q plot normalitas multivariat")
    d2_sorted = np.sort(hasil["mahal_dist"])
    q = chi2.ppf((np.arange(1, len(d2_sorted) + 1) - 0.5) / len(d2_sorted), df=len(CAND))
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(q, d2_sorted, color="#1f4e79")
    ax.plot([0, q.max()], [0, q.max()], "r--")
    ax.set_xlabel("Kuantil Chi-Square Teoritis")
    ax.set_ylabel("Jarak Mahalanobis² Terurut")
    ax.set_title("Q-Q Plot Normalitas Multivariat")
    st.pyplot(fig)


def tab_uji_asumsi(hasil):
    X, y, Z_pca = hasil["X"], hasil["y"], hasil["Z_pca"]
    chi_stat, dof, p_val = box_m_test(X, y)
    ket = "HOMOGEN -> LDA" if p_val > 0.05 else "TIDAK HOMOGEN -> QDA"
    st.subheader("Box's M (grafik chi-square)")
    st.write(f"chi2 = {chi_stat:.3f}, df = {dof:.0f}, p = {p_val:.4f} -> {ket}")

    alpha = 0.05
    crit = chi2.ppf(1 - alpha, dof)
    x_grid = np.linspace(0, max(crit * 1.6, chi_stat * 1.25, dof + 10), 400)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    ax = axes[0]
    ax.plot(x_grid, chi2.pdf(x_grid, dof), color="#1f4e78", lw=2, label=f"Chi-Square (df={dof:.1f})")
    xr = x_grid[x_grid >= crit]
    ax.fill_between(xr, chi2.pdf(xr, dof), color="#d9534f", alpha=0.25,
                    label=f"Daerah Tolak H0 (alpha={alpha}, kritis={crit:.2f})")
    ax.axvline(crit, color="#d9534f", ls="--", lw=1.5, label=f"Nilai Kritis = {crit:.2f}")
    ax.axvline(chi_stat, color="#2ca02c", lw=2, label=f"Box's M (chi2) = {chi_stat:.2f}")
    ax.set_title(f"Box's M Test (p-value = {p_val:.4f})\n{ket}", fontsize=11)
    ax.set_xlabel("Statistik Chi-Square")
    ax.set_ylabel("Densitas")
    ax.legend(fontsize=8.5, loc="upper right")
    ax.grid(alpha=0.25)

    ax2 = axes[1]
    colors = {0: "#4c72b0", 1: "#dd8452"}
    labels_map = {0: "Rendah (y=0)", 1: "Tinggi (y=1)"}
    for k in np.unique(y):
        pts = Z_pca[y == k, :2]
        ax2.scatter(pts[:, 0], pts[:, 1], c=colors[k], label=labels_map[k], alpha=0.8, edgecolor="white", s=55)
        cov_k = np.cov(pts, rowvar=False)
        eigvals, eigvecs = np.linalg.eigh(cov_k)
        order = eigvals.argsort()[::-1]
        eigvals, eigvecs = eigvals[order], eigvecs[:, order]
        angle = np.degrees(np.arctan2(eigvecs[1, 0], eigvecs[0, 0]))
        width, height = 2 * 1.5 * np.sqrt(np.maximum(eigvals, 1e-8))
        ax2.add_patch(Ellipse(xy=pts.mean(axis=0), width=width, height=height, angle=angle,
                              edgecolor=colors[k], fc="none", lw=1.8, ls="--"))
    ax2.set_title("Sebaran Z_pca (PC1 vs PC2) & Elips Kovarians")
    ax2.set_xlabel("PC1")
    ax2.set_ylabel("PC2")
    ax2.legend(fontsize=8.5)
    ax2.grid(alpha=0.25)
    plt.tight_layout()
    st.pyplot(fig)

    st.subheader("Evaluasi asumsi: Mardia dan Box's M (versi regularisasi)")
    m = mardia(X)
    b = box_m_reg(X, y)
    st.write(f"Mardia skewness: {m['skewness']:.3f} (p = {m['p_skew']:.4f})")
    st.write(f"Mardia kurtosis: {m['kurtosis']:.3f} (p = {m['p_kurt']:.4f})")
    st.write(f"Box's M: chi2 = {b['chi2']:.3f}, df = {b['df']:.0f}, p = {b['p']:.4f}")
    if b["p"] < 0.05:
        st.warning("Kovarians antarkelas TIDAK sama: asumsi LDA dilanggar. QDA atau GMM lebih sesuai.")
    else:
        st.success("Kovarians antarkelas sama: asumsi LDA terpenuhi.")


def tab_model(hasil):
    X, y = hasil["X"], hasil["y"]
    pred, prob = jalankan_loocv(X, y)
    tabel = tabel_metrik(y, pred, prob)
    st.subheader("Tabel metrik (Leave-One-Out CV)")
    st.dataframe(tabel, use_container_width=True)

    st.subheader("Matriks konfusi")
    fig, axes = plt.subplots(1, 5, figsize=(18, 3.6))
    for ax, nama in zip(axes, MODEL_NAMES):
        cm = confusion_matrix(y, pred[nama])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                    xticklabels=["Rendah", "Tinggi"], yticklabels=["Rendah", "Tinggi"])
        ax.set_title(nama)
        ax.set_xlabel("Prediksi")
        ax.set_ylabel("Aktual")
    plt.tight_layout()
    st.pyplot(fig)

    terbaik = tabel.iloc[0]["Model"]
    st.subheader(f"Laporan klasifikasi model terbaik: {terbaik}")
    rep = classification_report(y, pred[terbaik], target_names=["Rendah (y=0)", "Tinggi (y=1)"],
                                zero_division=0, output_dict=True)
    df_rep = pd.DataFrame(rep).T
    df_rep["support"] = df_rep["support"].astype(int)
    df_rep = df_rep.round(2).rename(columns={"precision": "Presisi", "recall": "Recall",
                                             "f1-score": "F1-score", "support": "Jumlah"})
    st.dataframe(df_rep, use_container_width=True)

    st.subheader("Kurva ROC")
    fig, ax = plt.subplots(figsize=(6, 5))
    for nama in MODEL_NAMES:
        fpr, tpr, _ = roc_curve(y, prob[nama])
        ax.plot(fpr, tpr, label=f"{nama} (AUC={roc_auc_score(y, prob[nama]):.3f})")
    ax.plot([0, 1], [0, 1], ls="--", color="grey")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Kurva ROC (Leave-One-Out CV)")
    ax.legend(fontsize=8)
    st.pyplot(fig)


def main():
    st.set_page_config(page_title="Klasifikasi Kemiskinan 34 Provinsi", layout="wide")
    st.title("Klasifikasi Multivariat Tingkat Kemiskinan 34 Provinsi di Indonesia")
    st.caption("LDA, QDA, Regresi Logistik, Naive Bayes, dan GMM dengan Leave-One-Out CV")

    df_raw = muat_data()
    if df_raw is None:
        st.stop()
    hasil = proses_data(df_raw)

    t1, t2, t3, t4 = st.tabs(["EDA", "Preprocessing", "Uji Asumsi", "Model & Evaluasi"])
    with t1:
        tab_eda(df_raw, hasil)
    with t2:
        tab_preprocessing(hasil)
    with t3:
        tab_uji_asumsi(hasil)
    with t4:
        tab_model(hasil)


if __name__ == "__main__":
    main()
