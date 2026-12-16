
from __future__ import annotations

import json
import os
import warnings
from typing import Dict, List, Tuple

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.datasets import load_breast_cancer, load_digits, load_iris
from sklearn.decomposition import FastICA, PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import (
    RFE,
    SelectFromModel,
    SelectKBest,
    VarianceThreshold,
    chi2,
    f_classif,
    mutual_info_classif,
)
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import Isomap, TSNE, trustworthiness
from sklearn.model_selection import (
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

warnings.filterwarnings("ignore")

# ── Student Personalization & Global Configuration ───────────────────────────
STUDENT_NAME = "Abebe Getachew"
STUDENT_ID = "0044/16"
INSTITUTION = "Kombolcha Institute of Technology"
COURSE = "Fundamentals of Machine Learning · Chapter 4"
SEED = 4416  # Derived from Student ID 0044/16

np.random.seed(SEED)
FIG_DIR = "figures"
os.makedirs(FIG_DIR, exist_ok=True)

# Cohesive custom color palette (Teal / Slate / Amber / Crimson / Indigo)
PALETTE = {
    "teal": "#0F766E",
    "blue": "#0369A1",
    "amber": "#D97706",
    "crimson": "#BE123C",
    "indigo": "#4338CA",
    "slate": "#334155",
}

plt.rcParams.update({
    "figure.dpi": 140,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titleweight": "bold",
    "font.size": 9.5,
})

CV = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=SEED)

RESULTS: Dict[str, object] = {
    "metadata": {
        "author": STUDENT_NAME,
        "student_id": STUDENT_ID,
        "institution": INSTITUTION,
        "course": COURSE,
        "seed": SEED,
        "datasets": {
            "part_a_selection": "Breast Cancer Wisconsin (569 x 30, 2 classes)",
            "part_b_extraction": "Handwritten Digits (1797 x 64, 10 classes)",
            "part_b2_lda_vs_pca": "Iris (150 x 4, 3 classes)",
            "part_b7_ica": "Synthetic 3-source mixture (FM chirp, triangle, square-cosine)",
        },
    }
}


class CorrelationFilter(BaseEstimator, TransformerMixin):
    """Leak-free scikit-learn transformer that drops highly correlated features."""

    def __init__(self, threshold: float = 0.90) -> None:
        self.threshold = threshold

    def fit(self, X, y=None):
        df = pd.DataFrame(X)
        corr = df.corr().abs()
        upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
        self.drop_idx_ = [
            i for i, col in enumerate(upper.columns) if (upper[col] > self.threshold).any()
        ]
        self.keep_mask_ = np.ones(df.shape[1], dtype=bool)
        if self.drop_idx_:
            self.keep_mask_[self.drop_idx_] = False
        return self

    def transform(self, X):
        arr = np.asarray(X)
        return arr[:, self.keep_mask_]


def cv_accuracy(model, X, y) -> Tuple[float, float]:
    """Compute mean and std accuracy using RepeatedStratifiedKFold."""
    scores = cross_val_score(model, X, y, cv=CV, n_jobs=-1)
    return float(scores.mean()), float(scores.std())


def plot_scatter(
    Z: np.ndarray,
    y: np.ndarray,
    title: str,
    ax: plt.Axes,
    cmap: str = "tab10",
    axis_label: str = "Component",
):
    """Render a clean 2-D embedding scatter plot."""
    sc = ax.scatter(Z[:, 0], Z[:, 1], c=y, cmap=cmap, s=14, alpha=0.85, edgecolors="none")
    ax.set_title(title, fontsize=10)
    ax.set_xlabel(f"{axis_label} 1")
    ax.set_ylabel(f"{axis_label} 2")
    return sc


def encode_bottleneck(X: np.ndarray, ae: MLPRegressor, bottleneck_idx: int) -> np.ndarray:
    """Forward pass through the encoder layers of a trained tanh MLP autoencoder."""
    act = X
    for W, b in zip(ae.coefs_[:bottleneck_idx], ae.intercepts_[:bottleneck_idx]):
        act = np.tanh(act @ W + b)
    return act


def run_part_a_feature_selection() -> None:
    """Part A (A1-A6): Feature Selection on Breast Cancer Wisconsin."""
    cancer = load_breast_cancer(as_frame=True)
    X_bc, y_bc = cancer.data, cancer.target
    feat_names = np.array(X_bc.columns)
    print(f"[Part A] Breast Cancer dataset: {X_bc.shape}, classes={len(np.unique(y_bc))}")

    # ── A1 · Variance Threshold (0–1 scaled so feature variances are comparable)
    X_minmax = pd.DataFrame(MinMaxScaler().fit_transform(X_bc), columns=feat_names)
    variances = X_minmax.var().sort_values()
    var_thresh = 0.02
    vt = VarianceThreshold(var_thresh).fit(X_minmax)
    vt_dropped = list(feat_names[~vt.get_support()])
    vt_kept = list(feat_names[vt.get_support()])
    print(f"A1 VarianceThreshold({var_thresh}) -> kept {len(vt_kept)}, dropped {len(vt_dropped)}")
    RESULTS["a1_variance"] = {
        "threshold": var_thresh,
        "kept_count": len(vt_kept),
        "dropped_count": len(vt_dropped),
        "dropped": vt_dropped,
        "lowest_5_variances": variances.head(5).round(4).to_dict(),
        "highest_5_variances": variances.tail(5).round(4).to_dict(),
    }

    # ── A2 · Correlation Filter (|r| > 0.90)
    corr_matrix = X_bc.corr().abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    high_pairs = upper.stack()
    high_pairs = high_pairs[high_pairs > 0.90].sort_values(ascending=False).round(3)
    corr_dropped = sorted({c for c in upper.columns if (upper[c] > 0.90).any()})
    print(f"A2 CorrelationFilter(>0.90) -> drops {len(corr_dropped)} features")
    RESULTS["a2_correlation"] = {
        "threshold": 0.90,
        "dropped_count": len(corr_dropped),
        "dropped": corr_dropped,
        "top_pairs": {f"{a} & {b}": float(v) for (a, b), v in high_pairs.head(10).items()},
    }

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.0))
    variances.plot.barh(ax=axes[0], color=PALETTE["teal"], edgecolor="none")
    axes[0].axvline(var_thresh, color=PALETTE["crimson"], ls="--", lw=1.4, label=f"Threshold = {var_thresh}")
    axes[0].set_title("A1 · Feature Variance (MinMax 0–1 Scaled)")
    axes[0].set_xlabel("Variance")
    axes[0].tick_params(axis="y", labelsize=7)
    axes[0].legend(loc="lower right")

    im = axes[1].imshow(X_bc.corr(), cmap="RdBu_r", vmin=-1, vmax=1)
    axes[1].set_xticks(range(len(feat_names)))
    axes[1].set_yticks(range(len(feat_names)))
    axes[1].set_xticklabels(feat_names, rotation=90, fontsize=5.5)
    axes[1].set_yticklabels(feat_names, fontsize=5.5)
    axes[1].set_title("A2 · Feature Correlation Matrix (30 × 30)")
    axes[1].grid(False)
    plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.03)
    fig.suptitle(f"Part A1–A2 · Variance & Redundancy Analysis — {STUDENT_NAME} ({STUDENT_ID})", fontsize=11, y=0.99)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig1_variance_correlation.png"))

    # ── A3 · Univariate Filters (ANOVA F-test, Chi-Square, Mutual Information)
    k_top = 8
    X_std = StandardScaler().fit_transform(X_bc)
    f_sel = SelectKBest(f_classif, k=k_top).fit(X_bc, y_bc)
    c_sel = SelectKBest(chi2, k=k_top).fit(X_minmax, y_bc)
    m_sel = SelectKBest(lambda X, y: mutual_info_classif(X, y, random_state=SEED), k=k_top).fit(X_bc, y_bc)
    uni_top = {
        "anova": list(feat_names[f_sel.get_support()]),
        "chi2": list(feat_names[c_sel.get_support()]),
        "mutual_info": list(feat_names[m_sel.get_support()]),
    }
    consensus = sorted(set(uni_top["anova"]) & set(uni_top["chi2"]) & set(uni_top["mutual_info"]))
    print(f"A3 Univariate top-{k_top} consensus across all 3 tests ({len(consensus)}):", consensus)
    RESULTS["a3_univariate_top8"] = uni_top
    RESULTS["a3_consensus"] = consensus

    # ── A4 · RFE Wrapper (Logistic Regression)
    rfe = RFE(LogisticRegression(max_iter=3000, random_state=SEED), n_features_to_select=k_top).fit(X_std, y_bc)
    rfe_feats = list(feat_names[rfe.support_])
    print(f"A4 RFE top-{k_top}:", rfe_feats)
    RESULTS["a4_rfe_top8"] = rfe_feats

    # ── A5 · Embedded Methods (L1 Logistic Sparsity & Random Forest Importance)
    l1_model = LogisticRegression(penalty="l1", solver="saga", C=0.15, max_iter=6000, random_state=SEED).fit(X_std, y_bc)
    nz_mask = np.abs(l1_model.coef_).sum(axis=0) > 0
    l1_keep = list(feat_names[nz_mask])
    l1_drop = list(feat_names[~nz_mask])

    rf_full = RandomForestClassifier(n_estimators=300, random_state=SEED).fit(X_bc, y_bc)
    rf_imp = pd.Series(rf_full.feature_importances_, index=feat_names).sort_values()
    rf_top8 = list(rf_imp.index[-k_top:][::-1])
    print(f"A5 L1-LogReg keeps {len(l1_keep)} features | RF top-{k_top}:", rf_top8[:4], "...")
    RESULTS["a5_embedded"] = {
        "l1_kept_count": len(l1_keep),
        "l1_kept": l1_keep,
        "l1_dropped": l1_drop,
        "rf_top8": rf_top8,
        "rf_top5_scores": rf_imp.tail(5).round(4).to_dict(),
    }

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.0))
    pd.Series(f_sel.scores_, index=feat_names).sort_values().plot.barh(ax=axes[0], color=PALETTE["blue"])
    axes[0].set_title("A3 · ANOVA F-Score Ranking (30 Features)")
    axes[0].set_xlabel("F-statistic")
    axes[0].tick_params(axis="y", labelsize=7)

    rf_imp.plot.barh(ax=axes[1], color=PALETTE["amber"])
    axes[1].set_title("A5 · Random Forest Gini Importance")
    axes[1].set_xlabel("Importance")
    axes[1].tick_params(axis="y", labelsize=7)
    fig.suptitle(f"Part A3 & A5 · Univariate & Embedded Feature Rankings — {STUDENT_NAME} ({STUDENT_ID})", fontsize=11, y=0.99)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig2_feature_scores.png"))

    # ── A6 · Leak-Free Benchmark Across ALL Selection Methods
    clf_rf = RandomForestClassifier(n_estimators=80, random_state=SEED)
    experiments = {
        "All 30 features (Baseline)": make_pipeline(clf_rf),
        f"Variance threshold ({len(vt_kept)} kept)": make_pipeline(MinMaxScaler(), VarianceThreshold(var_thresh), clf_rf),
        f"Correlation filter ({30 - len(corr_dropped)} kept)": make_pipeline(CorrelationFilter(0.90), clf_rf),
        f"ANOVA top-{k_top}": make_pipeline(SelectKBest(f_classif, k=k_top), clf_rf),
        f"Chi-square top-{k_top}": make_pipeline(MinMaxScaler(), SelectKBest(chi2, k=k_top), clf_rf),
        f"Mutual-info top-{k_top}": make_pipeline(
            SelectKBest(lambda X, y: mutual_info_classif(X, y, random_state=SEED), k=k_top), clf_rf
        ),
        f"RFE (LogReg) top-{k_top}": make_pipeline(
            StandardScaler(), RFE(LogisticRegression(max_iter=3000, random_state=SEED), n_features_to_select=k_top), clf_rf
        ),
        "L1-Logistic selector": make_pipeline(
            StandardScaler(),
            SelectFromModel(LogisticRegression(penalty="l1", solver="saga", C=0.15, max_iter=6000, random_state=SEED)),
            clf_rf,
        ),
        f"RF-importance top-{k_top}": make_pipeline(
            SelectFromModel(RandomForestClassifier(n_estimators=80, random_state=SEED), max_features=k_top, threshold=-np.inf),
            clf_rf,
        ),
    }

    rows = []
    for name, pipe in experiments.items():
        mean_acc, std_acc = cv_accuracy(pipe, X_bc, y_bc)
        rows.append((name, mean_acc, std_acc))
        print(f"A6 {name:34s} -> {mean_acc:.4f} ± {std_acc:.4f}")

    sel_df = pd.DataFrame(rows, columns=["method", "mean", "std"])
    RESULTS["a6_selection_accuracy"] = {
        r.method: [round(r["mean"], 4), round(r["std"], 4)] for _, r in sel_df.iterrows()
    }

    # Accuracy vs k curve across 10 representative k values using ANOVA inside CV
    ks = [1, 2, 3, 5, 8, 12, 16, 20, 25, 30]
    k_scores = [cv_accuracy(make_pipeline(SelectKBest(f_classif, k=k), clf_rf), X_bc, y_bc) for k in ks]
    RESULTS["a6_k_curve"] = {str(k): round(m, 4) for k, (m, _) in zip(ks, k_scores)}

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    y_pos = np.arange(len(sel_df))
    axes[0].barh(y_pos, sel_df["mean"][::-1], xerr=sel_df["std"][::-1], color=PALETTE["indigo"], capsize=3, alpha=0.9)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(sel_df["method"][::-1], fontsize=8.5)
    axes[0].set_xlim(0.90, 0.995)
    axes[0].set_xlabel("Repeated Stratified CV Accuracy")
    axes[0].set_title("A6 · Leak-Free Benchmark (Breast Cancer)")
    for idx, (val, err) in enumerate(zip(sel_df["mean"][::-1], sel_df["std"][::-1])):
        axes[0].text(0.902, idx, f"{val:.3f} ± {err:.3f}", va="center", ha="left", color="white", fontsize=8, fontweight="bold")

    axes[1].errorbar(
        ks, [m for m, _ in k_scores], yerr=[s for _, s in k_scores],
        color=PALETTE["teal"], marker="o", ms=4, capsize=2.5, lw=1.6
    )
    axes[1].axhline(sel_df.iloc[0]["mean"], color=PALETTE["crimson"], ls="--", lw=1.2, label="All 30 features")
    axes[1].set_xlabel("k = Number of ANOVA-Selected Features")
    axes[1].set_ylabel("CV Accuracy")
    axes[1].set_title("A6 · Sensitivity Curve: Accuracy vs. Feature Count k")
    axes[1].legend(loc="lower right")
    fig.suptitle(f"Part A6 · Leak-Free Feature Selection Performance — {STUDENT_NAME} ({STUDENT_ID})", fontsize=11, y=0.99)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig3_selection_comparison.png"))


def run_part_b_feature_extraction() -> None:
    """Part B (B1-B7): PCA, LDA, t-SNE, Isomap, Autoencoder, Quantitative Comparison, ICA."""
    digits = load_digits()
    X_dig, y_dig = digits.data, digits.target
    X_dig_std = StandardScaler().fit_transform(X_dig)
    print(f"\n[Part B] Digits dataset: {X_dig.shape}, classes={len(np.unique(y_dig))}")

    # ── B1 · PCA: Explained Variance Curve + Leak-Free Accuracy vs Components
    pca_full = PCA(random_state=SEED).fit(X_dig_std)
    cum_var = np.cumsum(pca_full.explained_variance_ratio_)
    k90, k95, k99 = [int(np.argmax(cum_var >= t) + 1) for t in (0.90, 0.95, 0.99)]
    print(f"B1 PCA components for 90% / 95% / 99% variance: {k90} / {k95} / {k99}")
    RESULTS["b1_pca_variance_components"] = {"90": k90, "95": k95, "99": k99}

    acc_64 = cv_accuracy(make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, random_state=SEED)), X_dig, y_dig)
    comp_grid = sorted({2, 5, 10, 16, 25, k90, k95, 50, 64})
    pca_acc = {}
    for k in comp_grid:
        pipe = make_pipeline(StandardScaler(), PCA(n_components=k, random_state=SEED), LogisticRegression(max_iter=3000, random_state=SEED))
        pca_acc[k] = cv_accuracy(pipe, X_dig, y_dig)
        print(f"B1 PCA k={k:2d} -> {pca_acc[k][0]:.4f} ± {pca_acc[k][1]:.4f}")

    RESULTS["b1_pca_accuracy"] = {
        "64_original": [round(acc_64[0], 4), round(acc_64[1], 4)],
        **{str(k): [round(v[0], 4), round(v[1], 4)] for k, v in pca_acc.items()},
    }

    Z_pca2 = PCA(n_components=2, random_state=SEED).fit_transform(X_dig_std)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
    axes[0].plot(range(1, 65), cum_var, color=PALETTE["teal"], marker="o", ms=2.8)
    for thresh, k_val in ((0.90, k90), (0.95, k95), (0.99, k99)):
        axes[0].axhline(thresh, color=PALETTE["crimson"], ls="--", lw=0.8)
        axes[0].axvline(k_val, color=PALETTE["slate"], ls=":", lw=0.9)
        axes[0].annotate(f"{int(thresh * 100)}% → {k_val}", (k_val, thresh), textcoords="offset points", xytext=(5, -12), fontsize=8)
    axes[0].set_title("B1 · Cumulative Explained Variance")
    axes[0].set_xlabel("Number of Principal Components")
    axes[0].set_ylabel("Cumulative Variance Ratio")

    axes[1].plot(comp_grid, [pca_acc[k][0] for k in comp_grid], color=PALETTE["blue"], marker="s", ms=5, label="PCA + LogReg")
    axes[1].axhline(acc_64[0], color=PALETTE["amber"], ls="--", lw=1.5, label=f"All 64 pixels ({acc_64[0]:.3f})")
    axes[1].set_title("B1 · Leak-Free Accuracy vs. PCA Components")
    axes[1].set_xlabel("Number of Principal Components")
    axes[1].set_ylabel("CV Accuracy")
    axes[1].legend(loc="lower right")

    sc_p = plot_scatter(Z_pca2, y_dig, "B1 · PCA Projection (64D → 2D)", axes[2], cmap="tab10", axis_label="PC")
    plt.colorbar(sc_p, ax=axes[2], label="Digit Class")
    fig.suptitle(f"Part B1 · Principal Component Analysis on Digits — {STUDENT_NAME} ({STUDENT_ID})", fontsize=11, y=0.99)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig4_pca.png"))

    # ── B2 · LDA vs PCA on Iris (3 classes -> max 2 discriminant axes)
    iris = load_iris(as_frame=True)
    X_ir, y_ir = iris.data, iris.target
    X_ir_std = StandardScaler().fit_transform(X_ir)

    lda_ir = LDA(n_components=2).fit(X_ir_std, y_ir)
    Z_ir_lda = lda_ir.transform(X_ir_std)
    Z_ir_pca = PCA(n_components=2, random_state=SEED).fit_transform(X_ir_std)

    lda_cv = cv_accuracy(make_pipeline(StandardScaler(), LDA(n_components=2), LogisticRegression(max_iter=1000)), X_ir, y_ir)
    pca_ir_cv = cv_accuracy(make_pipeline(StandardScaler(), PCA(n_components=2, random_state=SEED), LogisticRegression(max_iter=1000)), X_ir, y_ir)
    print(f"B2 Iris 2-D -> LDA acc: {lda_cv[0]:.4f} | PCA acc: {pca_ir_cv[0]:.4f}")
    RESULTS["b2_iris_2d"] = {
        "lda_explained_ratio": lda_ir.explained_variance_ratio_.round(4).tolist(),
        "lda_accuracy": [round(lda_cv[0], 4), round(lda_cv[1], 4)],
        "pca_accuracy": [round(pca_ir_cv[0], 4), round(pca_ir_cv[1], 4)],
    }

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    iris_colors = [PALETTE["teal"], PALETTE["amber"], PALETTE["crimson"]]
    for ax, Z, title, xlab, ylab in (
        (axes[0], Z_ir_pca, f"PCA on Iris (Unsupervised) · 2-D Acc {pca_ir_cv[0]:.3f}", "PC 1", "PC 2"),
        (axes[1], Z_ir_lda, f"LDA on Iris (Supervised) · 2-D Acc {lda_cv[0]:.3f}", "LD 1", "LD 2"),
    ):
        for cls_idx, cls_name in enumerate(iris.target_names):
            mask = (y_ir == cls_idx)
            ax.scatter(Z[mask, 0], Z[mask, 1], color=iris_colors[cls_idx], label=cls_name.capitalize(), s=26, alpha=0.88)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel(xlab)
        ax.set_ylabel(ylab)
        ax.legend(title="Iris Species", fontsize=8, title_fontsize=8.5, loc="best")
    fig.suptitle(f"Part B2 · Unsupervised PCA vs. Supervised LDA (Iris) — {STUDENT_NAME} ({STUDENT_ID})", fontsize=11, y=0.99)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig5_pca_vs_lda.png"))

    # ── B3 & B4 · Nonlinear Manifold Learning (t-SNE, Isomap, and optional UMAP)
    Z_tsne = TSNE(n_components=2, perplexity=35, init="pca", random_state=SEED).fit_transform(X_dig_std)
    Z_isomap = Isomap(n_neighbors=12, n_components=2).fit_transform(X_dig_std)
    try:
        import umap
        Z_umap = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=SEED).fit_transform(X_dig_std)
    except ImportError:
        Z_umap = None
        print("B4 Note: umap-learn not installed; using Isomap alongside t-SNE & Autoencoder.")

    # ── B5 · Neural Autoencoder vs PCA at identical bottleneck sizes (2-D & 16-D)
    X_ae = MinMaxScaler().fit_transform(X_dig)
    X_tr, X_te, y_tr, y_te = train_test_split(X_ae, y_dig, test_size=0.20, random_state=SEED, stratify=y_dig)

    def fit_autoencoder(code_dim: int) -> Tuple[MLPRegressor, int]:
        layers = (64, 32, code_dim, 32, 64)
        bottleneck_layer_count = len(layers) // 2 + 1  # input -> 64 -> 32 -> code_dim (3 weight matrices)
        ae = MLPRegressor(
            hidden_layer_sizes=layers,
            activation="tanh",
            solver="adam",
            alpha=1e-4,
            max_iter=1000,
            random_state=SEED,
        ).fit(X_tr, X_tr)
        return ae, bottleneck_layer_count

    ae2, idx2 = fit_autoencoder(2)
    ae16, idx16 = fit_autoencoder(16)

    ae_mse = {
        2: float(np.mean((ae2.predict(X_te) - X_te) ** 2)),
        16: float(np.mean((ae16.predict(X_te) - X_te) ** 2)),
    }
    pca_models = {}
    pca_mse = {}
    for k in (2, 16):
        p = PCA(n_components=k, random_state=SEED).fit(X_tr)
        pca_models[k] = p
        pca_mse[k] = float(np.mean((p.inverse_transform(p.transform(X_te)) - X_te) ** 2))

    print("B5 Test Reconstruction MSE -> AE:", {k: round(v, 4) for k, v in ae_mse.items()},
          "| PCA:", {k: round(v, 4) for k, v in pca_mse.items()})
    RESULTS["b5_reconstruction_mse"] = {
        "AE_2": round(ae_mse[2], 4),
        "PCA_2": round(pca_mse[2], 4),
        "AE_16": round(ae_mse[16], 4),
        "PCA_16": round(pca_mse[16], 4),
    }

    Z_ae2 = encode_bottleneck(X_te, ae2, idx2)

    # ── B6 · Quantitative Comparison of All 2-D Embeddings
    def knn_10_acc(Z: np.ndarray, y: np.ndarray) -> float:
        return float(
            cross_val_score(
                KNeighborsClassifier(n_neighbors=10),
                Z,
                y,
                cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED),
            ).mean()
        )

    embeddings = {
        "PCA (2-D)": (Z_pca2, y_dig, X_dig_std),
        "Isomap (2-D)": (Z_isomap, y_dig, X_dig_std),
        "t-SNE (2-D)": (Z_tsne, y_dig, X_dig_std),
    }
    if Z_umap is not None:
        embeddings["UMAP (2-D)"] = (Z_umap, y_dig, X_dig_std)
    embeddings["Autoencoder (2-D)"] = (Z_ae2, y_te, X_te)

    emb_table = {}
    for label, (Z, y_ref, X_ref) in embeddings.items():
        trust = round(float(trustworthiness(X_ref, Z, n_neighbors=12)), 4)
        knn = round(knn_10_acc(Z, y_ref), 4)
        emb_table[label] = {"trustworthiness": trust, "knn_accuracy": knn}
        print(f"B6 {label:20s} -> Trustworthiness: {trust:.4f} | 10-NN Acc: {knn:.4f}")
    RESULTS["b6_embedding_quality"] = emb_table

    # Plot nonlinear & autoencoder 2-D embeddings
    panels = [("t-SNE (2-D)", Z_tsne, y_dig, "t-SNE"), ("Isomap (2-D)", Z_isomap, y_dig, "Isomap")]
    if Z_umap is not None:
        panels.append(("UMAP (2-D)", Z_umap, y_dig, "UMAP"))
    panels.append(("Autoencoder (2-D)", Z_ae2, y_te, "Code Unit"))

    fig, axes = plt.subplots(1, len(panels), figsize=(4.8 * len(panels), 4.6))
    for i, (key, Z, y_ref, ax_lbl) in enumerate(panels):
        m = emb_table[key]
        sc = plot_scatter(
            Z, y_ref,
            f"{key}\nTrust={m['trustworthiness']:.3f} · 10-NN={m['knn_accuracy']:.3f}",
            axes[i], cmap="tab10", axis_label=ax_lbl
        )
    plt.colorbar(sc, ax=axes[-1], label="Digit Class")
    fig.suptitle(f"Part B3–B6 · Nonlinear & Neural Embeddings on Digits — {STUDENT_NAME} ({STUDENT_ID})", fontsize=11, y=0.99)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig6_nonlinear_embeddings.png"))

    # Reconstruction gallery (10 distinct test digits: Original, PCA-2, AE-2, PCA-16, AE-16)
    n_show = 10
    rows_recon = [
        ("Original Digits (Test Sample)", X_te[:n_show]),
        (f"PCA-2 Reconstruction (MSE = {pca_mse[2]:.4f})", pca_models[2].inverse_transform(pca_models[2].transform(X_te[:n_show]))),
        (f"Autoencoder-2 Reconstruction (MSE = {ae_mse[2]:.4f})", ae2.predict(X_te[:n_show])),
        (f"PCA-16 Reconstruction (MSE = {pca_mse[16]:.4f})", pca_models[16].inverse_transform(pca_models[16].transform(X_te[:n_show]))),
        (f"Autoencoder-16 Reconstruction (MSE = {ae_mse[16]:.4f})", ae16.predict(X_te[:n_show])),
    ]
    fig, axes = plt.subplots(len(rows_recon), 1, figsize=(10.0, 5.8))
    for ax, (title, mat) in zip(axes, rows_recon):
        ax.imshow(np.hstack([np.clip(mat[i], 0, 1).reshape(8, 8) for i in range(n_show)]), cmap="gray_r")
        ax.set_title(title, fontsize=9.5)
        ax.axis("off")
        ax.grid(False)
    fig.suptitle(f"Part B5 · Bottleneck Reconstruction Quality (2-D vs. 16-D) — {STUDENT_NAME} ({STUDENT_ID})", fontsize=11, y=0.99)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig7_reconstruction.png"))

    # ── B7 · Independent Component Analysis (ICA) vs PCA Blind Source Separation
    rng = np.random.RandomState(SEED)
    t = np.linspace(0, 10, 2200)
    s1 = np.cos(3.0 * t + 0.6 * np.sin(2.0 * t))                 # Frequency-modulated cosine
    s2 = 2.0 * np.abs(2.0 * ((t * 1.1) % 1.0) - 1.0) - 1.0      # Triangle wave
    s3 = np.sign(np.cos(4.5 * t))                               # Square-cosine wave
    S_true = np.c_[s1, s2, s3] + 0.04 * rng.normal(size=(len(t), 3))

    mixing_A = np.array([[1.2, 0.7, 1.0], [0.6, 1.8, 0.9], [1.4, 0.9, 1.7]])
    X_mix = S_true @ mixing_A.T

    S_ica = FastICA(n_components=3, random_state=SEED, whiten="unit-variance").fit_transform(X_mix)
    S_pca = PCA(n_components=3, random_state=SEED).fit_transform(X_mix)

    def best_source_corr(est: np.ndarray, true: np.ndarray) -> List[float]:
        corr_block = np.abs(np.corrcoef(true.T, est.T)[:3, 3:])
        return corr_block.max(axis=1).round(4).tolist()

    ica_corr = best_source_corr(S_ica, S_true)
    pca_corr = best_source_corr(S_pca, S_true)
    print(f"B7 ICA |corr| per source: {ica_corr} | PCA |corr|: {pca_corr}")
    RESULTS["b7_ica_correlation"] = {"ICA": ica_corr, "PCA": pca_corr}

    fig, axes = plt.subplots(4, 1, figsize=(11.0, 8.0), sharex=True)
    panels_ica = [
        (S_true, "True Independent Sources (FM Chirp, Triangle, Square-Cosine)"),
        (X_mix, "Observed Linear Mixtures (3 Sensors)"),
        (S_ica, f"FastICA Recovered Sources (|r| = {min(ica_corr):.3f}–{max(ica_corr):.3f})"),
        (S_pca, f"PCA Components — Still Mixed (|r| = {min(pca_corr):.3f}–{max(pca_corr):.3f})"),
    ]
    colors_ica = [PALETTE["teal"], PALETTE["amber"], PALETTE["crimson"]]
    for ax, (signal, title) in zip(axes, panels_ica):
        for ch in range(3):
            ax.plot(t[:550], signal[:550, ch], lw=1.0, color=colors_ica[ch], alpha=0.88, label=f"Ch {ch+1}")
        ax.set_title(title, fontsize=9.8)
        ax.grid(True, alpha=0.2)
        ax.legend(loc="upper right", ncol=3, fontsize=7.5)
    axes[-1].set_xlabel("Time (s)")
    fig.suptitle(f"Part B7 · Blind Source Separation: FastICA vs. PCA — {STUDENT_NAME} ({STUDENT_ID})", fontsize=11, y=0.99)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig8_ica.png"))


def main() -> None:
    print("=" * 72)
    print(f"Dimensionality Reduction Assignment · {STUDENT_NAME} (ID: {STUDENT_ID})")
    print(f"{INSTITUTION} · {COURSE} · SEED={SEED}")
    print("=" * 72)
    run_part_a_feature_selection()
    run_part_b_feature_extraction()
    with open("results.json", "w", encoding="utf-8") as fh:
        json.dump(RESULTS, fh, indent=2, default=str)
    print("\nCompleted successfully! Saved ./figures/ and results.json.")
    if matplotlib.get_backend().lower() != "agg":
        print("Displaying generated figures on screen...")
        plt.show()
    plt.close("all")


if __name__ == "__main__":
    main()
