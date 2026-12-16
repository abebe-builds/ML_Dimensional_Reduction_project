<div align="center">

# Dimensionality Reduction — Feature Selection & Feature Extraction

**Fundamentals of Machine Learning · Chapter 4 Assignment**  
**Kombolcha Institute of Technology (KIoT)**

[![Author](https://img.shields.io/badge/Author-Abebe%20Getachew-0F766E?style=for-the-badge)](https://github.com/)
[![Student ID](https://img.shields.io/badge/Student%20ID-0044%2F16-0369A1?style=for-the-badge)](https://github.com/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-334155?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-Leak--Free%20Pipelines-D97706?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)

*A leak-free, reproducible benchmark comparing filter, wrapper, embedded, linear, manifold, neural autoencoder, and blind source separation methods.*

</div>

---

## Student & Project Profile

| Field | Details |
| :--- | :--- |
| **Student Name** | **Abebe Getachew** |
| **Student ID** | **0044/16** |
| **Institution** | **Kombolcha Institute of Technology (KIoT)** |
| **Course / Topic** | **Fundamentals of Machine Learning · Chapter 4 (Dimensionality Reduction)** |
| **Reproducibility Seed** | `SEED = 4416` *(derived from Student ID `0044/16`)* |
| **Validation Protocol** | `RepeatedStratifiedKFold(n_splits=5, n_repeats=2)` inside scikit-learn `Pipeline`s |

---

## Why This Implementation Stands Out

1. **Strict Zero-Leakage Evaluation**: Every scaler (`MinMaxScaler`, `StandardScaler`), feature selector (including a custom scikit-learn `CorrelationFilter` transformer), and projection (`PCA`, `LDA`) is encapsulated inside a `sklearn.pipeline.Pipeline` so transformations are fitted **only on training folds** during cross-validation.
2. **Statistically Stable Benchmarks**: All classification accuracy scores use **10 stratified folds** (`5 splits × 2 repeats`, `SEED = 4416`) reporting both mean accuracy and standard deviation (`mean ± std`).
3. **Comprehensive Coverage Across All Chapter 4 Methods**:
   - **Part A (Feature Selection)** benchmarks **9 pipelines** side by side (Baseline, Variance Threshold, Correlation Filter, ANOVA, Chi-Square, Mutual Information, RFE Wrapper, L1-Logistic Embedded, and Random Forest Importance) plus a 10-point `k = 1..30` sensitivity curve.
   - **Part B (Feature Extraction)** combines **linear** (`PCA`, `LDA`), **manifold** (`Isomap`, `t-SNE`, and `UMAP` when installed), **neural** (`MLPRegressor` Autoencoder with 2-D and 16-D bottlenecks), and **independent component analysis** (`FastICA` blind source separation).
4. **Quantitative & Visual Verification**: Embeddings are evaluated numerically with **Trustworthiness** (`n_neighbors=12`) and **10-NN Cross-Validated Accuracy**, while bottlenecks are compared via **out-of-sample reconstruction MSE** and visual digit galleries.
5. **Automated Artifacts**: Running `dimensionality_reduction.py` regenerates all 8 publication-style figures in [`figures/`](figures/) and exports all metrics to [`results.json`](results.json).

---

## Datasets Used

| Assignment Section | Dataset | Dimensions | Classes | Purpose |
| :--- | :--- | :---: | :---: | :--- |
| **Part A (A1–A6)** | **Breast Cancer Wisconsin** (`load_breast_cancer`) | `569 × 30` | 2 (Malignant / Benign) | Feature selection under strong geometric multicollinearity |
| **Part B1, B3–B6** | **Handwritten Digits** (`load_digits`) | `1797 × 64` (`8×8` px) | 10 (`0–9`) | PCA variance curve, manifold embeddings, & autoencoder reconstruction |
| **Part B2** | **Iris** (`load_iris`) | `150 × 4` | 3 (Setosa / Versicolor / Virginica) | Unsupervised PCA vs. Supervised LDA 2-D projection |
| **Part B7** | **Custom Synthetic Mixture** (`SEED = 4416`) | `2200 × 3` | — | Blind source separation of FM chirp, triangle, & square-cosine waves |

---

## Part A — Feature Selection (`Breast Cancer Wisconsin`)

### A1 & A2 · Variance Thresholding and Redundancy Filtering

- **A1 (Variance Threshold `0.02` on MinMax 0–1 scaled features)**: Eliminates **15 low-variance features** (e.g., `concavity error` = `0.0058`, `area error` = `0.0072`, `fractal dimension error` = `0.0084`) while retaining **15 high-spread features** led by `worst concave points` (`0.0510`), `mean concave points` (`0.0372`), and `mean concavity` (`0.0349`).
- **A2 (Correlation Filter `|r| > 0.90`)**: Identifies strong geometric multicollinearity (`mean radius & mean perimeter` = `0.998`, `worst radius & worst perimeter` = `0.994`, `mean radius & mean area` = `0.987`) and drops **10 redundant features**, leaving **20 non-redundant features**.

![Part A1-A2 Variance and Correlation](figures/fig1_variance_correlation.png)

### A3, A4 & A5 · Filter, Wrapper, and Embedded Consensus

| Method Category | Approach | Key Findings on Breast Cancer (`30` Features) |
| :--- | :--- | :--- |
| **A3 · Univariate Filters** | ANOVA F-test, $\chi^2$, Mutual Info (`top-8`) | **5 features** appear in the top-8 of *all three* tests: `mean concave points`, `worst radius`, `worst perimeter`, `worst area`, `worst concave points` |
| **A4 · Wrapper** | RFE with Logistic Regression (`top-8`) | Selects `mean concave points`, `radius error`, `area error`, `worst radius`, `worst texture`, `worst perimeter`, `worst area`, `worst concave points` |
| **A5 · Embedded (L1)** | L1-penalized Logistic Regression (`C=0.15`) | Shrinks **21 coefficients** strictly to zero, retaining **9 sparse predictors** |
| **A5 · Embedded (Tree)** | Random Forest Gini Importance | Top-5 predictors: `worst area` (`0.1246`), `worst radius` (`0.1204`), `mean concave points` (`0.1103`), `worst concave points` (`0.1099`), `worst perimeter` (`0.1062`) |

![Part A3 and A5 Feature Rankings](figures/fig2_feature_scores.png)

### A6 · Leak-Free Cross-Validation Benchmark & Accuracy vs. $k$

All 9 feature-selection pipelines were evaluated inside `RepeatedStratifiedKFold(5, 2)` using a `RandomForestClassifier(n_estimators=80)`:

| Pipeline | Features Retained | Leak-Free CV Accuracy (`mean ± std`) |
| :--- | :---: | :---: |
| **All features (Baseline)** | 30 | **`0.9622 ± 0.0204`** |
| **Variance threshold (`0.02`)** | 15 | **`0.9613 ± 0.0163`** *(50% fewer features, lowest fold variance)* |
| **L1-Logistic selector** | ~9 | `0.9604 ± 0.0230` |
| **RFE (LogReg) top-8** | 8 | `0.9569 ± 0.0217` |
| **Correlation filter (`0.90`)** | 20 | `0.9543 ± 0.0171` |
| **Mutual-info top-8** | 8 | `0.9517 ± 0.0220` |
| **ANOVA top-8** | 8 | `0.9508 ± 0.0209` |
| **RF-importance top-8** | 8 | `0.9508 ± 0.0220` |
| **Chi-square top-8** | 8 | `0.9455 ± 0.0232` |

> **Takeaway**: Dropping half the features via variance thresholding (`15` kept) preserves baseline accuracy (`0.9613` vs `0.9622`) while reducing cross-validation standard deviation from `0.0204` to `0.0163`. On the $k$-curve, accuracy climbs sharply from `0.8743` ($k=1$) to `0.9508` ($k=8$) and reaches near-baseline plateau (`0.9613`) by $k=20$.

![Part A6 Leak-Free Comparison](figures/fig3_selection_comparison.png)

---

## Part B — Feature Extraction (`Digits`, `Iris`, & `Synthetic Signals`)

### B1 · Principal Component Analysis (PCA) on Handwritten Digits (`64` Pixels)

- **Variance Retained**: **31**, **40**, and **54** principal components explain **90%**, **95%**, and **99%** of total variance respectively.
- **Leak-Free Classification Accuracy (`StandardScaler -> PCA -> LogisticRegression`)**:
  - `k = 2`: `0.5437 ± 0.0171`
  - `k = 10`: `0.8865 ± 0.0232`
  - `k = 16`: `0.9407 ± 0.0122`
  - `k = 31` (90% var): `0.9594 ± 0.0087`
  - `k = 40` (95% var): **`0.9647 ± 0.0092`** *(37.5% compression with ~0.5% accuracy gap)*
  - `k = 64` (all pixels): `0.9702 ± 0.0101`

![Part B1 PCA on Digits](figures/fig4_pca.png)

### B2 · Unsupervised PCA vs. Supervised LDA (`Iris`, 3 Classes)

Because `Iris` has $C = 3$ classes, Linear Discriminant Analysis produces up to $C - 1 = 2$ axes (`LD1` captures `99.12%` of class discriminability, `LD2` captures `0.88%`). Unlike PCA (which maximizes global variance without labels), LDA maximizes the ratio of between-class to within-class scatter:

| 2-D Projection Method | Uses Class Labels? | Leak-Free 2-D CV Accuracy |
| :--- | :---: | :---: |
| **PCA (2-D)** | No (Unsupervised) | `0.9167 ± 0.0543` |
| **LDA (2-D)** | Yes (Supervised) | **`0.9800 ± 0.0221`** *(+6.33% gain)* |

![Part B2 PCA vs LDA on Iris](figures/fig5_pca_vs_lda.png)

### B3–B6 · Linear vs. Manifold vs. Autoencoder Embeddings (Quantitative Evaluation)

Evaluating all 2-D Digits embeddings quantitatively using **Trustworthiness** ($n_{\text{neighbors}}=12$) and **5-fold 10-NN Accuracy**:

| 2-D Embedding Method | Type | Trustworthiness | 10-NN Accuracy |
| :--- | :--- | :---: | :---: |
| **t-SNE (2-D)** | Nonlinear local neighborhood | **`0.9839`** | **`0.9700`** |
| **Isomap (2-D)** | Nonlinear geodesic manifold | `0.8784` | `0.8002` |
| **PCA (2-D)** | Linear global projection | `0.8168` | `0.5615` |
| **Autoencoder (2-D)** | Neural `tanh` bottleneck `(64-32-2-32-64)` | `0.8122` | `0.5806` |

*(If `umap-learn` is installed, the script automatically adds UMAP as a panel and row in the benchmark.)*

![Part B3-B6 Nonlinear Embeddings](figures/fig6_nonlinear_embeddings.png)

### B5 · Bottleneck Reconstruction Comparison (2-D vs. 16-D)

| Bottleneck Dimension | PCA Test MSE | Autoencoder Test MSE | Visual Interpretation |
| :---: | :---: | :---: | :--- |
| **2-D Bottleneck** | `0.0529` | `0.0542` | Severe compression blurs digit identities into blurry prototypes |
| **16-D Bottleneck** | **`0.0117`** | `0.0164` | Crisp, readable digits with strong stroke preservation |

> **Insight**: Under $L_2$ reconstruction loss on compact $8\times8$ digit images, linear PCA is theoretically optimal for the 2-D/16-D linear subspace, whereas the `tanh` MLP autoencoder offers slightly better local class clustering (`0.5806` vs `0.5615` 10-NN accuracy at 2-D).

![Part B5 Reconstruction Quality](figures/fig7_reconstruction.png)

### B7 · Blind Source Separation: FastICA vs. PCA

Three statistically independent non-Gaussian signals — a **frequency-modulated cosine chirp**, a **triangle wave**, and a **square-cosine wave** — were linearly mixed through a $3 \times 3$ sensor matrix:

| Method | Per-Source Absolute Correlation $\|r\|$ with Ground Truth | Outcome |
| :--- | :---: | :--- |
| **FastICA** | **`[0.9943, 0.9867, 1.0000]`** | Recovers all 3 independent waveforms cleanly |
| **PCA** | `[0.8139, 0.9013, 0.7728]` | Orthogonalizes variance, but waveforms remain mixed |

![Part B7 ICA vs PCA](figures/fig8_ica.png)

---

## Project Structure

```text
Dimensional_Reduction_project/
├── dimensionality_reduction.py   # End-to-end leak-free Chapter 4 pipeline (Abebe Getachew, 0044/16)
├── requirements.txt              # Python dependencies
├── results.json                  # Automatically exported metrics & student metadata
├── README.md                     # Project documentation & results walkthrough
└── figures/
    ├── fig1_variance_correlation.png
    ├── fig2_feature_scores.png
    ├── fig3_selection_comparison.png
    ├── fig4_pca.png
    ├── fig5_pca_vs_lda.png
    ├── fig6_nonlinear_embeddings.png
    ├── fig7_reconstruction.png
    └── fig8_ica.png
```

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the complete pipeline (regenerates ./figures/ and results.json)
python dimensionality_reduction.py
```

---

<div align="center">

Submitted by **Abebe Getachew** (`ID: 0044/16`) · **Kombolcha Institute of Technology**  
*Fundamentals of Machine Learning — Chapter 4: Dimensionality Reduction*

</div>
