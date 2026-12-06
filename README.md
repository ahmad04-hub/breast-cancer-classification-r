# Breast Cancer Diagnosis Classification in R

Classifying tumors as **benign** or **malignant** from the Breast Cancer Wisconsin (Diagnostic) dataset, using **Logistic Regression** and **K-Nearest Neighbors (KNN)** in R. The project covers the full workflow: data cleaning, exploratory analysis, correlation analysis, train/test split, feature scaling, model training and evaluation.

*Course project for Data Analysis with R, Bahçeşehir University. Team: Ahmad Saeedy and Kerim Elmalı.*

## Results

Both models reach **96.49% test accuracy** (171 test cases). Logistic Regression is preferred because it misses fewer malignant cases (higher recall), which matters most in a diagnostic setting where a false negative is the costliest error.

| Model | Accuracy | Precision | Recall | F1 score | FN (missed malignant) |
|---|---|---|---|---|---|
| Logistic Regression | 96.49% | 93.33% | **96.55%** | **94.92%** | **2** |
| KNN (k = 3) | 96.49% | 96.43% | 93.10% | 94.74% | 4 |

*Malignant is the positive class.*

![Model comparison](outputs/plot_model_accuracy_comparison.png)

## Dataset

- **Breast Cancer Wisconsin (Diagnostic)**, from the UCI Machine Learning Repository (Wolberg, Street & Mangasarian, 1995), licensed CC BY 4.0
- 569 cases: 357 benign (62.7%), 212 malignant (37.3%); no missing values
- 30 numeric features computed from digitized images of fine needle aspirates (radius, texture, area, concavity, etc., as mean, error and worst values)

## Method

1. **Cleaning:** drop the ID column, encode the diagnosis as a factor and a binary target, check for missing values
2. **Exploratory analysis:** class balance, feature distributions by diagnosis, scatter plots and a correlation heatmap
3. **Split:** 70% training / 30% test, with a fixed random seed (`set.seed(2026)`) for reproducibility
4. **Features:** 12 predictors (mean radius, texture, perimeter, area, smoothness, compactness, concavity, concave points; worst radius, texture, area, concave points)
5. **Logistic Regression:** `glm(family = binomial)`, threshold 0.5
6. **KNN:** features standardized with training-set means and standard deviations (no test-set information leaks into scaling); k searched over odd values 3–25
7. **Evaluation:** accuracy, precision, recall, F1 score and confusion matrices

| Correlation heatmap | KNN tuning |
|---|---|
| ![Correlation heatmap](outputs/plot_correlation_heatmap.png) | ![KNN tuning](outputs/plot_knn_tuning.png) |

| Mean radius by diagnosis | Radius vs. texture |
|---|---|
| ![Mean radius histogram](outputs/plot_mean_radius_histogram.png) | ![Radius vs texture](outputs/plot_radius_texture_scatter.png) |

## Run it

Requires R (4.x). The script installs any missing packages (`ggplot2`, `dplyr`, `tidyr`, `class`) and writes all tables and plots to `outputs/`.

```bash
git clone https://github.com/ahmad04-hub/breast-cancer-classification-r.git
cd breast-cancer-classification-r
Rscript breast_cancer_classification.R
```

## Project structure

```
├── breast_cancer_classification.R   # full analysis pipeline
├── data/
│   └── breast_cancer_wisconsin_diagnostic.csv
└── outputs/                         # generated tables (.csv) and plots (.png)
```

## Limitations and next steps

- The value of k was chosen by test-set accuracy, which makes the KNN test score slightly optimistic. A cleaner approach would select k with cross-validation on the training set only.
- Results come from a single 70/30 split; repeated or k-fold cross-validation would give more stable estimates.
- Possible extensions: threshold tuning to minimize false negatives, ROC/AUC analysis, and comparing tree-based models.

## Author

**Ahmad Saeedy** · [LinkedIn](https://www.linkedin.com/in/ahmad-saeedy) · [GitHub](https://github.com/ahmad04-hub)
