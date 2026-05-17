#  Diabetes Patient Classification
### Random Forest vs Neural Network — R

##  Overview

This project builds and compares two machine learning classifiers — a **Random Forest** and a **Neural Network** — to predict whether a patient is diabetic based on routine clinical measurements. The models were trained on a 2,000-row dataset and validated on an independent external dataset of 768 records (Pima Indians Diabetes Dataset).

The project covers the full data science pipeline: data cleaning, missing value imputation, class imbalance handling, hyperparameter tuning, model evaluation, and external validation.

---

##  Project Structure

```
├── diabetes_classification.R   # Full R script (RF + NN + plots)
├── diabetes.csv                # Primary training dataset (2,000 rows)
├── diabetes_dataset.csv        # External validation dataset (768 rows)
└── README.md
```

---

## 📊 Datasets

| Dataset | Source | Rows | Purpose |
|---------|--------|------|---------|
| Primary Dataset | [Kaggle](https://www.kaggle.com/datasets/johndasilva/diabetes) | 2,000 | Training & internal testing |
| Pima Indians Diabetes Dataset | Kaggle | 768 | External validation |

Both datasets share the same 9 variables:

| Variable                  | Description                          |
|---------------------------|--------------------------------------|
| `Pregnancies`             | Number of times pregnant             |
| `Glucose`                 | Plasma glucose concentration (mg/dL) |
| `BloodPressure`           | Diastolic blood pressure (mm Hg)     |
| `SkinThickness`           | Triceps skinfold thickness (mm)      |
| `Insulin`                 | 2-hour serum insulin (mu U/ml)       |
| `BMI`                     | Body mass index                      |
| `DiabetesPedigreeFunction`| Genetic risk score                   |
| `Age`                     | Age of patient (years)               |
| `Outcome`                 | 0 = Non-diabetic, 1 = Diabetic       |

>  **Note:** Both datasets consist exclusively of female patients of Pima Indian heritage. Results may not generalize to other populations.

---

##  Requirements

Install the following R packages before running:

```r
install.packages(c("caret", "randomForest", "dplyr", "ROSE", 
                   "pROC", "corrplot", "ggplot2", "neuralnet"))
```

---

##  Data Preparation

- **Zero values** in `Glucose`, `BMI`, `BloodPressure`, `SkinThickness`, and `Insulin` are biologically impossible and were replaced with `NA` then imputed using the **column median**
- `DiabetesPedigreeFunction` was left untouched as zero is a valid value
- **70/30 stratified split** using `createDataPartition()` with `set.seed(42)`
- **Class imbalance** (~65% non-diabetic / 35% diabetic) handled via `classwt = c("0"=1, "1"=2)` in the Random Forest
- Features **normalized to [0,1]** for the Neural Network using min-max scaling

---

##  Random Forest

```r
model <- randomForest(Outcome ~ ., data = train,
                      classwt   = c("0"=1, "1"=2),
                      mtry      = 3,
                      ntree     = 400,
                      proximity = TRUE)
```

**Tuning steps:**
- `mtry = 3` — found using `tuneRF()` minimizing OOB error
- `ntree = 400` — error stabilized at ~300 trees (inspected via `plot(model)`)
- `classwt` — weight of 2 for diabetic class to reduce false negatives

---

##  Neural Network

```r
model_nn <- neuralnet(
  Outcome ~ Pregnancies + Glucose + BloodPressure + SkinThickness +
            Insulin + BMI + DiabetesPedigreeFunction + Age,
  data          = train_nn,
  hidden        = c(16, 8, 4),
  linear.output = FALSE,
  act.fct       = "logistic",
  threshold     = 0.01,
  stepmax       = 1e5
)
```

**Architecture:** 8 inputs → 16 → 8 → 4 → 1 output  
**Activation:** Logistic (sigmoid)  
**Note:** Features must be normalized before training

---

##  Results

### Internal Validation (30% holdout)

| Metric      | Random Forest | Neural Network |
|-------------|--------------|-----------------|
| Accuracy    | **94.99%**   | 91.15%          |
| Sensitivity | **97.97%**   | 92.13%          |
| Specificity | **89.27%**   | 89.27%          |
| Kappa       | **0.887**    | 0.806           |
| AUC         | **0.9362**   | 0.8972          |

### External Validation — Pima Indians Dataset (Random Forest only)

| Metric | Value |
|--------|-------|
| Accuracy | **96.74%** |
| Sensitivity | 98.80% |
| Specificity | 92.91% |
| Kappa | 0.9275 |

> The Random Forest outperforms the Neural Network across all metrics, consistent with the known advantage of ensemble methods on small structured tabular datasets.

---

## Visualizations

The script generates the following plots:

-  **RF Error vs Trees** — shows error stabilization across 400 trees
-  **Neural Network Diagram** — full network architecture with weights
-  **Variable Importance** — Mean Decrease Gini for all features
-  **ROC Curve** — RF vs Neural Network comparison
-  **Correlation Heatmap** — feature correlations
-  **Glucose Distribution** — by diabetic vs non-diabetic outcome

---

##  Key Findings

- **Glucose** is by far the most important predictor, followed by **BMI** and **Age**
- The Random Forest generalizes well to external data (93% → 96.7%), confirming no overfitting
- Neural Networks underperform on this dataset due to limited training size (~1,400 rows after split)
- Specificity (catching diabetic patients) is the most clinically important metric — missing a diabetic patient is more dangerous than a false alarm

---

##  Limitations

- Both datasets are limited to **female patients of Pima Indian heritage** — models may not generalize to other populations or male patients
- Key clinical markers like **HbA1c** are absent from the dataset
- The Neural Network results vary across runs without a fixed seed due to random weight initialization
- Dataset size (~2,000 rows) limits the Neural Network's ability to reach its full potential

---
