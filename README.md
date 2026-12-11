# customer-churn-prediction-ml
End-to-end customer churn prediction pipeline in Python using Pandas, Seaborn, and Random Forest.
# Telecom Customer Churn Prediction (ML Pipeline)

An end-to-end exploratory data analysis, preprocessing, and Random Forest classification pipeline built on a 100,000-customer telecom dataset (100 features) to predict customer churn and identify the primary behavioral drivers behind cancellations.

## Pipeline Overview
1. **Data Integration & EDA:** Merged `Client.csv` and `Record.csv` on `Customer_ID` (`100,000 × 100`, ~49.6% churn rate) and visualized churn balance, monthly revenue distributions, feature correlations, and average monthly revenue (ARPU) across churned vs. retained customers.
2. **Data Cleaning & Feature Engineering:**
   - Dropped 6 high-missingness demographic columns (`numbcars`, `dwllsize`, `HHstatin`, `ownrent`, `dwlltype`, `lor`).
   - Imputed remaining numeric features using column medians and categorical features with an `'Unknown'` category (`0` missing values across `94` features).
   - Applied one-hot encoding (`drop_first=True`), expanding the feature matrix to `200` model inputs (`202` total columns including `churn` and `Customer_ID`).
3. **Stratified Splitting:** Partitioned data into **60% training / 20% validation / 20% test** sets using stratified sampling (`random_state=42`).
4. **Modeling & Interpretability:** Trained a `RandomForestClassifier` (`n_estimators=100`, `max_depth=10`), evaluated generalization across validation and held-out test splits, and ranked the top 10 churn drivers via tree-based feature importance.

## Validation Results (Random Forest)

| Metric | Score |
|---|---|
| **Accuracy** | 61.63% |
| **Precision** | 60.75% |
| **Recall** | 63.78% |
| **F1 Score** | 62.23% |

## Repository Structure
```text
├── customer_churn_prediction.ipynb   # Full EDA, preprocessing, training & evaluation notebook
├── requirements.txt                  # Python dependencies
└── README.md
```

## How to Run Locally
1. Clone the repository:
   ```bash
   git clone [https://github.com/abdelrahman-salloum/customer-churn-prediction-ml.git](https://github.com/abdelrahman-salloum/customer-churn-prediction-ml.git)
   cd customer-churn-prediction-ml
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Place `Client.csv` and `Record.csv` in the project root directory.
4. Launch Jupyter Notebook and open `customer_churn_prediction.ipynb`:
   ```bash
   jupyter notebook customer_churn_prediction.ipynb
   ```

## Planned Improvements
- Wrap median/categorical imputation and encoding inside a `scikit-learn` `Pipeline` fitted strictly on the training split to eliminate any preprocessing leakage.
- Benchmark gradient-boosted trees (XGBoost / LightGBM) with hyperparameter tuning and ROC-AUC / Precision-Recall curve analysis.
