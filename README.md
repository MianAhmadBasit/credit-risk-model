# Credit Risk Modelling with a Streamlit App

**MAB ML Course project.** This project predicts whether a loan customer will **default** (fail to repay). It also turns that prediction into a **credit score (300–900)** and a **rating** (Poor / Average / Good / Excellent).

The project has two parts:

1. **Model building** (`credit_risk_model.ipynb`): load the data, clean it, explore it, create features, train models, evaluate them and save the best one.
2. **Web app** (`app/`): a Streamlit page where a loan officer types in a customer's details and gets the default probability, credit score and rating.

---

## 1. Project folder structure

```
Project2_StreamlitApp_Resources/
│
├── dataset/                      ← raw data (input to the notebook)
│   ├── customers.csv             ← who the customer is
│   ├── loans.csv                 ← the loan they took + "default" target
│   └── bureau_data.csv           ← their credit history from the credit bureau
│
├── credit_risk_model.ipynb       ← the full ML workflow (train + evaluate + save)
│
├── artifacts/
│   └── model_data.joblib         ← saved model, written by the notebook
│
├── app/                          ← the Streamlit web application
│   ├── main.py                   ← the user interface (inputs, button, results)
│   ├── prediction_helper.py      ← loads the model and does the prediction
│   └── artifacts/
│       └── model_data.joblib     ← copy of the saved model that the app uses
│
├── .gitignore                    ← files Git should NOT upload (.venv, cache, zip)
└── README.md                     ← this file
```

### What each folder is for: what, why and where

| Folder / file | What it is | Why we need it | Where it is used |
|---|---|---|---|
| `dataset/` | Three CSV files with 50,000 rows each, joined on `cust_id` | The model learns from this historical data | Read in the first cells of the notebook (`pd.read_csv`) |
| `credit_risk_model.ipynb` | Jupyter notebook | Every step of the ML pipeline is here, with explanations and charts | Run it in Jupyter or VS Code to retrain the model |
| `artifacts/model_data.joblib` | The trained model saved to disk | We train once and reuse the model many times, instead of retraining for every prediction | Written by the last cell of the notebook (`dump(...)`) |
| `app/` | The Streamlit application | Lets people who don't code use the model in a browser | Run it with `streamlit run main.py` |
| `app/main.py` | The screen layout | Collects the inputs and shows the results | The file Streamlit starts from |
| `app/prediction_helper.py` | The prediction logic | Keeps the ML code separate from the UI code, which makes both easier to read and test | Imported by `main.py` (`from prediction_helper import predict`) |
| `app/artifacts/model_data.joblib` | The same model file, placed inside `app/` | The app folder can then run or be deployed on its own | Loaded by `prediction_helper.py` |
| `.venv/` (not on GitHub) | The Python virtual environment | Keeps this project's libraries separate from the rest of your computer | Created on your own machine (see setup below) |

> **Note:** After you retrain the model in the notebook, copy `artifacts/model_data.joblib` into `app/artifacts/`. Otherwise the app keeps using the old model.

---

## 2. The dataset: what the columns mean

**`customers.csv`:** personal and financial details
`cust_id, age, gender, marital_status, employment_status, income, number_of_dependants, residence_type, years_at_current_address, city, state, zipcode`

**`loans.csv`:** the loan details and the **target**
`loan_id, cust_id, loan_purpose, loan_type, sanction_amount, loan_amount, processing_fee, gst, net_disbursement, loan_tenure_months, principal_outstanding, bank_balance_at_application, disbursal_date, installment_start_dt, default`

**`bureau_data.csv`:** credit history from the credit bureau
`cust_id, number_of_open_accounts, number_of_closed_accounts, total_loan_months, delinquent_months, total_dpd, enquiry_count, credit_utilization_ratio`

**Target column: `default`**. A value of 1 means the customer defaulted and 0 means they repaid.
The data is **imbalanced**: 45,703 non-defaults against only 4,297 defaults (about 8.6%).

---

## 3. Notebook walkthrough: step by step

| Step | What we do | Why we do it |
|---|---|---|
| **1. Load and merge** | Read the 3 CSVs and join them on `cust_id` | The model needs all the information about a customer in one row |
| **2. Train/test split** (75/25, `stratify=y`) | Split the data **before** exploring it | Prevents **data leakage**: the test set must stay "unseen", like future customers. `stratify` keeps the same default % in both sets |
| **3. Data cleaning** | Fill missing `residence_type` with the **mode**, check for duplicates, remove rows where `processing_fee` is more than 3% of `loan_amount`, fix the typo `Personaal` → `Personal` | Bad data gives a bad model. Business rules (fee ≤ 3%, GST ≤ 20%, net disbursement ≤ loan amount) catch impossible values |
| **4. EDA** (Exploratory Data Analysis) | Box plots and **KDE plots** of each column, split by `default` | Shows which columns separate defaulters from non-defaulters. For example, younger people and long loan tenures carry more risk |
| **5. Feature engineering** | Create 3 new features (see below) | Ratios often predict better than raw numbers |
| **6. Feature selection** | Drop ID columns, the columns the business asked us to remove, high-**VIF** columns, and columns with **IV < 0.02** | Fewer, stronger features give a simpler, more stable and more explainable model |
| **7. Scaling and encoding** | `MinMaxScaler` (0–1) on numeric columns, `pd.get_dummies` (one-hot) on categories | Models need numbers on similar scales; text categories must become 0/1 columns |
| **8. Model training** | 4 attempts (see below) | To find the best model and the best way to handle the imbalance |
| **9. Evaluation** | Classification report, ROC/AUC, Gini, KS statistic, decile rank ordering | Banks need more than accuracy (see below) |
| **10. Save** | `joblib.dump` the model, scaler, feature list and the columns to scale | The app must apply **exactly the same** steps to new data |

### Engineered features

| Feature | Formula | Meaning |
|---|---|---|
| `loan_to_income` | `loan_amount / income` | How big the loan is compared with income. Higher means riskier |
| `delinquency_ratio` | `delinquent_months × 100 / total_loan_months` | The % of loan months in which the customer paid late |
| `avg_dpd_per_delinquency` | `total_dpd / delinquent_months` (0 if never late) | On average, how many **days** late each late payment was |

### Final 10 features the model uses

`age, residence_type, loan_purpose, loan_type, loan_tenure_months, number_of_open_accounts, credit_utilization_ratio, loan_to_income, delinquency_ratio, avg_dpd_per_delinquency`

These are the same inputs the Streamlit app asks for.

### Training attempts

| Attempt | Model(s) | How the imbalance was handled | Tuning |
|---|---|---|---|
| 1 | Logistic Regression, Random Forest, XGBoost | None | RandomizedSearchCV |
| 2 | Logistic Regression, XGBoost | Random **Under**-Sampling | — |
| 3 | **Logistic Regression** ✅ | **SMOTE-Tomek** (creates synthetic defaulters and removes borderline noise) | **Optuna** |
| 4 | XGBoost | SMOTE-Tomek | Optuna |

**Why we chose Logistic Regression:** it performed almost as well as XGBoost and is far easier to **explain**. Banks and regulators need to know *why* a loan was rejected, and each coefficient shows how much a feature pushes the risk up or down.

**Final results on the test set:** recall for defaulters **0.94**, **AUC 0.98**, **Gini 0.97**. The top 2 deciles capture almost all of the defaulters.

---

## 4. Key words (KWs) used in this project

| Key word | Simple meaning | Where it is used |
|---|---|---|
| **Default** | The customer did not repay the loan | The target column `default` |
| **Credit risk** | The chance that a borrower defaults | The whole project |
| **DPD** (Days Past Due) | How many days late a payment is | `total_dpd`, `avg_dpd_per_delinquency` |
| **Delinquency** | A missed or late payment | `delinquent_months`, `delinquency_ratio` |
| **Credit utilization ratio** | % of the available credit limit that is being used | Bureau data and an app input |
| **Secured / unsecured loan** | Backed by collateral (house, car) / not backed | `loan_type` |
| **Sanction amount** | The amount the bank approved | `loans.csv` (dropped because of high VIF) |
| **Net disbursement** | The money actually paid out after fees and GST | `loans.csv` (dropped) |
| **Data leakage** | Test data influencing training, which makes results look better than they really are | The reason we split before EDA |
| **Stratify** | Keep the same class ratio in train and test | `train_test_split(..., stratify=y)` |
| **Mode imputation** | Fill missing values with the most frequent value | `residence_type` |
| **Outlier** | An extreme or impossible value | The processing-fee rule |
| **KDE plot** | A smooth histogram used to compare distributions | EDA section |
| **Feature engineering** | Creating new, more useful columns | LTI, delinquency ratio, average DPD |
| **VIF** (Variance Inflation Factor) | Measures **multicollinearity**, i.e. columns that repeat each other. VIF > 5–10 is a problem | Feature selection |
| **WOE / IV** (Weight of Evidence / Information Value) | Standard credit-industry measures of how well a feature separates good customers from bad ones. IV < 0.02 means the feature is useless | Feature selection |
| **MinMaxScaler** | Rescales numbers to the 0–1 range | Notebook and `prediction_helper.py` |
| **One-hot encoding** | Turns a category into 0/1 columns | `pd.get_dummies`; done by hand in `prepare_input()` |
| **Class imbalance** | One class is much rarer than the other (8.6% defaults) | Attempts 2–4 |
| **Under-sampling** | Remove majority-class rows to balance the data | `RandomUnderSampler` |
| **SMOTE-Tomek** | SMOTE creates synthetic minority rows, then Tomek links remove noisy borderline pairs | Attempts 3–4 |
| **Logistic Regression** | A linear model whose output is a probability | The final model |
| **XGBoost / Random Forest** | Tree-based ensemble models | Compared in attempts 1, 2 and 4 |
| **RandomizedSearchCV** | Tries random combinations of hyper-parameters | Attempt 1 |
| **Optuna** | Smarter (Bayesian) hyper-parameter tuning | Attempts 3–4 |
| **Precision / recall / F1** | Recall answers "of the real defaulters, how many did we catch?" Precision answers "of the customers we flagged, how many really defaulted?" | `classification_report` |
| **ROC curve / AUC** | How well the model ranks defaulters above non-defaulters. 1.0 is perfect and 0.5 is random guessing | Evaluation |
| **Gini coefficient** | `2 × AUC − 1`; the banking-standard version of AUC | Evaluation |
| **KS statistic** | The largest gap between the cumulative % of bad and good customers. Higher is better | Decile table |
| **Decile / rank ordering** | Sort customers into 10 groups by predicted risk. The default rate should fall from the top group to the bottom | Decile table |
| **joblib** | Saves and loads Python objects (the model) to and from a file | `dump()` in the notebook, `load()` in the app |
| **Streamlit** | A Python library that turns a script into a web app | `app/main.py` |

---

## 5. How the app turns a prediction into a credit score

Code: `app/prediction_helper.py`

1. **`prepare_input()`** builds one row with the same columns used in training. It also one-hot encodes the categories by hand and applies the **saved scaler**. Columns such as `zipcode` and `gst` get dummy values only because the scaler was fitted with them; the model never uses them.
2. **`calculate_credit_score()`**:
   - `x = inputs · coefficients + intercept`
   - `default_probability = 1 / (1 + e^(−x))` (the **sigmoid** function)
   - `credit_score = 300 + (1 − default_probability) × 600`, which gives a score from 300 to 900
3. **Rating bands:**

| Score | Rating |
|---|---|
| 300 – 499 | Poor |
| 500 – 649 | Average |
| 650 – 749 | Good |
| 750 – 900 | Excellent |

> In the app, **Delinquency Ratio** and **Credit Utilization Ratio** are entered as **percentages (0–100)**, the same way they were in training.

---

## 6. How to run the project

### Step 1: Clone the repo and create a virtual environment
```bash
git clone https://github.com/MianAhmadBasit/credit-risk-model.git
cd credit-risk-model
python -m venv .venv

# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
```

### Step 2: Install the libraries
```bash
pip install pandas numpy scikit-learn joblib streamlit
# also needed for the notebook:
pip install matplotlib seaborn statsmodels xgboost imbalanced-learn optuna jupyter
```

### Step 3: Run the web app
```bash
cd app
streamlit run main.py
# or: python -m streamlit run main.py
```
The app opens in your browser at `http://localhost:8501`.

### Step 4 (optional): Retrain the model
Open `credit_risk_model.ipynb` and choose **Run All**. A new `artifacts/model_data.joblib` is created. Copy it into `app/artifacts/`.

---

## 7. Exercises for students

1. Add `number_of_dependants` or `enquiry_count` as a feature. Does the AUC improve?
2. Swap in the tuned XGBoost model and compare its recall and Gini with Logistic Regression.
3. Show the default probability as a progress bar or gauge in the app (`st.progress`, `st.metric`).
4. Create a `requirements.txt` and deploy the app on **Streamlit Community Cloud**.
