# 🤖 Employee Salary Prediction Model
> Predicting fair employee salaries using Machine Learning to minimize HR bias in compensation decisions.

---

## 📌 Project Overview
Built as part of Data Science Training at **Skill Dunia x E-Cell IIT Hyderabad**.  
The goal was to automate salary decisions based on employee profiles — reducing manual judgment and discrimination.

---

## 📊 Dataset
- 25,000 records | 29 features
- Features: Experience, Education, Department, Role, Current CTC etc.
- Target: `Expected CTC`

---

## 🛠️ Tech Stack
![Python](https://img.shields.io/badge/python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54)
![Pandas](https://img.shields.io/badge/pandas-%23150458.svg?style=for-the-badge&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/numpy-%23013243.svg?style=for-the-badge&logo=numpy&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-%23F7931E.svg?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-%23ffffff.svg?style=for-the-badge&logo=Matplotlib&logoColor=black)
![Seaborn](https://img.shields.io/badge/Seaborn-3776AB?style=for-the-badge&logo=python&logoColor=white)

---

## 🔍 Steps Performed
1. **Data Loading & Exploration** — shape, dtypes, missing value analysis
2. **Data Cleaning** — missing values handled (median/Unknown), irrelevant columns removed
3. **EDA** — correlation heatmap, target distribution plots
4. **Label Encoding** — categorical columns converted to numbers
5. **Train-Test Split** — 80/20
6. **Model Building** — Linear Regression and Random Forest
7. **Model Evaluation** — MAE, RMSE, R² Score
8. **Feature Importance** — top features driving salary prediction

---

## 📈 Results

| Model | MAE (₹) | RMSE (₹) | R² Score |
|---|---|---|---|
| Linear Regression | 1,20,848 | 1,57,698 | 0.9816 |
| **Random Forest** | **13,056** | **25,327** | **0.9995** |

✅ **Random Forest selected as final model** — ~10x lower error than Linear Regression

---

## 💻 Full Code

### Step 1 — Import Libraries
```python
# ── Data Handling ────────────────────────────────────────
import pandas as pd
import numpy as np

# ── Visualisation ────────────────────────────────────────
import matplotlib.pyplot as plt
import seaborn as sns

# ── Machine Learning ─────────────────────────────────────
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ── Misc ─────────────────────────────────────────────────
import warnings
warnings.filterwarnings('ignore')

sns.set_theme(style='whitegrid', palette='muted')
plt.rcParams['figure.dpi'] = 100

print('✅ All libraries imported successfully.')
```

---

### Step 2 — Load & Explore Data
```python
df = pd.read_csv('expected_ctc.csv')

print(f'Dataset Shape  : {df.shape[0]:,} rows × {df.shape[1]} columns')
print(f'Memory Usage   : {df.memory_usage(deep=True).sum() / 1e6:.1f} MB')
df.head()
```

```python
# Missing value overview
missing = df.isnull().sum()
missing_pct = (missing / len(df) * 100).round(2)

overview = pd.DataFrame({
    'Dtype'     : df.dtypes,
    'Non-Null'  : df.notnull().sum(),
    'Missing'   : missing,
    'Missing %' : missing_pct
})
overview[overview['Missing'] > 0].sort_values('Missing %', ascending=False)
```

```python
# Statistical summary
df.describe().T.style.background_gradient(cmap='Blues', subset=['mean', 'std', '50%'])
```

```python
# Target variable distribution
fig, axes = plt.subplots(1, 2, figsize=(14, 4))

axes[0].hist(df['Expected_CTC'], bins=60, color='steelblue', edgecolor='white')
axes[0].set_title('Expected CTC — Distribution')
axes[0].set_xlabel('Expected CTC (₹)')
axes[0].set_ylabel('Frequency')

axes[1].hist(np.log1p(df['Expected_CTC']), bins=60, color='coral', edgecolor='white')
axes[1].set_title('Expected CTC — Log-Transformed')
axes[1].set_xlabel('log(Expected CTC + 1)')
axes[1].set_ylabel('Frequency')

plt.suptitle('Target Variable: Expected CTC', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.show()
```

---

### Step 3 — Data Cleaning & Preprocessing
```python
# Drop identifier columns
df.drop(columns=['IDX', 'Applicant_ID'], inplace=True, errors='ignore')
print(f'Shape after dropping ID columns: {df.shape}')
```

```python
# Impute missing values
for col in df.columns:
    if df[col].dtype == 'object':
        df[col].fillna('Unknown', inplace=True)
    else:
        df[col].fillna(df[col].median(), inplace=True)

print(f'Missing values remaining: {df.isnull().sum().sum()}')
```

---

### Step 4 — Feature Engineering
```python
# Label Encoding for all categorical columns
le = LabelEncoder()
cat_cols = df.select_dtypes(include='object').columns.tolist()

for col in cat_cols:
    df[col] = le.fit_transform(df[col])

print('✅ Categorical encoding complete.')
```

```python
# Correlation heatmap
corr = df.corr()[['Expected_CTC']].drop('Expected_CTC').sort_values(
    'Expected_CTC', ascending=False
)

plt.figure(figsize=(6, 10))
sns.heatmap(corr, annot=True, fmt='.2f', cmap='RdYlGn',
            linewidths=0.5, vmin=-1, vmax=1)
plt.title('Feature Correlation with Expected CTC', fontweight='bold')
plt.tight_layout()
plt.show()
```

```python
# Define features and target
X = df.drop('Expected_CTC', axis=1)
y = df['Expected_CTC']

# 80/20 Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f'Training samples : {X_train.shape[0]:,}')
print(f'Testing  samples : {X_test.shape[0]:,}')
```

---

### Step 5 — Model Training
```python
# Model 1: Linear Regression (Baseline)
lr = LinearRegression()
lr.fit(X_train, y_train)
y_pred_lr = lr.predict(X_test)
print('✅ Linear Regression trained.')
```

```python
# Model 2: Random Forest Regressor
rf = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)
print('✅ Random Forest trained.')
```

---

### Step 6 — Model Evaluation & Comparison
```python
def evaluate_model(name, y_true, y_pred):
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2   = r2_score(y_true, y_pred)
    return {'Model': name, 'MAE (₹)': mae, 'RMSE (₹)': rmse, 'R² Score': r2}

results = pd.DataFrame([
    evaluate_model('Linear Regression', y_test, y_pred_lr),
    evaluate_model('Random Forest',     y_test, y_pred_rf),
])

results = results.set_index('Model')
results['MAE (₹)']  = results['MAE (₹)'].map('{:,.0f}'.format)
results['RMSE (₹)'] = results['RMSE (₹)'].map('{:,.0f}'.format)
results['R² Score'] = results['R² Score'].map('{:.4f}'.format)
print(results)
```

```python
# Actual vs Predicted plots
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

for ax, name, y_pred in zip(
    axes,
    ['Linear Regression', 'Random Forest'],
    [y_pred_lr, y_pred_rf]
):
    ax.scatter(y_test, y_pred, alpha=0.3, s=10, color='steelblue')
    lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
    ax.plot(lims, lims, 'r--', linewidth=1.5, label='Perfect Prediction')
    ax.set_xlabel('Actual CTC (₹)')
    ax.set_ylabel('Predicted CTC (₹)')
    ax.set_title(f'{name} — Actual vs Predicted')
    ax.legend()

plt.tight_layout()
plt.show()
```

```python
# Residual Distribution
residuals = y_test - y_pred_rf

plt.figure(figsize=(10, 4))
plt.hist(residuals, bins=80, color='mediumseagreen', edgecolor='white')
plt.axvline(0, color='red', linestyle='--', linewidth=1.5)
plt.title('Random Forest — Residual Distribution', fontweight='bold')
plt.xlabel('Residual (Actual − Predicted)')
plt.ylabel('Count')
plt.tight_layout()
plt.show()
```

---

### Step 7 — Feature Importance
```python
importance_df = pd.DataFrame({
    'Feature'   : X.columns,
    'Importance': rf.feature_importances_
}).sort_values('Importance', ascending=False).head(15)

plt.figure(figsize=(10, 6))
sns.barplot(data=importance_df, x='Importance', y='Feature', palette='viridis')
plt.title('Top 15 Most Important Features — Random Forest', fontweight='bold')
plt.xlabel('Feature Importance Score')
plt.tight_layout()
plt.show()
```

---

## 🏁 Conclusion

- Random Forest achieves **R² = 0.9995** with MAE of just ₹13,056 on 25,000 records
- **Current_CTC** and **Total_Experience** are the strongest predictors of salary
- This model can help HR teams make data-driven, unbiased compensation decisions

### 🔮 Future Improvements
- Try XGBoost / LightGBM for even better performance
- Use Target Encoding for high-cardinality columns
- Add K-Fold Cross Validation for robust evaluation
- Deploy as a web app using Flask or Streamlit

---

## 🏢 Training Program
**Skill Dunia Edutech x E-Cell IIT Hyderabad**

---

*⭐ If you found this useful, consider starring the repo!*
