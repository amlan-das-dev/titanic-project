# Titanic - Logistic Regression Baseline

This project solves the classic [Titanic survival prediction problem](https://www.kaggle.com/c/titanic) using a **Logistic Regression** model with a scikit-learn pipeline.

The goal is to predict whether a passenger survived the Titanic disaster based on passenger features such as age, sex, class, family size, and title extracted from the name.

---

## 📂 Project Structure
```
.
├── titanic_notebook.ipynb       # Jupyter notebook (exploration + step-by-step work)
├── titanic_pipeline.py          # Cleaned, runnable pipeline script
├── submission.csv               # Sample Kaggle submission file
├── README.md                    # Project description & instructions
├── requirements.txt             # Dependencies for pip
└── └── titanic/		 # Place `train.csv` and `test.csv` here
    └── .gitkeep                     
```

---

## ⚙️ Features Used
- **Numeric features**: `Pclass`, `Age`, `Fare`, `FamilySize`, `IsAlone`
- **Categorical features**: `Sex`, `Embarked`, `Title`
- Engineered features:
  - `FamilySize` = SibSp + Parch + 1  
  - `IsAlone` = (FamilySize == 1)  
  - `Title` extracted from passenger names

---

## 🛠️ Preprocessing Pipeline
- Numeric: Median imputation + StandardScaler
- Categorical: Constant imputation ("MISSING") + OneHotEncoder
- Model: Logistic Regression (`max_iter=1000`, `random_state=42`)

---

## 🚀 How to Run

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/titanic-project.git
cd titanic-project
```

### 2. Get the data
Download the Titanic dataset from [Kaggle Titanic Competition](https://www.kaggle.com/c/titanic/data).  
Place `train.csv` and `test.csv` inside the `titanic/` folder.

### 3. Install dependencies
Using pip:
```bash
pip install -r requirements.txt
```

Or using conda:
```bash
conda create -n titanic-env python=3.11
conda activate titanic-env
pip install -r requirements.txt
```

### 4. Run the notebook
```bash
jupyter lab
```
Open `titanic_notebook.ipynb` and run cells.

### 5. Run the script
```bash
python titanic_pipeline.py
```

This will:
- Train a logistic regression model
- Print validation metrics
- Save the trained pipeline to `artifacts/titanic_logreg_pipeline.joblib`
- Generate `artifacts/submission.csv` for Kaggle

---

## 📊 Example Results
- Validation Accuracy: ~0.78 (may vary slightly due to randomness)
- Kaggle Public LB Score: ~0.76555

---

## 📌 Notes
- The repo includes a sample `submission.csv`. For reproducibility, generate your own by running the script.
- Data files (`train.csv`, `test.csv`) are **not included** due to Kaggle’s license. Please download them yourself.
