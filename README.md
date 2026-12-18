# HR Analytics: Predicting Job Satisfaction and Employee Turnover

Machine learning project for the company **"Rabota s Zabotoy"** ("Work with Care"). The goal is to help HR reduce financial losses and prevent employee turnover by forecasting two key metrics:

1. **Job satisfaction level** of an employee (`job_satisfaction_rate`), a regression task.
2. **Whether an employee will quit** (`quit`), a binary classification task.

## Success criteria

| Task | Target | Metric | Threshold |
|------|--------|--------|-----------|
| 1. Job satisfaction | `job_satisfaction_rate` | SMAPE | ≤ 15 |
| 2. Employee turnover | `quit` | ROC-AUC | ≥ 0.91 |

Both criteria were met on the test set.

## Data

The notebook expects these CSV files in the same folder:

| File | Used for |
|------|----------|
| `train_job_satisfaction_rate.csv` | Training data, task 1 |
| `test_features.csv` | Test features (both tasks) |
| `test_target_job_satisfaction_rate.csv` | Test target, task 1 |
| `train_quit.csv` | Training data, task 2 |
| `test_target_quit.csv` | Test target, task 2 |

**Features**

| Column | Description |
|--------|-------------|
| `id` | Employee identifier (used as the index) |
| `dept` | Department |
| `level` | Job grade (junior / middle / senior) |
| `workload` | Workload (low / medium / high) |
| `employment_years` | Years at the company |
| `last_year_promo` | Promoted in the last year (yes / no) |
| `last_year_violations` | Violated the employment contract in the last year (yes / no) |
| `supervisor_evaluation` | Supervisor's performance rating (1 to 5) |
| `salary` | Monthly salary |

**Targets:** `job_satisfaction_rate` (0 to 1) and `quit` (yes / no).

> The datasets are not included in this repository.

## Approach

1. **Data loading and inspection** of the training and test tables.
2. **Preprocessing:** fixed typos (`sinior` → `senior`), removed duplicates, replaced blank strings with missing values.
3. **Exploratory data analysis:** feature distributions in train vs. test, correlation analysis with the φk matrix (no feature was removed for multicollinearity), and a profile of departing employees.
4. **Feature preparation with scikit-learn pipelines:**
   - Missing values: `SimpleImputer` (most frequent), inside the pipeline.
   - Nominal categories: `OneHotEncoder`.
   - Ordered categories (`level`, `workload`): `OrdinalEncoder`.
   - Numeric features: `StandardScaler` / `MinMaxScaler` / `RobustScaler` (chosen during tuning).
5. **Task 1 (regression):** `LinearRegression` and `DecisionTreeRegressor`, tuned with `GridSearchCV` (5-fold CV) using a custom SMAPE scorer.
6. **New feature for task 2:** the best task 1 model predicts job satisfaction, which is added as an input feature for the turnover model. The analysis showed that departing employees have clearly lower satisfaction.
7. **Task 2 (classification):** `KNeighborsClassifier`, `DecisionTreeClassifier`, `SVC` and `LogisticRegression`, tuned with `RandomizedSearchCV` using ROC-AUC.

## Results

| Task | Best model | Result |
|------|-----------|--------|
| Job satisfaction | `DecisionTreeRegressor` | SMAPE below 15 on the test set |
| Turnover | `DecisionTreeClassifier` (`max_depth=5`, `max_features=12`) | ROC-AUC of about 0.91 on the test set |

### Key findings

- **Profile of a departing employee:** a junior specialist with about one year of tenure, a low workload, no recent promotion, and a salary well below that of retained colleagues (about 25.8k vs. 41k on average).
- **Job satisfaction is a strong signal for turnover.** Departing employees cluster around a satisfaction of 0.3, while retained employees peak around 0.8. Predicted satisfaction can serve as an early-warning indicator.
- **Business recommendations:** strengthen onboarding and support for new hires, review the promotion and recognition policy, review compensation for lower-paid staff, and keep employees with low workloads engaged.

## Tech stack

Python, pandas, NumPy, scikit-learn, matplotlib, seaborn, SciPy, phik

## How to run

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>

# 2. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS / Linux

# 3. Install dependencies
pip install pandas numpy scipy matplotlib seaborn scikit-learn phik jupyter

# 4. Put the CSV files next to the notebook and launch it
jupyter notebook
```

Requires **scikit-learn 1.2 or newer** (the notebook uses `OneHotEncoder(sparse_output=False)`).

## Project structure

```
.
├── notebook.ipynb     # full analysis and modeling
├── README.md
├── requirements.txt   # optional, see below
└── data/              # CSV files (not included)
```

Adjust the file paths in the notebook if you keep the data in a subfolder.
