# Corporate Credit Risk Lab

Machine Learning project to predict corporate bankruptcy and credit risk scoring using financial ratios from the Polish Bankruptcy dataset.

## Project overview
The goal of the project is to classify companies as either bankrupt or non-bankrupt, as well as classifying them into different categories of risks. 

The projects has the following workflow:
- Data loading and exploration
- Preprocessing of financial ratios
- Train/test split with stratification
- Imputation of missing values
- Feature standardization
- Baseline modelling with Logistic Regression
- Advanced modelling with XGBoost
- Selection of the optimal threshold
- Risk scoring based on default probability

The goal is not only to build a predictive model, but also to present an interpretable output

## Dataset
The project uses the Polish Bankrupt dataset, specifically the 5year.arff file.

### Dataset Characteristics
| Item | Description |
| --- | --- |
| Dataset | Polish Companies Bankruptcy |
| File used | `5year.arff` |
| Observations | 5,910 companies |
| Features | 64 financial ratios |
| Target variable | `class` |
| Class 0 | Non-bankrupt |
| Class 1 | Bankrupt |


The dataset is highly imbalanced as only few companies go bankrupt. Because of this, accuracy alone is not sufficient to judge the performance of the two models. Therefore, the project focusess on metrics such as:
- Precision;
- Recall;
- F1-score;
- ROC - AUC;
In the context of credit risk, recall for bankrupt companies is particularly important, as failign to identify a risky company is more costly than incorrectly identifying a healthy company as risky. 

## Project structure
``` text
credit-risk-lab/
│
├── data/
│   ├── raw/
│   │   └── 5year.arff
│   │
│   └── processed/
│       ├── data_explored.csv
│       └── data_processed.csv
│
├── notebooks/
│   ├── data_exploration.ipynb
│   ├── data_preprocessing.ipynb
│   ├── models_clean.ipynb
│   └── risk_scoring.ipynb
│
├── src/
│   └── credit_risk_lab/
│       ├── config.py
│       ├── data.py
│       ├── preprocessing.py
│       ├── models.py
│       ├── evaluation.py
│       ├── scoring.py
│       └── main.py
│
├── models/
├── outputs/
├── requirements.txt
├── README.md
└── .gitignore
```
## Main components

| Components | Description |
| -- | -- |
| data/ | Contains raw and processed data|
| notebooks/ | Contains the exploratory and modelling workflow |
| src/credit_risk_lab| Contains reusable python functions|
|models/ | Stores trained models |
|outputs/ | Stores metrics and graphs |
| requirement.txt | lists the python librarires |
|README.md | Project documentation |

## Methodology

The project follows a structured machine learning workflow, from raw data loading to final risk scoring.

### 1. Data Exploration

The first notebook focuses on understanding the dataset structure.

The main steps include:

- loading the `.arff` file;
- converting the data into a pandas DataFrame;
- checking the number of observations and features;
- analyzing the target variable distribution;
- identifying missing values across financial ratios.

This step is important because the dataset contains a highly imbalanced target variable, with bankrupt companies representing only a small fraction of the observations.

---

### 2. Data Preprocessing

The preprocessing pipeline includes the following steps:

- encoding the target variable into binary values:
  - `0` = non-bankrupt company;
  - `1` = bankrupt company;
- applying a stratified train/test split;
- imputing missing values using the median strategy;
- standardizing numerical features using standard scaling;
- saving a processed dataset with train/test split labels.

The train/test split is stratified to preserve the original class distribution in both sets.

Missing values and scaling are handled carefully to avoid data leakage: the imputer and scaler are fitted only on the training set and then applied to the test set.

---

### 3. Model Training

Two classification models are trained and compared.

#### Logistic Regression

Logistic Regression is used as an interpretable baseline model.

The model is trained with class balancing to account for the strong imbalance between bankrupt and non-bankrupt companies.

This model provides a simple and transparent benchmark, useful for understanding the general relationship between financial ratios and default risk.

#### XGBoost Classifier

XGBoost is used as a more flexible non-linear model.

The model is trained using `scale_pos_weight` to address the imbalance between the majority and minority classes.

Compared with Logistic Regression, XGBoost is expected to capture more complex relationships between financial ratios and bankruptcy risk.

---

### 4. Model Evaluation

Because the dataset is highly imbalanced, accuracy alone is not sufficient to evaluate model performance.

The project focuses on the following metrics:

| Metric | Interpretation |
|---|---|
| Accuracy | Overall percentage of correct predictions |
| Precision | Share of predicted bankrupt companies that are actually bankrupt |
| Recall | Share of actual bankrupt companies correctly identified |
| F1-score | Balance between precision and recall |
| ROC-AUC | Overall ranking ability of the model |
| Precision-Recall Curve | Useful for imbalanced classification problems |

In this context, recall for bankrupt companies is particularly important, because failing to identify a company that will go bankrupt can be more costly than incorrectly flagging a healthy company as risky.

---

### 5. Threshold Selection

The default classification threshold of `0.50` is not always appropriate for imbalanced credit risk problems.

For this reason, different probability thresholds are tested to evaluate the trade-off between precision and recall.

The objective is to select a threshold that provides high recall for bankrupt companies while maintaining a reasonable level of precision.

This approach is consistent with an early-warning credit risk framework, where the model should identify potentially risky companies before default occurs.

---

### 6. Risk Scoring

The final part of the project transforms predicted default probabilities into an interpretable credit risk scoring framework.

For each company, the model produces:

- predicted probability of default;
- predicted binary outcome;
- assigned risk class.

The risk classes are defined as:

| Risk Class | Interpretation |
|---|---|
| Low Risk | Company with relatively low predicted default probability |
| Medium Risk | Company with intermediate predicted default probability |
| High Risk | Company with high predicted default probability |

This step makes the model output easier to interpret from a business and credit risk perspective.

---

## Results

The Logistic Regression model provides a useful baseline. It achieves relatively high recall for bankrupt companies, but it also produces many false positives. For this reason, it can be interpreted as a conservative early-warning model.

The XGBoost model improves the overall precision-recall trade-off and provides more reliable predicted probabilities for risk scoring.

A summary of the final test-set results is reported below.

| Model | Threshold | Accuracy | Precision Class 1 | Recall Class 1 | F1-score Class 1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.40 | 0.663 | 0.147 | 0.805 | 0.249 | 0.819 |
| XGBoost | 0.70 | 0.953 | 0.667 | 0.634 | 0.650 | 0.941 |

The final XGBoost model is selected for the risk-scoring phase because it provides a substantially better balance between precision and recall, stronger overall classification performance, and a higher ROC-AUC.

However, Logistic Regression remains useful as a conservative early-warning model because it identifies a larger proportion of bankrupt companies.

---

## Key Insights

The main insights from the project are:

- The dataset is highly imbalanced, so accuracy is not an adequate standalone metric.
- Recall is especially important in credit risk because false negatives may be costly.
- Logistic Regression is useful as an interpretable baseline model.
- XGBoost provides stronger predictive performance but requires careful validation.
- Threshold selection is essential when working with imbalanced binary classification.
- Predicted probabilities can be transformed into risk classes to support credit risk interpretation.

---

## How to Run the Project

Clone the repository:

```bash
git clone https://github.com/maicolgiordano/credit-risk-lab.git
cd credit-risk-lab
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the virtual environment.

On macOS/Linux:

```bash
source .venv/bin/activate
```

On Windows:

```bash
.venv\Scripts\activate
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Run the notebooks in the following order:

```text
1. data_exploration.ipynb
2. data_preprocessing.ipynb
3. models_clean.ipynb
4. risk_scoring.ipynb
```

Alternatively, the main pipeline can be executed from the project root with:

```bash
PYTHONPATH=src python -m credit_risk_lab.main
```

On Windows PowerShell:

```bash
$env:PYTHONPATH="src"
python -m credit_risk_lab.main
```

---

## Limitations

This project is intended for educational and portfolio purposes.

The main limitations are:

- The dataset is historical and may not fully reflect current market conditions.
- The model is based only on financial ratios and does not include macroeconomic or qualitative variables.
- The target variable is highly imbalanced.
- XGBoost improves predictive performance but may still be affected by overfitting.
- The risk scoring framework is illustrative and should not be used for real credit decisions without further validation.
- No external validation dataset is used.

---

## Technologies Used

The project was developed using:

- Python;
- pandas;
- NumPy;
- scikit-learn;
- XGBoost;
- Matplotlib;
- Jupyter Notebook.

---

## Author

Developed by Maicol Giordano.

This project was built as part of a personal portfolio in data science, machine learning and credit risk modeling.
