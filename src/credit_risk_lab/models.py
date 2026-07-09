import joblib
from pathlib import Path

from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from credit_risk_lab.config import MODEL_DIR, RANDOM_STATE

def split(df):
    train = df[df["split"] == "train"].copy()
    test = df[df["split"] == "test"].copy()

    X_train = train.drop(columns= ["target","split"])
    y_train = train["target"]

    X_test = test.drop(columns = ["target","split"])
    y_test = test["target"]

    return X_train,y_train,X_test,y_test


def train_logistic_regression(X_train,y_train):
    model = LogisticRegression(
        class_weight = "balanced",
        max_iter = 5000,
        random_state = RANDOM_STATE,
        solver = "liblinear"
    )

    model.fit(X_train,y_train)
    y_proba = model.predict_proba(X_train)[:,1]

    return model, y_proba

def train_xgboost_class(X_train,y_train):
    positive_count = (y_train == 1).sum()
    negative_count = (y_train == 0).sum()
    scale_pos_weight = negative_count/positive_count

    model = XGBClassifier(
        n_estimators = 300,
        max_depth = 3,
        learning_rate = 0.05,
        subsample = 0.8,
        colsample_bytree = 0.8,
        objective = "binary:logistic",
        scale_pos_weight = scale_pos_weight,
        eval_metric = "aucpr",
        random_state = RANDOM_STATE,
        n_jobs = -1

    )
    model.fit(X_train,y_train)
    xgb_proba = model.predict_proba(X_train)[:,1]

    return model, xgb_proba

def save_model(model, output_dir, filename):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / filename
    joblib.dump(model, output_path)

    return output_path

def load_model(model_path = MODEL_PATH):
    return joblib.load(model_path)