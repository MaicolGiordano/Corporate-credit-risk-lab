from pathlib import Path

from credit_risk_lab.config import (
    RAW_DATA_DIR,
    RAW_DATA_PATH,
    PROCESSED_DATA_DIR,
    PROCESSED_DATA_PATH,
    METRICS_PATH,
    MODEL_PATH,
    RANDOM_STATE,
    TEST_SIZE
)

from credit_risk_lab.data import (
    load_arff_data,
    save_explored_data,
    split_features_target 
)

from credit_risk_lab.preprocessing import (
    encode_target,
    create_train_test_split,
    standardize_and_NA,
    conc_name
)

from credit_risk_lab.models import (
    train_logistic_regression,
    train_xgboost_class,
    split
)

from credit_risk_lab.evaluation import (
    evaluate_binary_classifier,
    evaluate_thresholds,
    select_threshold_by_recall
)





def run_preprocessing_pipeline():
    df = load_arff_data(RAW_DATA_PATH)

    X,y = split_features_target(df)
    y = encode_target(y)

    X_train,X_test, y_train,y_test = create_train_test_split(X,y)

    X_train_processed, X_test_processed, imputer, scaler = standardize_and_NA(
        X_train,
        X_test
    )
    df_processed = conc_name(
        X,
        X_train_processed,
        X_test_processed,
        y_train,
        y_test
    )

    return df_processed


def run_modeling_pipeline(df_processed):
    
    X_train,y_train,X_test,y_test = split(df_processed)

    log_reg, log_reg_train_proba = train_logistic_regression(X_train,y_train)
    xgb_reg, xgb_reg_train_proba = train_xgboost_class(X_train,y_train)

    xgb_test_proba = xgb_reg.predict_proba(X_test)[:,1]

    metrics = evaluate_binary_classifier(
        "XGBOOST",
        y_test,
        xgb_test_proba,
        0.5
    )

    return xgb_reg, metrics


def run_full_pipeline():
    df_processed = run_preprocessing_pipeline()
    model,metrics = run_modeling_pipeline(df_processed)

    return model, metrics

if __name__ == "__main__":
    model,metrics = run_full_pipeline()
    print(metrics)
    print("Everything works!")