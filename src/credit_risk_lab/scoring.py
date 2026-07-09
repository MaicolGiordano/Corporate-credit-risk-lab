from sklearn.model_selection import train_test_split
from credit_risk_lab.config import RANDOM_STATE, TEST_SIZE
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def create_validation_set(X_train_full, y_train_full):

    X_train,X_val,y_train,y_val = train_test_split(
        X_train_full,
        y_train_full,
        test_size = TEST_SIZE,
        random_state= RANDOM_STATE,
        stratify=y_train_full
    )
    return X_train,X_val, y_train,y_val 

def test_prediction(test_proba, threshold):

    test_pred = np.where(test_proba >= threshold,1,0)

    return test_pred

def credit_score(X_test,y_test,test_proba,threshold):

    risk_scores = pd.DataFrame({
        "observation_id":X_test.index,
        "true_label":y_test.values,
        "default_probability": test_proba
    })


    risk_scores["predicted_outcome"] = np.where(
        risk_scores["default_probability"] >= threshold,
        1,
        0
        )
    risk_scores["default_probability"] = (risk_scores["default_probability"]*100).round(2)
    return pd.DataFrame(risk_scores)

def cutoff(val_proba):
    medium_risk = np.quantile(val_proba,0.60)
    high_risk = np.quantile(val_proba,0.85)

    return medium_risk, high_risk

def assign_risk_class(probability_of_default,high_risk,medium_risk):
    if probability_of_default >= high_risk:
        return "High risk"
    elif probability_of_default >= medium_risk:
        return "Medium Risk"
    else:
        return "Low Risk"
    

def risk_summary_func(risk_scores):

    risk_summary = risk_scores.groupby("Risk_class",observed = False).agg(

        number_of_companies = ("true_label","count"),
        bankrupt_companies = ("true_label","sum"),
        observed_default_rate = ("true_label","mean"),
        avg_probability_default = ("default_probability","mean"),
        min_predicted_probability = ("default_probability","min"),
        max_predicted_probability = ("default_probability","max")
    ).reset_index()

    percentage_col = ["observed_default_rate"]

    risk_summary[percentage_col] = (
        risk_summary[percentage_col].mul(100).round(2)
    )

    display(risk_summary)

    return risk_summary
    

def classes_plot(risk_summary):
    
    plt.figure(figsize=(8,5))

    plt.bar(
        risk_summary["Risk_class"],
        risk_summary["observed_default_rate"]
    )
    plt.title("Observed default rate by class")
    plt.xlabel("Classses")
    plt.ylabel("% of default rate")

def prob_distr(risk_scores,best,medium_risk,high_risk):

    plt.figure(figsize=(8,5))
    plt.hist(risk_scores["default_probability"],bins = 30)

    plt.axvline(best*100,
                linestyle = "--",
                color = "blue",
                label = f"Selected threshold {best*100}"

    )
    plt.axvline(medium_risk,
                color = "green",
                label = "Medium Risk",
                linestyle = "--")
    plt.axvline(high_risk,
                linestyle = "--",
                color = "red",
                label = "High Risk")
    
    plt.legend()
    plt.tight_layout()
    plt.title("Probability distribution of Predicted Default Probabilites")
    plt.xlabel("Predicted Default Probability")
    plt.ylabel("Number of companies")