from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from credit_risk_lab.config import PROCESSED_DATA_DIR, TEST_SIZE, RANDOM_STATE

import pandas as pd
import matplotlib.pyplot as plt

def encode_target(y):
    '''
    y = y.map({
        "b'0'":0,
        "b'1'":1
    })
    '''
    y_clean = (
        y.astype(str)
         .str.strip()
         .str.replace(r"^b['\"]", "", regex=True)
         .str.replace(r"['\"]$", "", regex=True)
    )

    y_encoded = y_clean.map({
        "0": 0,
        "1": 1
    })

    if y_encoded.isna().any():
        raise ValueError(f"Unexpected target labels found: {y_clean.unique()}")

    return y_encoded.astype(int)

def create_train_test_split(X,y):
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size = TEST_SIZE,
        random_state = RANDOM_STATE,
        stratify = y
    )
    return X_train, X_test, y_train, y_test

def standardize_and_NA(X_train,X_test):
    imputer = SimpleImputer(strategy = "median")
    scaler = StandardScaler()

    #imputation
    X_train_imputed = imputer.fit_transform(X_train)
    X_test_imputed = imputer.transform(X_test)

    #Scaling
    X_train_scaled = scaler.fit_transform(X_train_imputed)
    X_test_scaled = scaler.transform(X_test_imputed)

    X_train_processed = pd.DataFrame(
        X_train_scaled, 
        columns = X_train.columns,
        index = X_train.index
    )
    X_test_processed = pd.DataFrame(
        X_test_scaled,
        columns = X_test.columns,
        index = X_test.index
    )

    return X_train_processed, X_test_processed, imputer, scaler

def std_graph(x):
    std_values = x.std().sort_values(ascending = False)
    
    plt.figure(figsize=(10,7))
    std_values.plot(kind = "bar")
    plt.ylabel("Standard Deviation")
    plt.xlabel("Numerical features")
    plt.title(r"Standard Deviations of numerical features $\bf{before}$ standardization")
    plt.tight_layout()    






def conc_name(X,X_train,X_test,y_train,y_test, filepath = PROCESSED_DATA_DIR / "data_processed.csv"):
    feature_names = X.columns
    
    
    train_processed = pd.DataFrame(X_train, columns=feature_names)
    train_processed["target"] = y_train
    train_processed["split"] = "train"

    test_processed = pd.DataFrame(X_test, columns= feature_names)
    test_processed["target"] = y_test
    test_processed["split"] = "test"

    df_processed = pd.concat([train_processed,test_processed], axis = 0).reset_index(drop=True).rename( columns=
        {
    "Attr1": "Net profit / total assets",
    "Attr2": "Total liabilities / total assets",
    "Attr3": "Working capital / total assets",
    "Attr4": "Current assets / short-term liabilities",
    "Attr5": "Cash + short-term securities + receivables - short-term liabilities / operating expenses - depreciation",
    "Attr6": "Retained earnings / total assets",
    "Attr7": "EBIT / total assets",
    "Attr8": "Book value of equity / total liabilities",
    "Attr9": "Sales / total assets",
    "Attr10": "Equity / total assets",
    "Attr11": "Gross profit + extraordinary items + financial expenses / total assets",
    "Attr12": "Gross profit / short-term liabilities",
    "Attr13": "Gross profit + depreciation / sales",
    "Attr14": "Gross profit + interest / total assets",
    "Attr15": "Total liabilities * 365 / gross profit + depreciation",
    "Attr16": "Gross profit + depreciation / total liabilities",
    "Attr17": "Total assets / total liabilities",
    "Attr18": "Gross profit / total assets",
    "Attr19": "Gross profit / sales",
    "Attr20": "Inventory * 365 / sales",
    "Attr21": "Sales n / sales n-1",
    "Attr22": "Profit on operating activities / total assets",
    "Attr23": "Net profit / sales",
    "Attr24": "Gross profit in 3 years / total assets",
    "Attr25": "Equity - share capital / total assets",
    "Attr26": "Net profit + depreciation / total liabilities",
    "Attr27": "Profit on operating activities / financial expenses",
    "Attr28": "Working capital / fixed assets",
    "Attr29": "Logarithm of total assets",
    "Attr30": "Total liabilities - cash / sales",
    "Attr31": "Gross profit + interest / sales",
    "Attr32": "Current liabilities * 365 / cost of products sold",
    "Attr33": "Operating expenses / short-term liabilities",
    "Attr34": "Operating expenses / total liabilities",
    "Attr35": "Profit on sales / total assets",
    "Attr36": "Total sales / total assets",
    "Attr37": "Current assets - inventories / long-term liabilities",
    "Attr38": "Constant capital / total assets",
    "Attr39": "Profit on sales / sales",
    "Attr40": "Current assets - inventory - receivables / short-term liabilities",
    "Attr41": "Total liabilities / profit on operating activities + depreciation",
    "Attr42": "Profit on operating activities / sales",
    "Attr43": "Rotation receivables + inventory turnover in days",
    "Attr44": "Receivables * 365 / sales",
    "Attr45": "Net profit / inventory",
    "Attr46": "Current assets - inventory / short-term liabilities",
    "Attr47": "Inventory * 365 / cost of products sold",
    "Attr48": "EBITDA / total assets",
    "Attr49": "EBITDA / sales",
    "Attr50": "Current assets / total liabilities",
    "Attr51": "Short-term liabilities / total assets",
    "Attr52": "Short-term liabilities * 365 / cost of products sold",
    "Attr53": "Equity / fixed assets",
    "Attr54": "Constant capital / fixed assets",
    "Attr55": "Working capital",
    "Attr56": "Sales - cost of products sold / sales",
    "Attr57": "Current assets - inventory - short-term liabilities / sales - gross profit - depreciation",
    "Attr58": "Total costs / total sales",
    "Attr59": "Long-term liabilities / equity",
    "Attr60": "Sales / inventory",
    "Attr61": "Sales / receivables",
    "Attr62": "Short-term liabilities * 365 / sales",
    "Attr63": "Sales / short-term liabilities",
    "Attr64": "Sales / fixed assets"
}

    )

    

    df_processed.to_csv(filepath, index= False)
    return df_processed

    


