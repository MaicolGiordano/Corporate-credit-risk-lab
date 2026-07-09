import pandas as pd
from scipy.io import arff

from credit_risk_lab.config import RAW_DATA_PATH, EXPLORED_DATA_PATH,TARGET_COLUMN

def load_arff_data(file_path = RAW_DATA_PATH):
    

    data,meta = arff.loadarff(file_path)
    df = pd.DataFrame(data)

    return df

def split_features_target(df, target = TARGET_COLUMN):
    
    X = df.drop(target, axis = 1)
    y = df[target]
    

    return X, y

def get_dataset_overview(df, target = TARGET_COLUMN):
    X,y = split_features_target(df,target)
  

    overview = {
        "n_observation": X.shape[0],
        "n_features": X.shape[1],
        "target_distribution": y.value_counts().sort_index(),
        "missing_values_features": X.isnull().sum(),
        "Total_missing_values_for_features": X.isnull().sum().sum(),
        "missing_values_target": y.isnull().sum(),
        "target_labels": {
            "b '0' ": "Non-Bankrupt",
            "b '1' ": "Bankrupt"
        }
        
    }
    return(overview)

def save_explored_data(df,output = EXPLORED_DATA_PATH):
    
    output.parent.mkdir(parents=True,exist_ok=True)
    df.to_csv(output,index = False)
    
    return df

