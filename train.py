"""Importing The Python tools For My 'train' Script"""
import json 
import pandas as pd 
import numpy as np 
import joblib 
import matplotlib.pyplot as plt 
from urllib.request import urlretrieve 
from sklearn.model_selection import train_test_split 
from sklearn.compose import ColumnTransformer 
from sklearn.preprocessing import OneHotEncoder, StandardScaler 
from sklearn.impute import SimpleImputer 
from sklearn.pipeline import Pipeline 
from sklearn.linear_model import LogisticRegression 
from sklearn.ensemble import RandomForestClassifier 
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix, ConfusionMatrixDisplay 
from pathlib import Path 

"""My Project Folders & File Paths"""
BASE = Path(__file__).resolve().parent 
DATA = BASE / "data" 
ART = BASE / "artifacts" 
ART.mkdir(parents=True, exist_ok=True) 
DATA.mkdir(parents=True, exist_ok=True) 
"""My Dataset location and Selected My Data Features"""
URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv" 
FEATURES = ["tenure", "Contract", "MonthlyCharges"] 

"""Defining My 'load_data' Function"""
def load_data(): 
    path = DATA / "Telco-Customer-Churn.csv" 
    
    if not path.exists(): 
        try: urlretrieve(URL, path) 
        except Exception as exc: raise RuntimeError("Download the Kaggle Telco CSV and place it in data/Telco-Customer-Churn.csv") from exc 
    
    df = pd.read_csv(path) 
    
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce") 
    df["tenure"] = pd.to_numeric(df["tenure"], errors="coerce") 
    df["MonthlyCharges"] = pd.to_numeric(df["MonthlyCharges"], errors="coerce") 
    
    df = df[df["Churn"].isin(["Yes", "No"])].drop_duplicates(subset=["customerID"]) 
    
    return df 

"""Defining My 'main' Function"""
def main(): 
    df=load_data() 
    
    print("Shape:",df.shape,"\nMissing values:\n",df.isna().sum().to_string()) 
    print("\nChurn frequency:\n",df["Churn"].value_counts(normalize=True)) 
    
    fig, ax=plt.subplots(figsize=(6,4)); df["Churn"].value_counts().plot.bar(ax=ax, color=["#2f5f99", "#e08044"]); ax.set_title("Churn class distribution");fig.tight_layout();fig.savefig(ART/"eda_churn.png",dpi=140);plt.close(fig) 
    
    # TotalCharges is cleaned and inspected, but deliberately not used: app's three inputs are authoritative.
    
    x=df[FEATURES]; y=(df["Churn"]=="Yes").astype(int) 
    
    xtrain,xtest,ytrain,ytest=train_test_split(x,y,test_size=.2,random_state=42,stratify=y) 
    
    prep=ColumnTransformer([("numeric",Pipeline([("impute",SimpleImputer(strategy="median")),("scale",StandardScaler())]),["tenure","MonthlyCharges"]),("categorical",Pipeline([("impute",SimpleImputer(strategy="most_frequent")),("onehot",OneHotEncoder(handle_unknown="ignore"))]),["Contract"])]) 
    
    candidates={"logistic_regression":LogisticRegression(max_iter=2000,class_weight="balanced",random_state=42),"random_forest":RandomForestClassifier(n_estimators=200,min_samples_leaf=3,class_weight="balanced",random_state=42,n_jobs=-1)} 

    """Importing a Python tool For Cloning"""
    from sklearn.base import clone 
    
    results={}; fitted={} 
    for name,est in candidates.items(): 
        model=Pipeline([("preprocess",clone(prep)),("estimator",est)]) 
        model.fit(xtrain,ytrain); pred=model.predict(xtest) 
        results[name]={"accuracy":float(accuracy_score(ytest,pred)),"churn_precision":float(precision_score(ytest,pred,zero_division=0)),"churn_recall":float(recall_score(ytest,pred,zero_division=0)),"confusion_matrix":confusion_matrix(ytest,pred,labels=[0,1]).tolist()} 
        fitted[name]=model 
    
    # Prioritize the mandated churn recall and then precision to break ties.
    
    best=max(results,key=lambda n:(results[n]["churn_recall"],results[n]["churn_precision"])) 
    
    joblib.dump(fitted[best],ART/"model.joblib") 
    
    ConfusionMatrixDisplay.from_predictions(ytest,fitted[best].predict(xtest),display_labels=["Stay","Churn"],cmap="Blues");plt.title("Held-out confusion matrix");plt.tight_layout();plt.savefig(ART/"confusion_matrix.png",dpi=140);plt.close() 
    
    report={"dataset_rows":len(df),"features":FEATURES,"selected_model":best,"evaluation":results,"split":"80/20 stratified holdout, random_state=42","limitations":"Three-input screening model, not individual-level causal evidence; class-weighted; TotalCharges excluded to avoid app/train feature mismatch."} 
    
    (ART/"metrics.json").write_text(json.dumps(report,indent=2)) 
    
    print(json.dumps(report,indent=2)) 

"""Condition For The Main Entry Point Of My Script"""
if __name__=="__main__": 
    main() 
