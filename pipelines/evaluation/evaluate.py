import subprocess
import sys

# Install scikit-learn for evaluation metrics
subprocess.check_call([sys.executable, "-m", "pip", "install", "scikit-learn", "pandas"])

import pandas as pd
import json
import os
import tarfile
import xgboost as xgb
from sklearn.metrics import average_precision_score, f1_score, accuracy_score

if __name__ == "__main__":
    model_path = "/opt/ml/processing/model/model.tar.gz"
    with tarfile.open(model_path) as tar:
        tar.extractall(path=".")
    
    # We expect `xgboost-churn-model.json` or `xgboost-block-model.json` depending on the step
    model_file = [f for f in os.listdir(".") if f.endswith(".json")][0]
    
    model = xgb.Booster()
    model.load_model(model_file)
    
    test_path = "/opt/ml/processing/test/test.csv"
    df = pd.read_csv(test_path, header=None)
    
    y_test = df.iloc[:, 0].to_numpy()
    X_test = df.iloc[:, 1:]
    
    dtest = xgb.DMatrix(X_test)
    preds = model.predict(dtest)
    
    # 1. Compute PR-AUC (Area Under Precision-Recall Curve)
    pr_auc = average_precision_score(y_test, preds)
    
    # 2. Compute F1 at business threshold (0.5 for demonstration)
    y_pred_bin = (preds > 0.5).astype(int)
    f1 = f1_score(y_test, y_pred_bin)
    
    report_dict = {
        "binary_classification_metrics": {
            "pr_auc": {
                "value": pr_auc,
                "standard_deviation": "NaN"
            },
            "f1": {
                "value": f1,
                "standard_deviation": "NaN"
            }
        }
    }
    
    print(f"Evaluation metrics: {report_dict}")
    
    output_dir = "/opt/ml/processing/evaluation"
    os.makedirs(output_dir, exist_ok=True)
    
    evaluation_path = f"{output_dir}/evaluation.json"
    with open(evaluation_path, "w") as f:
        f.write(json.dumps(report_dict))
