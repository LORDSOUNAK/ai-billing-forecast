import argparse
import json
import os
import pandas as pd
import xgboost as xgb

def parse_args():
    parser = argparse.ArgumentParser()
    # XGBoost hyperparams specific to block prediction (imbalanced classes)
    parser.add_argument("--max_depth", type=int, default=6)
    parser.add_argument("--eta", type=float, default=0.05)
    parser.add_argument("--objective", type=str, default="binary:logistic")
    parser.add_argument("--num_round", type=int, default=300)
    parser.add_argument("--scale_pos_weight", type=float, default=5.0) # Assume highly imbalanced
    
    # SageMaker environment variables
    parser.add_argument("--model-dir", type=str, default=os.environ.get("SM_MODEL_DIR", "/opt/ml/model"))
    parser.add_argument("--train", type=str, default=os.environ.get("SM_CHANNEL_TRAIN", "/opt/ml/input/data/train"))
    parser.add_argument("--validation", type=str, default=os.environ.get("SM_CHANNEL_VALIDATION", "/opt/ml/input/data/validation"))
    return parser.parse_args()

def main():
    args = parse_args()
    
    # Target: `blocked_next_month` (binary)
    # Important features: Payment delays, dunning level, overdue ratio, credit limit utilization
    train_data = pd.read_csv(os.path.join(args.train, "train.csv"), header=None)
    val_data = pd.read_csv(os.path.join(args.validation, "validation.csv"), header=None)
    
    X_train = train_data.iloc[:, 1:]
    y_train = train_data.iloc[:, 0]
    X_val = val_data.iloc[:, 1:]
    y_val = val_data.iloc[:, 0]
    
    dtrain = xgb.DMatrix(X_train, label=y_train)
    dval = xgb.DMatrix(X_val, label=y_val)
    
    params = {
        "max_depth": args.max_depth,
        "eta": args.eta,
        "objective": args.objective,
        "eval_metric": ["aucpr", "logloss"],
        "scale_pos_weight": args.scale_pos_weight,
    }
    
    watchlist = [(dtrain, "train"), (dval, "validation")]
    
    print(f"Training XGBoost Billing Block Model with params: {params}")
    model = xgb.train(
        params=params,
        dtrain=dtrain,
        num_boost_round=args.num_round,
        evals=watchlist,
        early_stopping_rounds=30
    )
    
    # Save the model
    model_path = os.path.join(args.model_dir, "xgboost-block-model.json")
    model.save_model(model_path)
    print(f"Model saved at {model_path}")
    
    # Feature importance logging
    importance = model.get_score(importance_type='gain')
    print(f"Feature importance: {json.dumps(importance)}")

if __name__ == "__main__":
    main()
