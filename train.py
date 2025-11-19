# train.py (Updated to load pre-processed data)

import pandas as pd
import joblib
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

# --- CONFIGURATION ---
MODEL_PATH = 'final_model.joblib'
FEATURES_PATH = 'model_features.joblib'
X_PATH = 'X_final.joblib' # New asset
Y_PATH = 'y_final.joblib' # New asset

RANDOM_STATE = 42
IMBALANCE_RATIO = 7.96 
BEST_PARAMS = {
    'n_estimators': 700, 
    'max_depth': 5, 
    'learning_rate': 0.01, 
    'gamma': 1
}

# --- MAIN PIPELINE ---

def train_pipeline():
    # 1. Load Pre-processed Data (CRITICAL FIX)
    try:
        X = joblib.load(X_PATH)
        y = joblib.load(Y_PATH)
    except FileNotFoundError:
        print(f"Error: {X_PATH} or {Y_PATH} not found. Ensure you ran the notebook cell to save them.")
        return

    # 2. Save Feature List (Still needed for deployment)
    joblib.dump(X.columns.tolist(), FEATURES_PATH)
    print(f"Feature list saved to {FEATURES_PATH}")

    # 3. Split Data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=RANDOM_STATE, stratify=y
    )
    print(f"Data split. Training on {X_train.shape[0]} samples.")

    # 4. Train Model
    final_xgb_model = xgb.XGBClassifier(
        objective='binary:logistic',
        eval_metric='logloss',
        use_label_encoder=False,
        random_state=RANDOM_STATE,
        scale_pos_weight=IMBALANCE_RATIO,
        **BEST_PARAMS
    )
    final_xgb_model.fit(X_train, y_train)
    
    # 5. Evaluate (Check for the correct AUC-ROC)
    y_pred_proba = final_xgb_model.predict_proba(X_test)[:, 1]
    auc_roc = roc_auc_score(y_test, y_pred_proba)
    print(f"Final Model AUC-ROC on Test Set: {auc_roc:.4f}")

    # 6. Save Model
    joblib.dump(final_xgb_model, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")

if __name__ == "__main__":
    train_pipeline()
