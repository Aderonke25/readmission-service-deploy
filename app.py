import pandas as pd
import numpy as np
import joblib
import json
import re
from flask import Flask, request, jsonify

# --- CONFIGURATION ---
MODEL_PATH = 'final_model.joblib'
FEATURES_PATH = 'model_features.joblib'

# --- LOAD ASSETS ---
try:
    # Load the trained XGBoost model
    model = joblib.load(MODEL_PATH)
    # Load the list of expected features (CRITICAL for prediction order)
    model_features = joblib.load(FEATURES_PATH)
    print("Model and features loaded successfully.")
except Exception as e:
    # If the app starts before the model is built, this handles it gracefully.
    print(f"Error loading model assets: {e}")
    model = None
    model_features = []

# --- HELPER FUNCTIONS (Pre-processing) ---

def map_diagnosis(code):
    """Maps ICD-9 codes to clinical categories."""
    if str(code).startswith('250'): return 'Diabetes'
    if str(code).startswith('V') or str(code).startswith('E'): return 'Other'
    
    try:
        code_num = float(code)
    except ValueError:
        return 'Other'
    
    if (390 <= code_num <= 459) or code_num == 785: return 'Circulatory'
    elif (460 <= code_num <= 519) or code_num == 786: return 'Respiratory'
    elif (520 <= code_num <= 579) or code_num == 787: return 'Digestive'
    elif (800 <= code_num <= 999): return 'Injury'
    elif (710 <= code_num <= 739): return code_num
    elif (580 <= code_num <= 629) or code_num == 788: return 'Genitourinary'
    elif (140 <= code_num <= 239): return 'Neoplasms'
    else: return 'Other'

def sanitize_features(col_name):
    """Preprocesses a single feature name for XGBoost compatibility."""
    col = re.sub('<', '_lt_', col_name)
    col = re.sub('>', '_gt_', col)
    col = re.sub(r'[\[\]\(\),]', '', col)
    return col

def preprocess_data(raw_data: dict, feature_list: list) -> pd.DataFrame:
    """Transforms raw patient data into the model's required feature vector."""
    
    # 1. Convert raw JSON dict to a Pandas DataFrame
    df = pd.DataFrame([raw_data])
    
    # 2. Re-apply necessary feature engineering (Age mapping)
    age_mapping = {
        '[0-10)': 5, '[10-20)': 15, '[20-30)': 25, '[30-40)': 35,
        '[40-50)': 45, '[50-60)': 55, '[60-70)': 65, '[70-80)': 75,
        '[80-90)': 85, '[90-100)': 95
    }
    df['age'] = df['age'].replace(age_mapping)

    # 3. Re-apply Diagnosis Grouping
    df['diag_1_group'] = df['diag_1'].apply(map_diagnosis)
    df['diag_2_group'] = df['diag_2'].apply(map_diagnosis)
    df['diag_3_group'] = df['diag_3'].apply(map_diagnosis)
    df = df.drop(columns=['diag_1', 'diag_2', 'diag_3'])
    
    # 4. Convert IDs to string
    ids_to_string = ['admission_type_id', 'discharge_disposition_id', 'admission_source_id']
    df[ids_to_string] = df[ids_to_string].astype(str)

    # 5. One-Hot Encoding (OHE)
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    df_ohe = pd.get_dummies(df, columns=categorical_cols, drop_first=True)
    
    # 6. Align Features to Model's Expectation
    final_df = pd.DataFrame(0, index=[0], columns=feature_list)
    
    for col in df_ohe.columns:
        sanitized_col = sanitize_features(col)
        if sanitized_col in final_df.columns:
            final_df[sanitized_col] = df_ohe[col].iloc[0]
            
    # CRITICAL: Ensure the feature order is exactly correct
    return final_df[feature_list]

# --- FLASK APP ---
app = Flask(__name__)

@app.route('/predict', methods=['POST'])
def predict():
    if not model or not model_features:
        return jsonify({"error": "Model assets not loaded"}), 500

    try:
        raw_data = request.json
        
        # Remove leakage columns if they were accidentally passed
        if 'patient_nbr' in raw_data:
            del raw_data['patient_nbr']
        if 'encounter_id' in raw_data:
            del raw_data['encounter_id']

        # Preprocess the data into the feature vector
        X_processed = preprocess_data(raw_data, model_features)
        
        # Make prediction
        prediction_proba = model.predict_proba(X_processed)[:, 1][0]
        prediction_class = int(prediction_proba > 0.5) 
        
        # Return the results
        return jsonify({
            "status": "success",
            "risk_score": float(f"{prediction_proba:.4f}"),
            "readmission_risk": "High" if prediction_class == 1 else "Low",
            "model_used": "XGBoost (AUC: 0.6817)"
        })

    except Exception as e:
        return jsonify({"error": str(e), "message": "Prediction failed during preprocessing or model inference."}), 400

@app.route('/', methods=['GET'])
def home():
    return "Readmission Prediction Service is running.", 200

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
