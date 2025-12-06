# Train a LightGBM baseline detector (function so we can retrain in loop)
import os, joblib
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, precision_recall_fscore_support
import os, joblib, lightgbm as lgb
import pandas as pd
from sklearn.metrics import roc_auc_score, classification_report
from sklearn.model_selection import train_test_split
import numpy as np

# === Load data ===
PATH_CSV = "C:/Users/aksha/python/CyberSec Project/ember_train.csv"
ARTIFACT_DIR = "artifacts_full"
MODEL_PATH = os.path.join(ARTIFACT_DIR, "lgb_model_round0.joblib")

print("Loading data...")
df = pd.read_csv(PATH_CSV)

if 'label' not in df.columns:
    raise ValueError('CSV must contain a column named "label" with 0/1 values.')

X_df = df.drop(columns=['label'])
y = df['label']

# === Load scaler ===
scaler_path = os.path.join(ARTIFACT_DIR, "scaler.joblib")
if not os.path.exists(scaler_path):
    raise FileNotFoundError(f"Scaler not found at {scaler_path}")

print("Loading scaler from:", scaler_path)
scaler = joblib.load(scaler_path)

# === Apply scaler ===
X_scaled = scaler.transform(X_df.values.astype("float32"))

# === Train/validation split ===
X_train, X_val, y_train, y_val = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

def train_lightgbm(X_tr, y_tr, X_val_local, y_val_local, params=None, num_boost_round=300, save_path=None):
    if params is None:
        params = {
            'objective': 'binary',
            'learning_rate': 0.05,
            'num_leaves': 128,
            'random_state': 42
        }

    # Initialize LGBMClassifier
    lgbm = lgb.LGBMClassifier(
        n_estimators=num_boost_round,
        learning_rate=params.get('learning_rate', 0.05),
        num_leaves=params.get('num_leaves', 128),
        objective='binary',
        random_state=params.get('random_state', 42)
    )

    # Callbacks for early stopping and suppressing output
    callbacks = [
        lgb.early_stopping(stopping_rounds=30), #so after 30 consecutive rounds if there is no improvement in validation set then training stops 
        lgb.log_evaluation(period=0)
    ]

    # Train the model using callbacks
    lgbm.fit(
        X_tr, y_tr,
        eval_set=[(X_val_local, y_val_local)],
        callbacks=callbacks
    )

    # Predictions
    preds = lgbm.predict_proba(X_val_local)[:, 1]
    preds_label = (preds > 0.5).astype(int)

    # Compute metrics
    auc = roc_auc_score(y_val_local, preds)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_val_local, preds_label, average='binary', zero_division=0
    )

    print(f'Val AUC: {auc:.4f}  P: {prec:.4f}  R: {rec:.4f}  F1: {f1:.4f}')

    # Save model 
    if save_path:
        joblib.dump(lgbm, save_path)
        print(f'Saved LightGBM model to: {save_path}')

    return lgbm, {'auc': auc, 'prec': prec, 'rec': rec, 'f1': f1}
    
bst, metrics = train_lightgbm(
    X_train, y_train, X_val, y_val,
    num_boost_round=500,
    save_path=MODEL_PATH
)

os.makedirs("artifacts_full", exist_ok=True)

np.save("artifacts_full/X_train.npy", X_train)
np.save("artifacts_full/y_train.npy", y_train)
np.save("artifacts_full/X_val.npy", X_val)
np.save("artifacts_full/y_val.npy", y_val)

print("✅ Saved training/validation splits to artifacts_full/")
