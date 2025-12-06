import pandas as pd, numpy as np, os, joblib, time
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# here in this code data being split into training and validation 
# getting scalar (StandardScalar) values which is basically getting mean as 0 and unit variance, do this so no one feature dominates due to scale. 
PATH_CSV = "C:/Users/aksha/python/CyberSec Project/ember_train.csv" 
TEST_SIZE = 0.2
RANDOM_STATE = 42
ARTIFACT_DIR = 'artifacts_full'
os.makedirs(ARTIFACT_DIR, exist_ok=True)

if not os.path.exists(PATH_CSV):
    print(f"ERROR: {PATH_CSV} not found. Upload the CSV or change PATH_CSV. Exiting cell.")
else:
    print("Loading:", PATH_CSV)
    df = pd.read_csv(PATH_CSV)
    if 'label' not in df.columns:
        raise ValueError('CSV must contain a column named "label" with 0/1 values.')
    X_df = df.drop(columns=['label'])
    y = df['label'].values
    N_FEATURES = X_df.shape[1]
    print('Loaded data shape:', X_df.shape)
    # Basic scaler
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_df.values.astype('float32'))
    X_train, X_val, y_train, y_val = train_test_split(X_scaled, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)
    print('Train shape:', X_train.shape, 'Val shape:', X_val.shape)
    joblib.dump(scaler, os.path.join(ARTIFACT_DIR,'scaler.joblib'))
    print('Saved scaler to', os.path.join(ARTIFACT_DIR,'scaler.joblib'))
