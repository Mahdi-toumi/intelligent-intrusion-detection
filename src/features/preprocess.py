import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler
import pickle

def preprocess_data():
    # Paths
    raw_dir = os.path.join("data", "raw")
    processed_dir = os.path.join("data", "processed")
    os.makedirs(processed_dir, exist_ok=True)
    
    train_path = os.path.join(raw_dir, "UNSW_NB15_training-set.csv")
    test_path = os.path.join(raw_dir, "UNSW_NB15_testing-set.csv")
    
    if not os.path.exists(train_path) or not os.path.exists(test_path):
        print("Error: Raw data not found.")
        return

    print("Loading data...")
    # Note: The file names in the dataset are sometimes confusing. 
    # Usually 'training-set.csv' is the Training set and 'testing-set.csv' is the Test set.
    # We will load them as such.
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    
    print(f"Original Train shape: {train_df.shape}")
    print(f"Original Test shape: {test_df.shape}")

    # Drop 'id' if it exists
    if 'id' in train_df.columns:
        train_df.drop('id', axis=1, inplace=True)
    if 'id' in test_df.columns:
        test_df.drop('id', axis=1, inplace=True)

    # Separate features and targets
    # 'label' is binary (0/1), 'attack_cat' is multi-class
    target_cols = ['attack_cat', 'label']
    
    # Identify categorical columns
    # We exclude target columns from features
    cat_cols = train_df.select_dtypes(include=['object']).columns.tolist()
    cat_cols = [c for c in cat_cols if c not in target_cols]
    
    num_cols = train_df.select_dtypes(include=['int64', 'float64']).columns.tolist()
    num_cols = [c for c in num_cols if c not in target_cols]
    
    print(f"Categorical columns: {cat_cols}")
    print(f"Numerical columns: {len(num_cols)}")

    # Handle Categorical Data
    # We will use LabelEncoding for simplicity in this baseline, 
    # but OneHotEncoding is often better for some models. 
    # However, for high cardinality (like 'service'), LabelEncoding is often used in IDS papers.
    # Let's use LabelEncoding to keep dimensionality low for now.
    
    # We need to fit the encoder on combined data to handle labels seen in validation/test but not train (if any),
    # or handle unknown labels.
    for col in cat_cols:
        le = LabelEncoder()
        # combine to fit
        combined = pd.concat([train_df[col], test_df[col]], axis=0).astype(str)
        le.fit(combined)
        
        train_df[col] = le.transform(train_df[col].astype(str))
        test_df[col] = le.transform(test_df[col].astype(str))
    
    # Encode 'attack_cat' for multi-class classification
    # Note: 'attack_cat' might have slightly different string representations (e.g. 'Backdoor' vs 'Backdoors')
    # We should normalize them.
    train_df['attack_cat'] = train_df['attack_cat'].str.strip()  # basic cleaning
    test_df['attack_cat'] = test_df['attack_cat'].str.strip()
    
    le_cat = LabelEncoder()
    combined_cat = pd.concat([train_df['attack_cat'], test_df['attack_cat']], axis=0).astype(str)
    le_cat.fit(combined_cat)
    
    train_df['attack_cat_encoded'] = le_cat.transform(train_df['attack_cat'].astype(str))
    test_df['attack_cat_encoded'] = le_cat.transform(test_df['attack_cat'].astype(str))
    
    # Save the label encoder classes
    with open(os.path.join(processed_dir, 'label_encoder_attack_cat.pkl'), 'wb') as f:
        pickle.dump(le_cat, f)
        
    # Scaling Numerical Features
    # Fit on Train, Transform Test
    scaler = MinMaxScaler()
    train_df[num_cols] = scaler.fit_transform(train_df[num_cols])
    test_df[num_cols] = scaler.transform(test_df[num_cols])
    
    # Save scaler
    with open(os.path.join(processed_dir, 'scaler.pkl'), 'wb') as f:
        pickle.dump(scaler, f)

    # Save processed data
    # We'll save as pickle for fast loading and preserving types
    train_df.to_pickle(os.path.join(processed_dir, 'train_processed.pkl'))
    test_df.to_pickle(os.path.join(processed_dir, 'test_processed.pkl'))
    
    print("Preprocessing complete.")
    print(f"Saved processed data to {processed_dir}")
    print("Classes in attack_cat:", le_cat.classes_)

if __name__ == "__main__":
    preprocess_data()
