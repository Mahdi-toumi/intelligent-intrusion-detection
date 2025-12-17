import pandas as pd
import numpy as np
import os
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns

def train_baseline_model():
    processed_dir = os.path.join("data", "processed")
    models_dir = os.path.join("models")
    os.makedirs(models_dir, exist_ok=True)
    
    print("Loading processed data...")
    train_df = pd.read_pickle(os.path.join(processed_dir, 'train_processed.pkl'))
    test_df = pd.read_pickle(os.path.join(processed_dir, 'test_processed.pkl'))
    
    # We will use 'attack_cat_encoded' for Multi-class classification
    # or 'label' for Binary. 
    # Let's start with Multi-class as it's more interesting, but Binary is requested too.
    # The user asked to "Detect different families of attacks", implying Multi-class.
    
    target_col = 'attack_cat_encoded'
    drop_cols = ['attack_cat', 'attack_cat_encoded', 'label']
    
    X_train = train_df.drop(columns=drop_cols)
    y_train = train_df[target_col]
    
    X_test = test_df.drop(columns=drop_cols)
    y_test = test_df[target_col]
    
    # Load label encoder to decode classes later if needed
    with open(os.path.join(processed_dir, 'label_encoder_attack_cat.pkl'), 'rb') as f:
        le = pickle.load(f)
        
    print(f"Training Random Forest on {len(X_train)} samples with {X_train.shape[1]} features...")
    print(f"Target classes: {le.classes_}")
    
    rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    
    print("Evaluating on Test set...")
    y_pred = rf.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {acc:.4f}")
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=le.classes_))
    
    # Save Model
    model_path = os.path.join(models_dir, 'random_forest_baseline.pkl')
    with open(model_path, 'wb') as f:
        pickle.dump(rf, f)
    print(f"Model saved to {model_path}")
    
    # Save Confusion Matrix plot
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=le.classes_, yticklabels=le.classes_)
    plt.xlabel('Predicted')
    plt.ylabel('Ground Truth')
    plt.title('Confusion Matrix - Random Forest')
    plt.tight_layout()
    plt.savefig(os.path.join('reports', 'figures', 'cm_random_forest.png'))
    print("Confusion matrix saved to reports/figures/cm_random_forest.png")

if __name__ == "__main__":
    train_baseline_model()
