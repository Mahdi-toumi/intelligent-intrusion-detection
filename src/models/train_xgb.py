import pandas as pd
import numpy as np
import os
import pickle
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns

def train_xgb_model():
    processed_dir = os.path.join("data", "processed")
    models_dir = os.path.join("models")
    os.makedirs(models_dir, exist_ok=True)
    
    print("Loading processed data...")
    train_df = pd.read_pickle(os.path.join(processed_dir, 'train_processed.pkl'))
    test_df = pd.read_pickle(os.path.join(processed_dir, 'test_processed.pkl'))
    
    target_col = 'attack_cat_encoded'
    drop_cols = ['attack_cat', 'attack_cat_encoded', 'label']
    
    X_train = train_df.drop(columns=drop_cols)
    y_train = train_df[target_col]
    
    X_test = test_df.drop(columns=drop_cols)
    y_test = test_df[target_col]
    
    # Load label encoder
    with open(os.path.join(processed_dir, 'label_encoder_attack_cat.pkl'), 'rb') as f:
        le = pickle.load(f)
        
    print(f"Training XGBoost on {len(X_train)} samples...")
    # XGBoost for multi-class
    xgb = XGBClassifier(n_estimators=100, learning_rate=0.1, max_depth=6, 
                        objective='multi:softmax', num_class=len(le.classes_), 
                        n_jobs=-1, random_state=42)
    
    xgb.fit(X_train, y_train)
    
    print("Evaluating on Test set...")
    y_pred = xgb.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {acc:.4f}")
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=le.classes_))
    
    # Save Model
    model_path = os.path.join(models_dir, 'xgboost_model.pkl')
    with open(model_path, 'wb') as f:
        pickle.dump(xgb, f)
    print(f"Model saved to {model_path}")
    
    # Save Confusion Matrix plot
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', xticklabels=le.classes_, yticklabels=le.classes_)
    plt.xlabel('Predicted')
    plt.ylabel('Ground Truth')
    plt.title('Confusion Matrix - XGBoost')
    plt.tight_layout()
    plt.savefig(os.path.join('reports', 'figures', 'cm_xgboost.png'))
    print("Confusion matrix saved to reports/figures/cm_xgboost.png")

if __name__ == "__main__":
    train_xgb_model()
