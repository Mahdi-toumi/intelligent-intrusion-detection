import pandas as pd
import numpy as np
import os
import pickle
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns

def train_mlp_model():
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
        
    print(f"Training MLP (Neural Network) on {len(X_train)} samples...")
    # MLP with 2 hidden layers (50, 30), max_iter=50 for speed in demo (might need more)
    mlp = MLPClassifier(hidden_layer_sizes=(64, 32), activation='relu', solver='adam', 
                        max_iter=100, random_state=42, verbose=True, early_stopping=True)
    
    mlp.fit(X_train, y_train)
    
    print("Evaluating on Test set...")
    y_pred = mlp.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {acc:.4f}")
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=le.classes_))
    
    # Save Model
    model_path = os.path.join(models_dir, 'mlp_model.pkl')
    with open(model_path, 'wb') as f:
        pickle.dump(mlp, f)
    print(f"Model saved to {model_path}")
    
    # Save Confusion Matrix plot
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Reds', xticklabels=le.classes_, yticklabels=le.classes_)
    plt.xlabel('Predicted')
    plt.ylabel('Ground Truth')
    plt.title('Confusion Matrix - MLP')
    plt.tight_layout()
    plt.savefig(os.path.join('reports', 'figures', 'cm_mlp.png'))
    print("Confusion matrix saved to reports/figures/cm_mlp.png")

if __name__ == "__main__":
    train_mlp_model()
