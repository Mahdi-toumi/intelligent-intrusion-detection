import pandas as pd
import numpy as np
import os
import pickle
from sklearn.model_selection import RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

def optimize_hyperparameters():
    processed_dir = os.path.join("data", "processed")
    
    print("Loading processed data for optimization...")
    train_df = pd.read_pickle(os.path.join(processed_dir, 'train_processed.pkl'))
    test_df = pd.read_pickle(os.path.join(processed_dir, 'test_processed.pkl'))
    
    # Sampling for speed (10% of data)
    train_df_sample = train_df.sample(frac=0.1, random_state=42)
    
    target_col = 'attack_cat_encoded'
    drop_cols = ['attack_cat', 'attack_cat_encoded', 'label']
    
    X_train = train_df_sample.drop(columns=drop_cols)
    y_train = train_df_sample[target_col]
    
    X_test = test_df.drop(columns=drop_cols)
    y_test = test_df[target_col]
    
    print(f"Optimizing Random Forest on sample of {len(X_train)} instances...")
    
    # Parameter grid
    param_grid = {
        'n_estimators': [100, 200],
        'max_depth': [None, 10, 20],
        'min_samples_split': [2, 5],
        'min_samples_leaf': [1, 2]
    }
    
    rf = RandomForestClassifier(random_state=42, n_jobs=-1)
    
    # Randomized Search
    rf_random = RandomizedSearchCV(estimator=rf, param_distributions=param_grid, 
                                   n_iter=10, cv=3, verbose=2, random_state=42, n_jobs=-1)
    
    rf_random.fit(X_train, y_train)
    
    print("Best parameters found:")
    print(rf_random.best_params_)
    
    best_rf = rf_random.best_estimator_
    
    print("Evaluating best model on full Test set...")
    y_pred = best_rf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Test Accuracy: {acc:.4f}")
    
    # Save optimized model
    with open(os.path.join('models', 'rf_optimized.pkl'), 'wb') as f:
        pickle.dump(best_rf, f)
    print("Optimized model saved.")

if __name__ == "__main__":
    optimize_hyperparameters()
