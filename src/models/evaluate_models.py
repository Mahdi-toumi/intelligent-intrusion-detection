import pandas as pd
import numpy as np
import os
import pickle
import tensorflow as tf
from sklearn.metrics import classification_report, accuracy_score, roc_curve, auc, confusion_matrix
from sklearn.preprocessing import label_binarize
import matplotlib.pyplot as plt
import seaborn as sns

def add_noise(X, noise_level=0.05):
    """Add Gaussian noise to the features."""
    noise = np.random.normal(0, noise_level, X.shape)
    return X + noise

def plot_multiclass_roc(y_test, y_score, n_classes, class_names, model_name):
    # Compute ROC curve and ROC area for each class
    fpr = dict()
    tpr = dict()
    roc_auc = dict()
    
    # Binarize y_test for ROC
    y_test_bin = label_binarize(y_test, classes=range(n_classes))
    
    # Check if y_score is already appropriate (proba)
    # If y_score shape is (n_samples, n_classes), good.
    
    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(y_test_bin[:, i], y_score[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])

    # Compute micro-average ROC curve and ROC area
    fpr["micro"], tpr["micro"], _ = roc_curve(y_test_bin.ravel(), y_score.ravel())
    roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])

    # Plot
    plt.figure(figsize=(10, 8))
    plt.plot(fpr["micro"], tpr["micro"],
             label='micro-average ROC curve (area = {0:0.2f})'
                   ''.format(roc_auc["micro"]),
             color='deeppink', linestyle=':', linewidth=4)

    colors = plt.cm.get_cmap('tab10', n_classes)
    for i in range(n_classes):
        plt.plot(fpr[i], tpr[i], color=colors(i), lw=2,
                 label='ROC curve of class {0} (area = {1:0.2f})'
                 ''.format(class_names[i], roc_auc[i]))

    plt.plot([0, 1], [0, 1], 'k--', lw=2)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'Receiver Operating Characteristic - {model_name}')
    plt.legend(loc="lower right")
    plt.savefig(f'reports/figures/roc_{model_name}.png')
    plt.close()
    return roc_auc["micro"]

def evaluate_and_test_robustness():
    processed_dir = os.path.join("data", "processed")
    models_dir = os.path.join("models")
    reports_dir = os.path.join("reports", "figures")
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(reports_dir, exist_ok=True)
    
    print("Loading data...")
    test_df = pd.read_pickle(os.path.join(processed_dir, 'test_processed.pkl'))
    
    # Load label encoder
    with open(os.path.join(processed_dir, 'label_encoder_attack_cat.pkl'), 'rb') as f:
        le = pickle.load(f)
    class_names = le.classes_
    n_classes = len(class_names)
    
    target_col = 'attack_cat_encoded'
    drop_cols = ['attack_cat', 'attack_cat_encoded', 'label']
    
    X_test = test_df.drop(columns=drop_cols).values
    y_test = test_df[target_col].values
    
    # Models to evaluate
    models_to_eval = {
        'RandomForest': 'random_forest_baseline.pkl',
        'XGBoost': 'xgboost_model.pkl',
        'CNN': 'cnn_model.h5'
    }
    
    results = {}
    
    for name, filename in models_to_eval.items():
        print(f"\n--- Evaluating {name} ---")
        path = os.path.join(models_dir, filename)
        
        if not os.path.exists(path):
            print(f"Model {name} not found, skipping.")
            continue
            
        # Load Model
        if filename.endswith('.pkl'):
            with open(path, 'rb') as f:
                model = pickle.load(f)
            # Predict Probas
            y_score = model.predict_proba(X_test)
            y_pred = model.predict(X_test)
        else:
            # Keras model
            from tensorflow.keras.models import load_model
            model = load_model(path)
            y_score = model.predict(X_test)
            y_pred = np.argmax(y_score, axis=1)
            
        # 1. Standard Metrics
        acc = accuracy_score(y_test, y_pred)
        print(f"Accuracy: {acc:.4f}")
        
        # 2. ROC Curve
        print("Generating ROC Curve...")
        micro_auc = plot_multiclass_roc(y_test, y_score, n_classes, class_names, name)
        print(f"Micro-Average AUC: {micro_auc:.4f}")
        
        # 3. Robustness Test (Noise)
        print("Running Robustness Test (Noise Injection)...")
        noise_levels = [0.01, 0.05, 0.1, 0.2]
        robustness_scores = []
        
        for nl in noise_levels:
            X_test_noisy = add_noise(X_test, noise_level=nl)
            
            if filename.endswith('.pkl'):
                y_pred_noisy = model.predict(X_test_noisy)
            else:
                y_pred_noisy = np.argmax(model.predict(X_test_noisy), axis=1)
                
            acc_noisy = accuracy_score(y_test, y_pred_noisy)
            robustness_scores.append(acc_noisy)
            print(f"  Noise {nl}: Accuracy = {acc_noisy:.4f}")
            
        results[name] = {
            'Accuracy': acc,
            'AUC': micro_auc,
            'Robustness': robustness_scores
        }

    # Save summary
    with open(os.path.join('reports', 'evaluation_summary.pkl'), 'wb') as f:
        pickle.dump(results, f)
        
    print("\nEvaluation Complete.")
    print("Results Summary:")
    print(results)

if __name__ == "__main__":
    evaluate_and_test_robustness()
