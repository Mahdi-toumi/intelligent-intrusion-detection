import pandas as pd
import numpy as np
import os
import pickle
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv1D, MaxPooling1D, Flatten, LSTM, Dropout, Reshape
from tensorflow.keras.utils import to_categorical
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score
import matplotlib.pyplot as plt

def load_data():
    processed_dir = os.path.join("data", "processed")
    train_df = pd.read_pickle(os.path.join(processed_dir, 'train_processed.pkl'))
    test_df = pd.read_pickle(os.path.join(processed_dir, 'test_processed.pkl'))
    
    target_col = 'attack_cat_encoded'
    drop_cols = ['attack_cat', 'attack_cat_encoded', 'label']
    
    X_train = train_df.drop(columns=drop_cols).values
    y_train = train_df[target_col].values
    
    X_test = test_df.drop(columns=drop_cols).values
    y_test = test_df[target_col].values
    
    # Load label encoder for classes count
    with open(os.path.join(processed_dir, 'label_encoder_attack_cat.pkl'), 'rb') as f:
        le = pickle.load(f)
        
    num_classes = len(le.classes_)
    y_train_cat = to_categorical(y_train, num_classes)
    y_test_cat = to_categorical(y_test, num_classes)
    
    return X_train, y_train_cat, X_test, y_test_cat, le.classes_

def build_cnn(input_shape, num_classes):
    model = Sequential()
    # Reshape input to be [samples, features, 1] for 1D CNN
    model.add(Reshape((input_shape[0], 1), input_shape=input_shape))
    model.add(Conv1D(filters=32, kernel_size=3, activation='relu', padding='same'))
    model.add(MaxPooling1D(pool_size=2))
    model.add(Conv1D(filters=64, kernel_size=3, activation='relu', padding='same'))
    model.add(MaxPooling1D(pool_size=2))
    model.add(Flatten())
    model.add(Dense(128, activation='relu'))
    model.add(Dropout(0.5))
    model.add(Dense(num_classes, activation='softmax'))
    
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

def build_lstm(input_shape, num_classes):
    model = Sequential()
    # Reshape for LSTM: [samples, time_steps, features]
    # Here we treat the feature vector as a sequence of length 1 with N features, usually not ideal for LSTM but common prompt interp
    # OR treat N features as time steps with 1 feature. Let's do N steps of 1 feature.
    model.add(Reshape((input_shape[0], 1), input_shape=input_shape))
    model.add(LSTM(64, return_sequences=False))
    model.add(Dropout(0.5))
    model.add(Dense(num_classes, activation='softmax'))
    
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

def train_dl_models():
    X_train, y_train, X_test, y_test, class_names = load_data()
    input_shape = (X_train.shape[1],)
    num_classes = len(class_names)
    
    models_dir = os.path.join("models")
    os.makedirs(models_dir, exist_ok=True)
    
    # --- CNN ---
    print("\nTraining CNN (1D)...")
    cnn = build_cnn(input_shape, num_classes)
    cnn.fit(X_train, y_train, epochs=5, batch_size=64, validation_split=0.1, verbose=1)
    
    print("Evaluating CNN...")
    y_pred_cnn = cnn.predict(X_test)
    y_pred_cnn_classes = np.argmax(y_pred_cnn, axis=1)
    y_test_classes = np.argmax(y_test, axis=1)
    
    acc_cnn = accuracy_score(y_test_classes, y_pred_cnn_classes)
    print(f"CNN Accuracy: {acc_cnn:.4f}")
    cnn.save(os.path.join(models_dir, 'cnn_model.h5'))
    
    # --- LSTM ---
    print("\nTraining LSTM...")
    lstm = build_lstm(input_shape, num_classes)
    lstm.fit(X_train, y_train, epochs=5, batch_size=64, validation_split=0.1, verbose=1)
    
    print("Evaluating LSTM...")
    y_pred_lstm = lstm.predict(X_test)
    y_pred_lstm_classes = np.argmax(y_pred_lstm, axis=1)
    
    acc_lstm = accuracy_score(y_test_classes, y_pred_lstm_classes)
    print(f"LSTM Accuracy: {acc_lstm:.4f}")
    lstm.save(os.path.join(models_dir, 'lstm_model.h5'))

if __name__ == "__main__":
    train_dl_models()
