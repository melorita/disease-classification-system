import pandas as pd
import numpy as np
import joblib
import json
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, f1_score

def load_and_clean_data(file_path):
    print("Loading dataset...")
    # Read the dataset
    with open(file_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
        
    data = []
    all_symptoms_set = set()
    
    for line in lines:
        line = line.strip()
        if not line or line.startswith('Source') or line.startswith('---'):
            continue
        parts = [p.strip() for p in line.split(',')]
        if len(parts) < 2:
            continue
            
        disease = parts[0]
        symptoms = [p for p in parts[1:] if p]
        
        if not disease or not symptoms:
            continue
            
        data.append({
            'Disease': disease,
            'Symptoms': symptoms
        })
        for s in symptoms:
            all_symptoms_set.add(s)
            
    print(f"Found {len(data)} records.")
    
    # One-hot encoding using MultiLabelBinarizer for efficiency
    print("One-hot encoding symptoms...")
    from sklearn.preprocessing import MultiLabelBinarizer
    
    mlb = MultiLabelBinarizer()
    symptoms_list = [row['Symptoms'] for row in data]
    encoded_symptoms = mlb.fit_transform(symptoms_list)
    
    all_symptoms = list(mlb.classes_)
    df = pd.DataFrame(encoded_symptoms, columns=all_symptoms)
    
    # Label encode the target disease
    y_raw = [row['Disease'] for row in data]
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y_raw)
    
    print(f"Total unique symptoms found: {len(all_symptoms)}")
    
    return df, y, all_symptoms, label_encoder

def train_and_evaluate(df, y, num_classes):
    print("Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(df, y, test_size=0.2, random_state=42)
    
    print("Building TensorFlow Model...")
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(X_train.shape[1],)),
        tf.keras.layers.Dense(128, activation='relu'),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dense(num_classes, activation='softmax')
    ])
    
    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    
    print("Training Model...")
    model.fit(X_train, y_train, epochs=30, batch_size=32, validation_split=0.2, verbose=1)
    
    print("Evaluating Model...")
    y_pred_probs = model.predict(X_test)
    y_pred = np.argmax(y_pred_probs, axis=1)
    
    f1 = f1_score(y_test, y_pred, average='weighted')
    report = classification_report(y_test, y_pred)
    
    print(f"TensorFlow NN F1 Score: {f1:.4f}")
    
    results = {
        'TensorFlow NN': {
            'f1_score': f1,
            'report': report
        }
    }
    
    return model, "TensorFlow NN", results

def main():
    dataset_path = 'dataset.csv'
    df, y, all_symptoms, label_encoder = load_and_clean_data(dataset_path)
    
    num_classes = len(label_encoder.classes_)
    best_model, best_model_name, results = train_and_evaluate(df, y, num_classes)
    
    print("Saving best model, label encoder, and symptoms list...")
    # Save the Keras model
    best_model.save('disease_model.keras')
    
    # Save the Label Encoder
    joblib.dump(label_encoder, 'label_encoder.pkl')
    
    with open('symptoms.json', 'w') as f:
        json.dump(all_symptoms, f)
        
    with open('model_metrics.txt', 'w') as f:
        f.write(f"Best Model: {best_model_name}\n\n")
        for name, metrics in results.items():
            f.write(f"--- {name} ---\n")
            f.write(f"F1 Score: {metrics['f1_score']:.4f}\n")
            f.write(f"Classification Report:\n{metrics['report']}\n\n")
            
    print("Training complete! Run 'python app.py' to start the interface.")

if __name__ == '__main__':
    main()
