import pandas as pd
import numpy as np
import joblib
import json
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score

def load_and_clean_data(file_path):
    print("Loading dataset...")
    # Read the dataset
    with open(file_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
        
    # The first few lines might be headers or source links
    # Also rows have varying number of symptoms, followed by commas.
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
        symptoms = [p for p in parts[1:] if p] # filter out empty strings
        
        if not disease or not symptoms:
            continue
            
        data.append({
            'Disease': disease,
            'Symptoms': symptoms
        })
        for s in symptoms:
            all_symptoms_set.add(s)
            
    all_symptoms = sorted(list(all_symptoms_set))
    
    print(f"Found {len(data)} records and {len(all_symptoms)} unique symptoms.")
    
    # One-hot encoding
    print("One-hot encoding symptoms...")
    encoded_data = []
    labels = []
    
    for row in data:
        encoded_row = {symptom: 0 for symptom in all_symptoms}
        for symptom in row['Symptoms']:
            encoded_row[symptom] = 1
            
        encoded_data.append(encoded_row)
        labels.append(row['Disease'])
        
    df = pd.DataFrame(encoded_data)
    y = pd.Series(labels)
    
    return df, y, all_symptoms

def train_and_evaluate(df, y):
    print("Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(df, y, test_size=0.2, random_state=42)
    
    models = {
        'Decision Tree': DecisionTreeClassifier(random_state=42),
        'Random Forest': RandomForestClassifier(random_state=42),
        'KNN': KNeighborsClassifier()
    }
    
    best_model_name = None
    best_model = None
    best_score = 0
    
    results = {}
    
    for name, model in models.items():
        print(f"\nTraining {name}...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
        f1 = f1_score(y_test, y_pred, average='weighted')
        cm = confusion_matrix(y_test, y_pred)
        report = classification_report(y_test, y_pred)
        
        results[name] = {
            'f1_score': f1,
            'confusion_matrix': cm.tolist(),
            'report': report
        }
        
        print(f"{name} F1 Score: {f1:.4f}")
        
        if f1 > best_score:
            best_score = f1
            best_model = model
            best_model_name = name
            
    print(f"\nBest Model: {best_model_name} with F1 Score: {best_score:.4f}")
    
    return best_model, best_model_name, results

def main():
    dataset_path = 'dataset.csv'
    df, y, all_symptoms = load_and_clean_data(dataset_path)
    
    best_model, best_model_name, results = train_and_evaluate(df, y)
    
    print("Saving best model and symptoms list...")
    joblib.dump(best_model, 'disease_model.pkl')
    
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
