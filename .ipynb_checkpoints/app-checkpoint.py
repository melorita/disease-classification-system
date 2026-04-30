from flask import Flask, request, jsonify, render_template, send_from_directory
from flask_cors import CORS
import joblib
import json
import pandas as pd
import os

app = Flask(__name__, static_folder='static', template_folder='templates')
CORS(app)

# Load model and symptoms
model = joblib.load('disease_model.pkl')
with open('symptoms.json', 'r') as f:
    symptoms_list = json.load(f)

@app.route('/')
def index():
    return send_from_directory('static', 'index.html')

@app.route('/static/<path:path>')
def serve_static(path):
    return send_from_directory('static', path)

@app.route('/api/symptoms', methods=['GET'])
def get_symptoms():
    return jsonify(symptoms_list)

@app.route('/api/predict', methods=['POST'])
def predict():
    data = request.json
    selected_symptoms = data.get('symptoms', [])
    
    if not selected_symptoms:
        return jsonify({'error': 'No symptoms provided'}), 400
        
    # Prepare input for the model
    input_data = {symptom: 0 for symptom in symptoms_list}
    for symptom in selected_symptoms:
        if symptom in input_data:
            input_data[symptom] = 1
            
    df = pd.DataFrame([input_data])
    
    # Predict
    prediction = model.predict(df)[0]
    
    # Optionally, get probabilities if it's not a strict decision tree or if probability is available
    probabilities = None
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(df)[0]
        prob_dict = {model.classes_[i]: probs[i] for i in range(len(model.classes_))}
        sorted_probs = sorted(prob_dict.items(), key=lambda x: x[1], reverse=True)[:3]
        probabilities = [{"disease": d, "probability": p} for d, p in sorted_probs if p > 0]
        
    return jsonify({
        'prediction': prediction,
        'probabilities': probabilities
    })

if __name__ == '__main__':
    # Make sure static directory exists
    os.makedirs('static', exist_ok=True)
    app.run(debug=True, port=5000)
