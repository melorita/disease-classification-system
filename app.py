import streamlit as st
import pandas as pd
import joblib
import json
import tensorflow as tf

# Set page config for a premium look
st.set_page_config(
    page_title="MediPredict | Smart Diagnosis",
    page_icon="🩺",
    layout="centered"
)

# Custom CSS for enhanced aesthetics
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;800&display=swap');
    
    /* Main background */
    .stApp {
        background-color: #050505;
        background-image: radial-gradient(circle at 50% 0%, #1e1b4b 0%, #050505 50%);
        color: #e2e8f0;
        font-family: 'Inter', sans-serif;
    }
    
    /* Headers */
    h1 {
        background: linear-gradient(to right, #818cf8, #c084fc, #e879f9);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
        text-align: center;
        padding-bottom: 20px;
        letter-spacing: -0.02em;
    }
    
    /* Subheaders */
    h2, h3 {
        color: #f1f5f9;
        font-weight: 600;
    }

    /* Cards for results */
    .result-card {
        background: rgba(15, 23, 42, 0.6);
        border: 1px solid rgba(139, 92, 246, 0.2);
        border-radius: 20px;
        padding: 30px;
        text-align: left;
        box-shadow: 0 0 40px -10px rgba(139, 92, 246, 0.15);
        backdrop-filter: blur(12px);
        margin-top: 20px;
        transition: transform 0.3s ease, box-shadow 0.3s ease;
    }
    
    .result-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 0 50px -10px rgba(139, 92, 246, 0.3);
        border: 1px solid rgba(139, 92, 246, 0.4);
    }
    
    .disease-name {
        color: #34d399;
        font-size: 2.5rem;
        font-weight: 800;
        margin-bottom: 10px;
    }
    
    .disclaimer {
        color: #fca5a5;
        font-size: 0.9rem;
        margin-top: 20px;
        background: rgba(239, 68, 68, 0.1);
        border-left: 4px solid #ef4444;
        padding: 15px;
        border-radius: 0 12px 12px 0;
        text-align: left;
    }
    
    /* Button styling */
    div.stButton > button {
        background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%);
        color: white;
        border: none;
        border-radius: 12px;
        padding: 10px 24px;
        font-weight: 600;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(99, 102, 241, 0.4);
    }
    
    div.stButton > button:hover {
        transform: scale(1.02);
        box-shadow: 0 8px 25px rgba(99, 102, 241, 0.6);
    }
    
    /* Input elements */
    .stMultiSelect div[data-baseweb="select"] {
        background-color: rgba(30, 41, 59, 0.5);
        border: 1px solid rgba(139, 92, 246, 0.3);
        border-radius: 12px;
    }
    
    .ai-badge {
        display: inline-block;
        background: rgba(139, 92, 246, 0.15);
        color: #c084fc;
        padding: 6px 14px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        border: 1px solid rgba(139, 92, 246, 0.3);
        margin-bottom: 15px;
        box-shadow: 0 0 15px rgba(139, 92, 246, 0.2);
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model_and_symptoms():
    model = tf.keras.models.load_model('disease_model.keras')
    label_encoder = joblib.load('label_encoder.pkl')
    with open('symptoms.json', 'r') as f:
        symptoms_list = json.load(f)
    return model, label_encoder, symptoms_list

def format_symptom(symptom):
    return symptom.replace('_', ' ').title()

def main():
    if 'started' not in st.session_state:
        st.session_state.started = False

    if not st.session_state.started:
        st.markdown("<div style='text-align: center;'><span class='ai-badge'>Neural Network Powered</span></div>", unsafe_allow_html=True)
        st.markdown("<h1 style='font-size: 4.5rem; margin-top: 10px; margin-bottom: 0;'>MediPredict</h1>", unsafe_allow_html=True)
        st.markdown("<p style='text-align: center; color: #a5b4fc; font-size: 1.2rem; font-weight: 300; margin-top: -10px;'>Next-Generation Health Diagnostics</p>", unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)
        
        st.markdown("""
        <div style="background: rgba(15, 23, 42, 0.6); border-radius: 20px; padding: 40px; text-align: center; border: 1px solid rgba(139, 92, 246, 0.2); box-shadow: 0 0 40px -10px rgba(139, 92, 246, 0.15); backdrop-filter: blur(12px); transition: all 0.3s ease;">
            <div style="display: flex; justify-content: center; margin-bottom: 20px;">
                <div style="width: 60px; height: 60px; border-radius: 50%; background: linear-gradient(135deg, rgba(99, 102, 241, 0.2), rgba(168, 85, 247, 0.2)); display: flex; align-items: center; justify-content: center; border: 1px solid rgba(168, 85, 247, 0.4); box-shadow: 0 0 20px rgba(168, 85, 247, 0.2);">
                    <span style="font-size: 1.8rem;">🧠</span>
                </div>
            </div>
            <h3 style="color: #f1f5f9; font-weight: 600; margin-bottom: 15px;">AI Diagnostic Engine</h3>
            <p style="color: #94a3b8; font-size: 1.05rem; line-height: 1.7; font-weight: 300;">
                Our advanced deep learning model analyzes complex symptom patterns to provide preliminary diagnostic insights. 
                Trained on extensive medical datasets for high-accuracy predictions.
            </p>
        </div>
        <br><br>
        """, unsafe_allow_html=True)
        
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            if st.button("Start Diagnosis", use_container_width=True, type="primary"):
                st.session_state.started = True
                st.rerun()
                
    else:
        st.markdown("<div style='text-align: center;'><span class='ai-badge'>Diagnostic Mode</span></div>", unsafe_allow_html=True)
        st.title("MediPredict")
        st.markdown("<p style='text-align: center; color: #a5b4fc; font-size: 1.1rem; margin-top: -20px; margin-bottom: 30px; font-weight: 300;'>Select symptoms for neural network analysis</p>", unsafe_allow_html=True)
        
        if st.button("← Back to Home"):
            st.session_state.started = False
            st.rerun()
            
        try:
            model, label_encoder, symptoms_list = load_model_and_symptoms()
        except Exception as e:
            st.error("Model or symptoms data not found. Please run 'python train.py' first.")
            return

        # Create formatted options for the multiselect
        formatted_symptoms = [format_symptom(s) for s in symptoms_list]
        symptom_mapping = {format_symptom(s): s for s in symptoms_list}

        st.markdown("### What are you feeling?")
        selected_formatted = st.multiselect(
            "Select your symptoms below to get a prediction:",
            options=formatted_symptoms,
            placeholder="Search or select symptoms..."
        )

        if st.button("Analyze Symptoms", use_container_width=True, type="primary"):
            if not selected_formatted:
                st.warning("Please select at least one symptom.")
            else:
                with st.spinner("Analyzing symptoms..."):
                    # Map back to original symptom names
                    selected_symptoms = [symptom_mapping[s] for s in selected_formatted]
                    
                    # Prepare input data
                    input_data = {symptom: 0 for symptom in symptoms_list}
                    for symptom in selected_symptoms:
                        if symptom in input_data:
                            input_data[symptom] = 1
                            
                    # Prepare data for TensorFlow
                    df_array = pd.DataFrame([input_data]).values.astype(float)
                    
                    # Predict probabilities
                    import numpy as np
                    
                    probas = model.predict(df_array, verbose=0)[0]
                    top3_idx = np.argsort(probas)[-3:][::-1]
                    top3_classes = label_encoder.inverse_transform(top3_idx)
                    top3_probs = probas[top3_idx]
                    
                    # Define some high-severity diseases for styling
                    high_severity = ['Heart attack', 'Paralysis (brain hemorrhage)', 'AIDS', 'Tuberculosis', 'Dengue', 'Malaria', 'Pneumonia']
                    
                    st.markdown("### Top Diagnosis Matches")
                    
                    for i in range(len(top3_classes)):
                        disease = top3_classes[i]
                        prob = top3_probs[i] * 100
                        if prob < 0.1 and i > 0:
                            continue # Skip negligible matches unless it's the only one
                            
                        # Assign color and severity text
                        if disease in high_severity:
                            severity_color = "#ef4444" # Red
                            severity_text = "High Urgency"
                        elif prob > 60:
                            severity_color = "#f59e0b" # Orange
                            severity_text = "Moderate"
                        else:
                            severity_color = "#10b981" # Green
                            severity_text = "Low"
                        
                        st.markdown(f"""
                        <div class="result-card">
                            <div style="display: flex; justify-content: space-between; align-items: flex-start;">
                                <div>
                                    <div style="color: {severity_color}; font-size: 1.8rem; font-weight: 800; margin-bottom: 5px;">{disease}</div>
                                    <div style="display: flex; align-items: center; gap: 10px;">
                                        <div style="width: 150px; height: 6px; background: rgba(255,255,255,0.1); border-radius: 3px; overflow: hidden;">
                                            <div style="width: {prob}%; height: 100%; background: {severity_color}; border-radius: 3px; box-shadow: 0 0 10px {severity_color};"></div>
                                        </div>
                                        <div style="color: #cbd5e1; font-size: 0.95rem; font-weight: 600;">{prob:.1f}% Match</div>
                                    </div>
                                </div>
                                <div style="background: rgba({ '239, 68, 68' if severity_text == 'High Urgency' else '245, 158, 11' if severity_text == 'Moderate' else '16, 185, 129'}, 0.15); padding: 6px 12px; border-radius: 8px; font-size: 0.8rem; font-weight: 700; letter-spacing: 0.05em; text-transform: uppercase; color: {severity_color}; border: 1px solid rgba({ '239, 68, 68' if severity_text == 'High Urgency' else '245, 158, 11' if severity_text == 'Moderate' else '16, 185, 129'}, 0.3);">
                                    {severity_text}
                                </div>
                            </div>
                        </div>
                        """, unsafe_allow_html=True)

                    st.markdown("""
                    <div class="disclaimer" style="margin-top: 30px;">
                        <strong>⚠️ Disclaimer:</strong> This is an AI prediction based on general symptom patterns and should not replace professional medical advice, diagnosis, or treatment.
                    </div>
                    """, unsafe_allow_html=True)
                    
        # Add a large padding at the bottom so the multiselect always has space to drop downwards
        st.markdown("<div style='height: 350px;'></div>", unsafe_allow_html=True)

if __name__ == "__main__":
    main()
