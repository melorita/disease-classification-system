import streamlit as st
import pandas as pd
import joblib
import json

# Set page config for a premium look
st.set_page_config(
    page_title="MediPredict | Smart Diagnosis",
    page_icon="🩺",
    layout="centered"
)

# Custom CSS for enhanced aesthetics
st.markdown("""
<style>
    /* Main background */
    .stApp {
        background-color: #0f172a;
        color: #f8fafc;
    }
    
    /* Headers */
    h1 {
        background: linear-gradient(135deg, #6366f1, #ec4899);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
        text-align: center;
        padding-bottom: 20px;
    }
    
    /* Subheaders */
    h2, h3 {
        color: #cbd5e1;
    }

    /* Cards for results */
    .result-card {
        background: rgba(30, 41, 59, 0.7);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 16px;
        padding: 30px;
        text-align: center;
        box-shadow: 0 10px 30px -10px rgba(0,0,0,0.5);
        backdrop-filter: blur(10px);
        margin-top: 20px;
    }
    
    .disease-name {
        color: #10b981;
        font-size: 2.5rem;
        font-weight: bold;
        margin-bottom: 10px;
    }
    
    .disclaimer {
        color: #ef4444;
        font-size: 0.9rem;
        margin-top: 20px;
        border-left: 3px solid #ef4444;
        padding-left: 10px;
        text-align: left;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model_and_symptoms():
    model = joblib.load('disease_model.pkl')
    with open('symptoms.json', 'r') as f:
        symptoms_list = json.load(f)
    return model, symptoms_list

def format_symptom(symptom):
    return symptom.replace('_', ' ').title()

def main():
    st.title("MediPredict")
    st.markdown("<p style='text-align: center; color: #94a3b8; font-size: 1.2rem; margin-top: -20px; margin-bottom: 30px;'>AI-Powered Symptom Analysis</p>", unsafe_allow_html=True)
    
    try:
        model, symptoms_list = load_model_and_symptoms()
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
                        
                df = pd.DataFrame([input_data])
                
                # Predict
                prediction = model.predict(df)[0]
                
                # Display Results
                st.markdown(f"""
                <div class="result-card">
                    <p style="color: #94a3b8; text-transform: uppercase; letter-spacing: 2px; font-size: 0.8rem;">Diagnosis Result</p>
                    <div class="disease-name">{prediction}</div>
                    <p style="color: #cbd5e1;">Most Likely Match</p>
                    <div class="disclaimer">
                        <strong>⚠️ Disclaimer:</strong> This is an AI prediction based on general symptom patterns and should not replace professional medical advice, diagnosis, or treatment.
                    </div>
                </div>
                """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
