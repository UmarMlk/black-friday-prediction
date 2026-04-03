import streamlit as st
import pandas as pd
import numpy as np
import pickle

# 1. Page Configuration
st.set_page_config(page_title="Sales Predictor Pro", page_icon="💰", layout="wide")

# Custom CSS for High Visibility
st.markdown("""
    <style>
    [data-testid="stSidebar"] { display: none; }
    .main { background-color: #f0f2f6; }
    .result-card {
        background-color: #ffffff;
        padding: 40px;
        border-radius: 20px;
        border: 2px solid #1a73e8;
        text-align: center;
        box-shadow: 0 10px 25px rgba(0,0,0,0.1);
        margin-top: 30px;
    }
    .stButton>button {
        background: linear-gradient(90deg, #1a73e8 0%, #0d47a1 100%);
        color: white; font-weight: bold; font-size: 20px;
        height: 3.5em; width: 100%; border-radius: 12px; border: none;
    }
    </style>
    """, unsafe_allow_html=True)

# 2. Assets Loading
@st.cache_resource
def load_data():
    try:
        model = pickle.load(open('bf_model.pkl', 'rb'))
        features = pickle.load(open('bf_features.pkl', 'rb'))
        return model, features
    except: return None, None

model, features_list = load_data()

# 3. Header
st.title("🎯 Black Friday Sales Forecasting")
st.write("Fill the details below and click the blue button to see the prediction.")
st.divider()

# 4. Inputs (Centered Grid)
c1, c2, c3 = st.columns(3)

with c1:
    gender = st.selectbox("Customer Gender", ["Male", "Female"])
    age = st.selectbox("Age Bracket", ["0-17", "18-25", "26-35", "36-45", "46-50", "51-55", "55+"])

with c2:
    city_map = {"Metro City (Tier A)": "A", "Urban City (Tier B)": "B", "Regional City (Tier C)": "C"}
    city_display = st.selectbox("Market Location", list(city_map.keys()))
    
    occ_map = {
        "Software / IT": 4, "Healthcare": 1, "Education": 7,
        "Student": 10, "Business": 12, "Banking": 17, "Other": 0
    }
    occupation_display = st.selectbox("Customer Profession", list(occ_map.keys()))

with c3:
    prod_map = {
        "Electronics": 1, "Fashion": 5, "Home Decor": 8,
        "Books": 11, "Beauty": 16
    }
    prod_display = st.selectbox("Product Category", list(prod_map.keys()))
    loyalty = st.selectbox("Years in City", ["0", "1", "2", "3", "4+"])

st.markdown("---")

# 5. Prediction Section (The Fix)
_, btn_col, _ = st.columns([1, 1, 1])

with btn_col:
    predict_btn = st.button("🚀 Calculate Now")

if predict_btn:
    if model:
        # Data Preparation
        input_df = pd.DataFrame(0, index=[0], columns=features_list)
        age_map = {"0-17":0, "18-25":1, "26-35":2, "36-45":3, "46-50":4, "51-55":5, "55+":6}
        
        # Mapping inputs to model columns
        if 'Gender' in features_list: input_df['Gender'] = 1 if gender == "Male" else 0
        if 'Age' in features_list: input_df['Age'] = age_map[age]
        if 'City_Category' in features_list: input_df['City_Category'] = {"A":0,"B":1,"C":2}[city_map[city_display]]
        if 'Occupation' in features_list: input_df['Occupation'] = occ_map[occupation_display]
        if 'Product_Category_1' in features_list: input_df['Product_Category_1'] = prod_map[prod_display]
        
        # Actual Prediction
        prediction = model.predict(input_df)[0]
        
        # DISPLAY AREA (Bada aur wazeh result)
        st.markdown(f"""
            <div class="result-card">
                <h2 style='color: #1a73e8; margin-bottom: 0;'>Predicted Purchase Amount</h2>
                <h1 style='font-size: 60px; color: #0d47a1; margin-top: 10px;'>${prediction:,.2f}</h1>
                <p style='color: #5f6368; font-size: 18px;'>Based on {occupation_display} profile in {city_display}</p>
            </div>
        """, unsafe_allow_html=True)
        
        if prediction > 12000:
            st.success("🔥 This is a Premium High-Value Customer!")
        st.balloons()
    else:
        st.error("Model files not found! Make sure .pkl files are in the folder.")

st.divider()
st.caption("Developed by Malik Umar | BSCS Portoflio Project")