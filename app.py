
import streamlit as st
import pandas as pd
import joblib
import os

# -----------------------------------
# 1. PAGE CONFIGURATION
# -----------------------------------

st.set_page_config(
    page_title="Liver Disease Prediction",
    page_icon="🩺",
    layout="wide"
)

# -----------------------------------
# 2. LOAD TRAINED MODEL
# -----------------------------------

@st.cache_resource
def load_model():
    return joblib.load("liver_disease_model.pkl")

try:
    model = load_model()
except Exception as e:
    st.error("Unable to load the trained model.")
    st.code(str(e))
    st.stop()

# -----------------------------------
# 3. APPLICATION HEADER
# -----------------------------------

st.title("🩺 Liver Disease Prediction System")

st.markdown(
    """
    ### Machine Learning Based Prediction

    This application uses a **Tuned Random Forest Classifier**
    to demonstrate liver disease classification using
    patient liver function test parameters.
    """
)

st.warning(
    "Educational project only. This application is not "
    "a medical diagnostic tool. Consult a qualified "
    "healthcare professional for medical advice."
)

st.divider()

# -----------------------------------
# 4. PATIENT INFORMATION
# -----------------------------------

st.header("👤 Patient Information")

col1, col2 = st.columns(2)

with col1:
    age = st.number_input(
        "Age (years)",
        min_value=1,
        max_value=120,
        value=35
    )

with col2:
    gender = st.selectbox(
        "Gender",
        ["Male", "Female"]
    )

# -----------------------------------
# 5. LIVER FUNCTION PARAMETERS
# -----------------------------------

st.header("🧪 Liver Function Test Parameters")

col1, col2 = st.columns(2)

with col1:

    total_bilirubin = st.number_input(
        "Total Bilirubin",
        min_value=0.0,
        value=0.8
    )

    direct_bilirubin = st.number_input(
        "Direct Bilirubin",
        min_value=0.0,
        value=0.2
    )

    alkaline_phosphotase = st.number_input(
        "Alkaline Phosphotase",
        min_value=0.0,
        value=200.0
    )

    alamine_aminotransferase = st.number_input(
        "Alamine Aminotransferase (ALT)",
        min_value=0.0,
        value=25.0
    )

    aspartate_aminotransferase = st.number_input(
        "Aspartate Aminotransferase (AST)",
        min_value=0.0,
        value=25.0
    )

with col2:

    total_proteins = st.number_input(
        "Total Proteins",
        min_value=0.0,
        value=6.5
    )

    albumin = st.number_input(
        "Albumin",
        min_value=0.0,
        value=3.5
    )

    albumin_globulin_ratio = st.number_input(
        "Albumin and Globulin Ratio",
        min_value=0.0,
        value=1.0
    )

st.divider()

# -----------------------------------
# 6. PREDICTION
# -----------------------------------

if st.button("🔍 Predict Liver Disease", type="primary"):

    input_data = pd.DataFrame([{
        "Age": age,
        "Gender": gender,
        "Total_Bilirubin": total_bilirubin,
        "Direct_Bilirubin": direct_bilirubin,
        "Alkaline_Phosphotase": alkaline_phosphotase,
        "Alamine_Aminotransferase": alamine_aminotransferase,
        "Aspartate_Aminotransferase": aspartate_aminotransferase,
        "Total_Proteins": total_proteins,
        "Albumin": albumin,
        "Albumin_and_Globulin_Ratio": albumin_globulin_ratio
    }])

    try:

        prediction = model.predict(input_data)[0]

        st.subheader("Prediction Result")

        if prediction == 1:
            st.error(
                "Model Prediction: Liver Disease Class (1)"
            )
        else:
            st.success(
                "Model Prediction: No Liver Disease Class (0)"
            )

        # Probability output
        if hasattr(model, "predict_proba"):

            probabilities = model.predict_proba(input_data)[0]

            classes = list(model.classes_)

            disease_index = classes.index(1)

            disease_probability = (
                probabilities[disease_index] * 100
            )

            st.metric(
                "Model-estimated probability of Liver Disease",
                f"{disease_probability:.2f}%"
            )

        st.caption(
            "This is a machine learning model output, "
            "not an individual's clinically established risk."
        )

    except Exception as e:

        st.error("Prediction failed. Please check the model pipeline.")
        st.code(str(e))

# -----------------------------------
# 7. FOOTER
# -----------------------------------

st.divider()

st.caption(
    "Developed as an educational Machine Learning project | "
    "Algorithm: Tuned Random Forest Classifier"
)
