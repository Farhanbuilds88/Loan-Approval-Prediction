
import streamlit as st
import pandas as pd
import joblib

# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="LoanIQ | Smart Loan Prediction",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================================
# CUSTOM CSS
# =====================================================

st.markdown("""
<style>
    .stApp {
        background-color: #f4f7fb;
    }

    [data-testid="stSidebar"] {
        background-color: #10243a;
    }

    [data-testid="stSidebar"] * {
        color: white;
    }

    .main-title {
        font-size: 36px;
        font-weight: 800;
        color: #10243a;
        margin-bottom: 0;
    }

    .subtitle {
        color: #64748b;
        font-size: 16px;
        margin-bottom: 25px;
    }

    .section-title {
        color: #10243a;
        font-size: 22px;
        font-weight: 700;
        margin-top: 12px;
        margin-bottom: 12px;
    }

    .result-card {
        background: white;
        padding: 25px;
        border-radius: 15px;
        border: 1px solid #e2e8f0;
        text-align: center;
        margin-top: 20px;
    }

    .approved {
        color: #16a34a;
        font-size: 32px;
        font-weight: 800;
    }

    .rejected {
        color: #dc2626;
        font-size: 32px;
        font-weight: 800;
    }

    div.stButton > button {
        background-color: #1765d1;
        color: white;
        border-radius: 10px;
        border: none;
        padding: 12px;
        font-weight: 700;
        width: 100%;
    }

    div.stButton > button:hover {
        background-color: #104da5;
        color: white;
    }

    .footer {
        text-align: center;
        color: #94a3b8;
        font-size: 13px;
        padding: 25px;
    }
</style>
""", unsafe_allow_html=True)


# =====================================================
# LOAD TRAINED RANDOM FOREST MODEL
# =====================================================

@st.cache_resource
def load_model():
    return joblib.load("loan_model.pkl")


try:
    model = load_model()

except Exception as e:
    st.error(f"Unable to load the trained model: {e}")
    st.info(
        "Make sure loan_model.pkl is in the same folder "
        "as app.py and that your scikit-learn version is compatible."
    )
    st.stop()


# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:

    st.markdown("# 🏦 LoanIQ")

    st.markdown("### Smart Loan Prediction")

    st.divider()

    st.markdown("**About the Project**")

    st.write(
        "LoanIQ is a machine learning application that "
        "predicts whether a loan application is likely "
        "to be approved or rejected."
    )

    st.divider()

    st.markdown("**Machine Learning Models**")

    st.write("1. Logistic Regression")
    st.write("2. Random Forest Classifier")

    st.divider()

    st.markdown("**Selected Model**")

    st.success("Random Forest Classifier")

    st.markdown("**Project Type**")

    st.write("Supervised Machine Learning")

    st.write("Binary Classification")

    st.divider()

    st.caption("Academic Machine Learning Project")


# =====================================================
# MAIN HEADER
# =====================================================

st.markdown(
    '<div class="main-title">Loan Approval Prediction</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Intelligent loan assessment powered by Machine Learning'
    '</div>',
    unsafe_allow_html=True
)


# =====================================================
# DASHBOARD OVERVIEW
# =====================================================

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Selected Algorithm", "Random Forest")

with col2:
    st.metric("Model Accuracy", "90.05%")

with col3:
    st.metric("Models Evaluated", "2")


st.divider()


# =====================================================
# MODEL PERFORMANCE COMPARISON
# =====================================================

st.markdown(
    '<div class="section-title">📊 Model Performance Comparison</div>',
    unsafe_allow_html=True
)

st.write(
    "Two machine learning algorithms were trained and evaluated "
    "to identify the best model for loan approval prediction."
)

comparison_data = pd.DataFrame({

    "Evaluation Metric": [
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score"
    ],

    "Logistic Regression": [
        "85.25%",
        "86.89%",
        "91.50%",
        "89.14%"
    ],

    "Random Forest": [
        "90.05%",
        "90.96%",
        "94.34%",
        "92.62%"
    ]

})

st.dataframe(
    comparison_data,
    use_container_width=True,
    hide_index=True
)


# Accuracy comparison chart

chart_data = pd.DataFrame({

    "Model": [
        "Logistic Regression",
        "Random Forest"
    ],

    "Accuracy": [
        85.25,
        90.05
    ]

})

st.markdown("### Accuracy Comparison")

st.bar_chart(
    chart_data.set_index("Model")
)


# Model performance metrics

col1, col2 = st.columns(2)

with col1:

    st.metric(
        "Logistic Regression Accuracy",
        "85.25%"
    )

with col2:

    st.metric(
        "Random Forest Accuracy",
        "90.05%",
        delta="+4.80 percentage points"
    )


st.success(
    "Selected Model: Random Forest Classifier. "
    "It achieved the highest performance across all four evaluation metrics."
)

st.caption(
    "These results are from the models evaluated during training. "
    "Random Forest is used for the predictions below."
)

st.divider()


# =====================================================
# APPLICANT INFORMATION FORM
# =====================================================

st.markdown(
    '<div class="section-title">👤 Applicant Information</div>',
    unsafe_allow_html=True
)

st.write(
    "Enter the applicant's personal, financial, and asset details "
    "to predict the loan application status."
)


with st.form("loan_prediction_form"):

    # PERSONAL INFORMATION

    st.markdown("### Personal Details")

    col1, col2, col3 = st.columns(3)

    with col1:

        dependents = st.number_input(
            "Number of Dependents",
            min_value=0,
            max_value=5,
            value=2
        )

    with col2:

        education = st.selectbox(
            "Education",
            ["Graduate", "Not Graduate"]
        )

    with col3:

        self_employed = st.selectbox(
            "Self Employed",
            ["Yes", "No"]
        )


    st.divider()


    # FINANCIAL INFORMATION

    st.markdown("### Financial Information")

    col1, col2 = st.columns(2)

    with col1:

        income = st.number_input(
            "Annual Income",
            min_value=0,
            value=5000000,
            step=100000
        )

        loan_amount = st.number_input(
            "Loan Amount",
            min_value=0,
            value=15000000,
            step=100000
        )

    with col2:

        loan_term = st.number_input(
            "Loan Term (Years)",
            min_value=2,
            max_value=20,
            value=10
        )

        cibil_score = st.number_input(
            "CIBIL Score",
            min_value=300,
            max_value=900,
            value=650
        )


    st.divider()


    # ASSET INFORMATION

    st.markdown("### Asset Information")

    col1, col2 = st.columns(2)

    with col1:

        residential_assets = st.number_input(
            "Residential Assets Value",
            min_value=0,
            value=10000000,
            step=100000
        )

        commercial_assets = st.number_input(
            "Commercial Assets Value",
            min_value=0,
            value=5000000,
            step=100000
        )

    with col2:

        luxury_assets = st.number_input(
            "Luxury Assets Value",
            min_value=0,
            value=15000000,
            step=100000
        )

        bank_assets = st.number_input(
            "Bank Asset Value",
            min_value=0,
            value=3000000,
            step=100000
        )


    st.divider()

    predict_button = st.form_submit_button(
        "🔍 Predict Loan Status",
        use_container_width=True
    )



# =====================================================
# PREDICTION RESULT
# =====================================================

if predict_button:

    input_data = pd.DataFrame([{

        "no_of_dependents": dependents,
        "education": education,
        "self_employed": self_employed,
        "income_annum": income,
        "loan_amount": loan_amount,
        "loan_term": loan_term,
        "cibil_score": cibil_score,
        "residential_assets_value": residential_assets,
        "commercial_assets_value": commercial_assets,
        "luxury_assets_value": luxury_assets,
        "bank_asset_value": bank_assets

    }])

    try:

        # Predict loan status
        prediction = model.predict(input_data)[0]

        # Get prediction probabilities
        probabilities = model.predict_proba(input_data)[0]

        classes = list(model.classes_)

        approved_probability = probabilities[classes.index(1)]
        rejected_probability = probabilities[classes.index(0)]

        confidence = max(probabilities) * 100

        # ---------------- RESULT ----------------

        st.divider()
        st.markdown("## 📊 Prediction Result")

        if prediction == 1:

            st.success("✓ LOAN APPROVED")

            st.write(
                "The model predicts that this application "
                "is likely to be approved."
            )

        else:

            st.error("✕ LOAN REJECTED")

            st.write(
                "The model predicts that this application "
                "is likely to be rejected."
            )

        # ---------------- CONFIDENCE ----------------

        st.markdown("### Prediction Confidence")

        st.progress(float(confidence / 100))

        st.markdown(f"**{confidence:.2f}%**")

        # ---------------- PROBABILITIES ----------------

        st.markdown("### Approval vs Rejection Probability")

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Approval Probability",
                f"{approved_probability * 100:.2f}%"
            )

        with col2:

            st.metric(
                "Rejection Probability",
                f"{rejected_probability * 100:.2f}%"
            )

        # ---------------- DISCLAIMER ----------------

        st.info(
            "This is an educational machine learning prediction, "
            "not an actual bank lending decision."
        )

    except Exception as e:

        st.error(f"Prediction error: {e}")


# =====================================================
# FOOTER
# =====================================================

st.divider()

st.markdown(
    "**LoanIQ** | Smart Loan Approval Prediction System"
)

st.caption(
    "Built with Python, Pandas, Scikit-learn and Streamlit"
)

st.caption(
    "Academic Machine Learning Project"
)
