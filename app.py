import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import joblib
import json
import os

# ============================
# Load Trained Model
# ============================
MODEL_PATH = "heart_disease_model.pkl"
model = joblib.load(MODEL_PATH)

# ============================
# User Database
# ============================
USERS_FILE = "users.json"

if not os.path.exists(USERS_FILE):
    with open(USERS_FILE, "w") as f:
        json.dump({}, f)

# ============================
# Utility Functions
# ============================
def set_background():
    st.markdown("""
        <style>
        [data-testid="stAppViewContainer"] {
            background: linear-gradient(135deg, #89f7fe 0%, #66a6ff 100%);
            background-size: cover;
            background-attachment: fixed;
        }

        [data-testid="stHeader"] {
            background: rgba(0, 0, 0, 0);
        }

        .main > div {
            background: rgba(255, 255, 255, 0.92);
            padding: 25px;
            border-radius: 15px;
            backdrop-filter: blur(8px);
        }
        </style>
    """, unsafe_allow_html=True)


# ============================
# Home Page
# ============================
def home_page():
    set_background()
    st.markdown("<h1 style='text-align:center; color:white;'>❤️ Welcome to the Heart Disease Prediction System</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align:center; color:white;'>A platform to predict heart disease and analyze ML model performance.</p>", unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("🔐 Login"):
            st.session_state.page = "login"
            st.rerun()
    with col2:
        if st.button("📝 Sign Up"):
            st.session_state.page = "signup"
            st.rerun()

# ============================
# Sign Up Page
# ============================
def signup_page():
    set_background()
    st.title("📝 Sign Up")
    username = st.text_input("Enter Username")
    password = st.text_input("Enter Password", type="password")

    if st.button("Create Account"):
        with open(USERS_FILE, "r") as f:
            users = json.load(f)
        if username in users:
            st.warning("Username already exists.")
        else:
            users[username] = {"password": password}
            with open(USERS_FILE, "w") as f:
                json.dump(users, f)
            st.success("Account created! Please login.")
            st.session_state.page = "login"
            st.rerun()

# ============================
# Login Page
# ============================
def login_page():
    set_background()
    st.title("🔐 Login")
    username = st.text_input("Username")
    password = st.text_input("Password", type="password")

    if st.button("Login"):
        with open(USERS_FILE, "r") as f:
            users = json.load(f)
        if username in users and users[username]["password"] == password:
            st.success("Login successful!")
            st.session_state["logged_in"] = True
            st.session_state.page = "dashboard"
            st.rerun()
        else:
            st.error("Invalid username or password.")

# ============================
# Dashboard Page
# ============================
def dashboard_page():
    set_background()
    st.title("📊 Heart Disease Model Analysis Dashboard")
    st.markdown("This dashboard compares the performance of different ML models trained on the heart disease dataset.")

    results = {
        "Logistic Regression": {"Accuracy": 0.785, "Precision": 0.744, "Recall": 0.874, "F1": 0.804, "Confusion Matrix": [[71, 31], [13, 90]], "Analysis": "Moderate performance. High recall (87%) means it detects most patients with heart disease, but precision is lower (74%)."},
        "Decision Tree": {"Accuracy": 0.985, "Precision": 1.0, "Recall": 0.971, "F1": 0.985, "Confusion Matrix": [[102, 0], [3, 100]], "Analysis": "Excellent results with almost perfect accuracy, but risk of overfitting."},
        "Random Forest": {"Accuracy": 0.985, "Precision": 1.0, "Recall": 0.971, "F1": 0.985, "Confusion Matrix": [[102, 0], [3, 100]], "Analysis": "Very reliable, robust, less overfitting than Decision Tree."},
        "SVM": {"Accuracy": 0.683, "Precision": 0.661, "Recall": 0.757, "F1": 0.706, "Confusion Matrix": [[62, 40], [25, 78]], "Analysis": "Weakest performer, many misclassifications."},
        "KNN": {"Accuracy": 0.732, "Precision": 0.731, "Recall": 0.738, "F1": 0.734, "Confusion Matrix": [[74, 28], [27, 76]], "Analysis": "Average performance. Better than SVM but not strong as trees."},
        "XGBoost": {"Accuracy": 0.985, "Precision": 1.0, "Recall": 0.971, "F1": 0.985, "Confusion Matrix": [[102, 0], [3, 100]], "Analysis": "Best candidate for deployment. Powerful and efficient."}
    }

    model_choice = st.sidebar.selectbox("Select Model", list(results.keys()))
    st.subheader(f"Performance of {model_choice}")
    metrics = results[model_choice]

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Accuracy", f"{metrics['Accuracy']:.3f}")
    col2.metric("Precision", f"{metrics['Precision']:.3f}")
    col3.metric("Recall", f"{metrics['Recall']:.3f}")
    col4.metric("F1 Score", f"{metrics['F1']:.3f}")

    cm = metrics["Confusion Matrix"]
    fig, ax = plt.subplots()
    sns.heatmap(cm, annot=True, fmt="d", cmap="Reds",
                xticklabels=["No Disease", "Disease"],
                yticklabels=["No Disease", "Disease"], ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix - {model_choice}")
    st.pyplot(fig)

    st.markdown("### 📝 Model Analysis")
    st.write(metrics["Analysis"])

    st.subheader("📊 Model Comparison")
    df = pd.DataFrame(results).T.drop(columns=["Confusion Matrix", "Analysis"])
    st.dataframe(df.style.format("{:.3f}"))
    st.bar_chart(df)

    if st.button("Go to Prediction"):
        st.session_state.page = "predict"
        st.rerun()

# ============================
# Prediction Page
# ============================
def predict():
    set_background()
    st.markdown("<h1 style='text-align:center; background: -webkit-linear-gradient(#ff416c, #ff4b2b); -webkit-background-clip: text; -webkit-text-fill-color: transparent;'>❤️ Heart Disease Prediction</h1>", unsafe_allow_html=True)
    st.write("Enter patient details:")

    with st.container():
        age = st.number_input("Age", 20, 100, 45)
        sex = st.selectbox("Sex (0=Female, 1=Male)", [0, 1])
        cp = st.selectbox("Chest Pain Type (cp)", [0, 1, 2, 3])
        trestbps = st.number_input("Resting Blood Pressure", 80, 200, 120)
        chol = st.number_input("Cholesterol", 100, 600, 200)
        fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl (fbs)", [0, 1])
        restecg = st.selectbox("Resting ECG Results (restecg)", [0, 1, 2])
        thalach = st.number_input("Max Heart Rate Achieved", 70, 220, 150)
        exang = st.selectbox("Exercise Induced Angina (exang)", [0, 1])
        oldpeak = st.number_input("ST Depression (oldpeak)", 0.0, 6.5, 1.0)
        slope = st.selectbox("Slope (slope)", [0, 1, 2])
        ca = st.selectbox("Number of Major Vessels (ca)", [0, 1, 2, 3])
        thal = st.selectbox("Thalassemia (thal)", [0, 1, 2, 3])

        features = [[age, sex, cp, trestbps, chol, fbs, restecg,
                     thalach, exang, oldpeak, slope, ca, thal]]

        col1, col2 = st.columns(2)
        with col1:
            if st.button("❤️ Predict"):
                prediction = model.predict(features)[0]
                st.session_state["last_prediction"] = prediction
                st.session_state.page = "thank_you"
                st.rerun()
        with col2:
            if st.button("🔙 Go Back to Dashboard"):
                st.session_state.page = "dashboard"
                st.rerun()

# ============================
# Thank You Page
# ============================
def thank_you(prediction):
    set_background()
    st.title("🙏 Thank You!")
    st.write("Thank you for using the Heart Disease Prediction Tool.")

    if prediction == 1:
        st.error("⚠️ Based on your inputs, you may be at risk of Heart Disease.")
        st.markdown("### 💖 Recommendations for At-Risk Individuals:")
        st.markdown("""
        - Consult a cardiologist for further evaluation and guidance.
        - Take prescribed medications regularly (if any).
        - Reduce salt and unhealthy fats in your diet.
        - Engage in light-to-moderate physical activity after medical clearance.
        - Strictly avoid smoking and alcohol.
        - Monitor weight, blood sugar, cholesterol, and blood pressure frequently.
        """)
    else:
        st.success("✅ You are currently at lower risk of Heart Disease.")
        st.markdown("### 💖 Tips to Stay Healthy:")
        st.markdown("""
        - Maintain a balanced diet rich in fruits, vegetables, and whole grains.
        - Exercise regularly (at least 30 mins, 5 times a week).
        - Avoid smoking and limit alcohol consumption.
        - Keep stress under control.
        - Sleep 7–8 hours daily.
        - Get routine check-ups to monitor heart health.++
        """)

    col1, col2 = st.columns(2)
    with col1:
        if st.button("🔁 Go Back to Prediction"):
            st.session_state.page = "predict"
            st.rerun()
    with col2:
        if st.button("🚪 Logout"):
            st.session_state.clear()
            st.session_state["page"] = "home"
            st.success("👋 Logged out successfully.")
            st.rerun()

# ============================
# Page Navigation
# ============================
if "page" not in st.session_state:
    st.session_state.page = "home"

if st.session_state.page == "home":
    home_page()
elif st.session_state.page == "login":
    login_page()
elif st.session_state.page == "signup":
    signup_page()
elif st.session_state.page == "dashboard":
    dashboard_page()
elif st.session_state.page == "predict":
    predict()
elif st.session_state.page == "thank_you":
    prediction = st.session_state.get("last_prediction", 0)
    thank_you(prediction)
