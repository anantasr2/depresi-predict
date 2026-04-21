import streamlit as st
import pandas as pd
import pickle

# =========================
# CONFIG
# =========================
st.set_page_config(
    page_title="Depression Risk Prediction",
    layout="wide"
)

# =========================
# LOAD MODEL
# =========================
model = pickle.load(open("pipeline.pkl", "rb"))

# =========================
# FEATURE ORDER
# =========================
feature_names = [
    'Gender','Age','City','Academic Pressure','CGPA',
    'Study Satisfaction','Sleep Duration','Dietary Habits',
    'Degree','Have you ever had suicidal thoughts ?',
    'Work/Study Hours','Financial Stress','Family History of Mental Illness'
]

# =========================
# SESSION STATE
# =========================
if "page" not in st.session_state:
    st.session_state.page = "landing"

# =========================
# CLEAN LISTS
# =========================
city_list = [
    "Delhi","Mumbai","Bangalore","Hyderabad","Chennai",
    "Kolkata","Pune","Ahmedabad","Jaipur","Lucknow",
    "Kanpur","Nagpur","Indore","Thane","Bhopal",
    "Visakhapatnam","Patna","Vadodara","Ghaziabad","Ludhiana",
    "Surat","Nashik","Agra","Meerut","Varanasi",
    "Srinagar","Faridabad","Rajkot","Kalyan","Vasai-Virar"
]

degree_list = [
    "Class 12","BCA","BSc","BA","B.Com","BBA","B.Ed",
    "B.Pharm","BHM","B.Arch","B.Tech","BE","LLB",
    "MCA","MSc","MA","M.Com","M.Ed","M.Pharm",
    "M.Tech","ME","MBA","MBBS","MD","LLM","PhD","MHM"
]

diet_map = {"Healthy":2, "Moderate":1, "Unhealthy":0}

city_map = {c:i for i,c in enumerate(city_list)}
degree_map = {d:i for i,d in enumerate(degree_list)}

# =========================
# LANDING PAGE
# =========================
if st.session_state.page == "landing":

    st.title("🧠 Depression Risk Prediction System")

    st.markdown("""
---

### 📌 About This App
Machine Learning system to detect depression risk among students.

---

### 🎯 Goal
Early detection of mental health risk using:
- Academic factors
- Lifestyle factors
- Psychological indicators

---

### ⚙️ Workflow
1. Input user data  
2. Data preprocessing (encoding + scaling)  
3. ML prediction  
4. Output risk level  
""")

    st.markdown("---")

    if st.button("🚀 Start Application"):
        st.session_state.page = "main"
        st.rerun()

# =========================
# MAIN APP
# =========================
elif st.session_state.page == "main":

    menu = st.sidebar.radio(
        "📌 Navigation",
        ["🏠 Prediction", "📊 Variables", "🧠 Model"]
    )

    # =========================
    # PREDICTION PAGE
    # =========================
    if menu == "🏠 Prediction":

        st.title("🧠 Prediction System")

        col1, col2 = st.columns(2)

        with col1:
            gender = st.selectbox("Gender", ["Male","Female"])
            age = st.number_input("Age", 10, 100, 20)
            city = st.selectbox("City", city_list)
            academic_pressure = st.slider("Academic Pressure", 0, 5, 3)
            cgpa = st.slider("CGPA", 0.0, 10.0, 7.0)
            study_sat = st.slider("Study Satisfaction", 0, 5, 3)
            sleep = st.slider("Sleep Duration", 1, 16, 6)

        with col2:
            diet = st.selectbox("Dietary Habits", list(diet_map.keys()))
            degree = st.selectbox("Degree", degree_list)
            suicidal = st.selectbox("Suicidal Thoughts", ["No","Yes"])
            work = st.slider("Work/Study Hours", 0, 16, 6)
            financial = st.slider("Financial Stress", 1, 5, 3)
            family = st.selectbox("Family History", ["No","Yes"])

        # =========================
        # ENCODING
        # =========================
        gender = 1 if gender == "Male" else 0
        suicidal = 1 if suicidal == "Yes" else 0
        family = 1 if family == "Yes" else 0
        diet = diet_map[diet]
        city = city_map[city]
        degree = degree_map[degree]

        input_df = pd.DataFrame([{
            "Gender": gender,
            "Age": age,
            "City": city,
            "Academic Pressure": academic_pressure,
            "CGPA": cgpa,
            "Study Satisfaction": study_sat,
            "Sleep Duration": sleep,
            "Dietary Habits": diet,
            "Degree": degree,
            "Have you ever had suicidal thoughts ?": suicidal,
            "Work/Study Hours": work,
            "Financial Stress": financial,
            "Family History of Mental Illness": family
        }])[feature_names]

        st.markdown("---")

        if st.button("🔍 Predict Now"):
            pred = model.predict(input_df)[0]

            colA, colB = st.columns(2)

            with colA:
                if pred == 1:
                    st.error("⚠ Depression")
                else:
                    st.success("✅ No Depression")

            with colB:
                st.info("Prediction completed successfully")

        st.markdown("---")

        if st.button("⬅ Back to Landing"):
            st.session_state.page = "landing"
            st.rerun()

    # =========================
    # VARIABLES PAGE
    # =========================
    elif menu == "📊 Variables":

        st.title("📊 Dataset Variables")

        df = pd.DataFrame({
            "Variable": feature_names,
            "Description": [
                "Gender (Male/Female)",
                "Age in years",
                "City location",
                "Academic pressure (0–5)",
                "CGPA score",
                "Study satisfaction (0–5)",
                "Sleep duration (hours)",
                "Dietary habits",
                "Degree level",
                "Suicidal thoughts history",
                "Work/Study hours",
                "Financial stress",
                "Family mental illness history"
            ]
        })

        st.dataframe(df, use_container_width=True)

    # =========================
    # MODEL PAGE
    # =========================
    elif menu == "🧠 Model":

        st.title("🧠 Model Evaluation")

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Confusion Matrix")
            st.image("./asset/confusion.png", use_container_width=True)

        with col2:
            st.subheader("Feature Importance")
            st.image("./asset/importance.png", use_container_width=True)

        st.markdown("---")

        st.metric("Model Accuracy", "84.27%")

        st.info("""
Model: Logistic Regression  
Pipeline: Scaling → Feature Selection → Classification  
Goal: Early detection of depression risk
""")