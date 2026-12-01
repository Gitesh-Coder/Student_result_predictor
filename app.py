import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(page_title="Student Result Predictor (XAI)", page_icon="🎓")

DATA = {
    "Study Hours": [1, 2, 3, 4, 5, 6, 7, 8, 2, 9],
    "Attendance": [40, 45, 55, 60, 65, 70, 80, 90, 50, 95],
    "Previous Marks": [20, 25, 35, 40, 50, 60, 70, 85, 30, 95],
    "Result": [0, 0, 0, 0, 1, 1, 1, 1, 0, 1],
}


@st.cache_resource
def train_model():
    df = pd.DataFrame(DATA)
    X = df[["Study Hours", "Attendance", "Previous Marks"]]
    y = df["Result"]
    model = RandomForestClassifier(random_state=42)
    model.fit(X, y)
    return model, list(X.columns)


model, features = train_model()

st.title("🎓 Student Result Predictor")
st.caption("Random Forest classifier with a feature-importance explanation (XAI)")

hours = st.number_input("Daily study hours", min_value=0.0, max_value=24.0, value=5.0, step=0.5)
attendance = st.number_input("Attendance percentage", min_value=0.0, max_value=100.0, value=75.0, step=1.0)
marks = st.number_input("Previous marks percentage", min_value=0.0, max_value=100.0, value=60.0, step=1.0)

if st.button("Predict", type="primary"):
    student = pd.DataFrame([[hours, attendance, marks]], columns=features)
    prediction = model.predict(student)[0]

    st.subheader("XAI Model Interpretation")
    if prediction == 1:
        st.success("Prediction: Likely to Pass")
    else:
        st.error("Prediction: Likely to Fail")

    importance = model.feature_importances_
    st.table(pd.Series(importance.round(3), index=features, name="Importance").to_frame())

    fig, ax = plt.subplots()
    ax.bar(features, importance)
    ax.set_title("XAI - Feature Importance")
    ax.set_xlabel("Features")
    ax.set_ylabel("Importance")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
