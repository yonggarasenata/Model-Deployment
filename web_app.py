import streamlit as st
import pandas as pd
import pickle

cls_model = pickle.load(open("best_cls_model.pkl", "rb"))
reg_model = pickle.load(open("best_reg_model.pkl", "rb"))

st.set_page_config(page_title="Student Placement Prediction", layout="wide")
st.title("Student Placement Prediction App")

st.sidebar.header("Input Features")
def input():
    technical = st.sidebar.slider("Technical Skill", 0, 100, 50)
    soft = st.sidebar.slider("Soft Skill", 0, 100, 50)
    internship = st.sidebar.number_input("Internship Count", 0, 10, 1)
    projects = st.sidebar.number_input("Live Projects", 0, 10, 1)
    exp = st.sidebar.number_input("Work Experience (Months)", 0, 60, 6)
    ssc = st.sidebar.slider("SSC %", 0, 100, 70)
    hsc = st.sidebar.slider("HSC %", 0, 100, 70)
    degree = st.sidebar.slider("Degree %", 0, 100, 70)
    cgpa = st.sidebar.slider("CGPA", 0.0, 10.0, 7.0)
    attendance = st.sidebar.slider("Attendance %", 0, 100, 75)
    certifications = st.sidebar.number_input("Certifications", 0, 10, 1)
    exam = st.sidebar.slider("Entrance Exam Score", 0, 100, 70)
    backlogs = st.sidebar.number_input("Backlogs", 0, 10, 0)
    extra = st.sidebar.selectbox("Extracurricular", ["Yes", "No"])
    gender = st.sidebar.selectbox("Gender", ["Male", "Female"])

    data = {
        'technical_skill_score': technical,
        'soft_skill_score': soft,
        'internship_count': internship,
        'live_projects': projects,
        'work_experience_months': exp,
        'ssc_percentage': ssc,
        'hsc_percentage': hsc,
        'degree_percentage': degree,
        'cgpa': cgpa,
        'attendance_percentage': attendance,
        'certifications': certifications,
        'entrance_exam_score': exam,
        'backlogs': backlogs,
        'extracurricular_activities': extra,
        'gender': gender
    }
    return pd.DataFrame([data])

input_df = input()

input_df['total_skill_score'] = input_df['technical_skill_score'] + input_df['soft_skill_score']

input_df['experience_score'] = (
    input_df['internship_count'] +
    input_df['live_projects'] +
    input_df['work_experience_months']
)

input_df['academic_score'] = (
    input_df['ssc_percentage'] +
    input_df['hsc_percentage'] +
    input_df['degree_percentage'] +
    input_df['cgpa'] * 25
)

col1, col2 = st.columns(2)

with col1:
    st.subheader("Input Data")
    st.write(input_df)

prediction = cls_model.predict(input_df)[0]
proba = cls_model.predict_proba(input_df)[0][1]

with col2:
    st.subheader("Prediction Result")

    if prediction == 1:
        st.success("Placed")
    else:
        st.error("Not Placed")

    st.metric("Probability", f"{proba:.2f}")