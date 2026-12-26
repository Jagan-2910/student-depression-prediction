import streamlit as st
import joblib
import pandas as pd

model = joblib.load('depression_model.joblib')
st.title('Student Depression Prediction')
st.caption("Learning project: the model predicts the Depression label from a student survey dataset. It is not a medical diagnosis.")

gdr=st.selectbox('Gender', ['Female', 'Male'])
fam=st.selectbox('Family Background', ['Middle class', 'Lower Middle class', 'Rich class'])
relsta=st.selectbox('Relationship Status', ['Single', 'Complicated', 'In a Relationship'])
health=st.selectbox('Health Condition', ['Critical', 'Abnormal', 'Good', 'Normal'])
marry=st.selectbox('Marital Status', ['Unmarried', 'Married', 'Separated'])
live=st.selectbox('Living Style', ['Bachelor', 'Family'])
frnd=st.selectbox('Friend Circle', ['Yes', 'No'])
home=st.selectbox('Home Division', ['Chittagong', 'Dhaka', 'Rajshahi', 'Mymensingh', 'Barisal',
       'Rangpur', 'Khulna', 'Sylhet'])
age=st.number_input('Age', min_value=17, max_value=28)
cursem=st.number_input('Current Semester', min_value=0, max_value=13)
cgpa=st.number_input('CGPA', min_value=2.25, max_value=4.00)
cost=st.number_input('Cost without study',min_value=0.00, max_value=32000.00)

if st.button("PREDICT"):
	student = pd.DataFrame([{'Gender':gdr,'Age':age, 'Family_background':fam, 'Relationship_status':relsta, 'Marital_status':marry, 'Living_style':live, 'friend_circle':frnd, 'Health_condition':health, 'Home_division':home, 'Current_semester':cursem, 'CGPA':cgpa, 'Cost_without_study':cost}])
	prob = model.predict_proba(student)[0,1]
	st.progress(prob)
	st.write(f"Model Score: {prob:.2f} | Threshold: 0.30")
	result = model.predict(student)
	if prob >= 0.3:
		st.error("This is not a diagnosis, the result is based on the survey answers. Kindly consider to consult a medical counsellor.")
	else:
		st.success("No problem at all !!")
	
	st.warning("NOTE: Health condition contributes heavily to predict Depression")
	
	st.write("The student is analysed only based on the 12 survey answers")

