import streamlit as st
import joblib
import pandas as pd
import matplotlib.pyplot as plt

model = joblib.load('depression_model.joblib')
THRESHOLD = 0.3

st.title('Student Depression Prediction')
st.caption("Learning project: the model predicts the Depression label from a student survey dataset. It is not a medical diagnosis.")

prob = None

tab1, tab2, tab3 = st.tabs(['Predict', 'Decision Making', 'About the Data'])
#input features are listed below with its available categories from the dataset.


#Model does prediction based on the chosen threshold.
with tab1:
	st.caption('Inputs are limited to the ranges and categories present in the training dataset, so results outside them are not supported.')   
	gdr=st.selectbox('Gender', ['Female', 'Male'])
	fam=st.selectbox('Family Background', ['Middle class', 'Lower Middle class', 'Rich class'])
	relsta=st.selectbox('Relationship Status', ['Single', 'Complicated', 'In a Relationship'])
	health=st.selectbox('Health Condition', ['Critical', 'Abnormal', 'Good', 'Normal'])
	marry=st.selectbox('Marital Status', ['Unmarried', 'Married', 'Separated'])
	live=st.selectbox('Living Style', ['Bachelor', 'Family'])
	frnd=st.selectbox('Friend Circle', ['Yes', 'No'])
	home=st.selectbox('Home Division', ['Chittagong', 'Dhaka', 'Rajshahi', 'Mymensingh', 'Barisal',
	       'Rangpur', 'Khulna', 'Sylhet']) 
	age = st.number_input('Age', min_value=17, max_value=28, value=23, help='Dataset range: 17 to 28')   # whole numbers, median 23
	cursem = st.number_input('Current Semester', min_value=0, max_value=13, value=5, help='Dataset range: 0 to 13')   # whole numbers, median 5
	cgpa = st.number_input('CGPA', min_value=2.25, max_value=4.00, value=3.49, help='Dataset range: 2.25 to 4.00')   # decimals, median 3.49
	cost = st.number_input('Cost without study', min_value=0.00, max_value=32000.00, value=9500.00, help='Dataset range: 0 to 32000')   # decimals, median 9500
	if st.button("PREDICT"):
		student = pd.DataFrame([{'Gender':gdr,'Age':age, 'Family_background':fam, 'Relationship_status':relsta, 'Marital_status':marry, 'Living_style':live, 'friend_circle':frnd, 'Health_condition':health, 'Home_division':home, 'Current_semester':cursem, 'CGPA':cgpa, 'Cost_without_study':cost}])
		prob = model.predict_proba(student)[0,1]
		if prob >= 0.3:
			st.error("This is not a diagnosis, the result is based on the survey answers. Kindly consider to consult a medical counsellor.")
		else:
			st.success("The model did not flag this response. It can be wrong and is not a diagnosis. If you are feeling low, please talk to a counsellor.")

with tab2:
	if prob is None:
		st.info('Click Predict to visualize the result!')
				
	else:
		fig, ax = plt.subplots(figsize=(6,1.5))
		ax.barh(['P(Yes)'], [prob])
		ax.axvline(THRESHOLD, linestyle='--')
		ax.set_xlim(0,1)
		ax.set_xlabel('Model Score')
		st.pyplot(fig)
		st.write(f"Model Score P(Yes): {prob:.4f} | Threshold: {THRESHOLD}")

with tab3:
	st.subheader('Dataset')
	st.write('Source: [Kaggle: Student Depression Detection Dataset](https://www.kaggle.com/datasets/mkhoirulmustaqim/student-depression-detection-dataset)')
	st.write('Students (rows): 4464 | Columns: 13 (12 features + 1 target)')
	st.write('Target: Depression (Yes / No)')

	st.subheader('Model')
	st.write('Algorithm: Logistic Regression')
	
	st.write('Test recall: 94.7% | Test precision: 92.9%')
	st.write('Test set: 1340 students | Missed: 19 | False alarms: 26')

	st.subheader('Limitations')
	st.warning("NOTE: Health condition contributes heavily to predict Depression")
	st.write("The student is analysed only based on the 12 survey answers, not a medical diagnosis.")
	
	st.subheader('Health_condition and the label')                                    
	cats = ['Good', 'Normal', 'Abnormal', 'Critical']                                
	yes_pct = [0, 4.64, 54.94, 100]                                                   
	fig, ax = plt.subplots(figsize=(6, 3))                                            
	ax.bar(cats, yes_pct)                                                             
	ax.set_ylabel('% labelled Yes')                                                
	ax.set_ylim(0, 100)                                                               
	st.pyplot(fig)                                                                   
	st.caption('Every student marked Good is labelled No and every student marked Critical is labelled Yes in this dataset. How this feature was collected is not documented.')  

	
	


