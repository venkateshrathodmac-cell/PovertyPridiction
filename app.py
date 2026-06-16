import streamlit as st
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier

@st.cache_resource
def train_model():
    df = pd.read_csv("dataset.csv")
    df.columns = df.columns.str.strip()

    categorical_cols = [
        "District", "Education_Level", "Employment_Type",
        "House_Type", "Electricity", "Water_Source",
        "Toilet_Type", "Poverty_Level"
    ]

    label_encoders = {}
    for col in categorical_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le

    X = df[[
        "Age", "District", "Family_Members", "Dependents",
        "Education_Level", "Employment_Type", "Monthly_Income",
        "House_Type", "Land_Owned_Acres", "Electricity",
        "Water_Source", "Toilet_Type", "Savings", "Loans",
        "Medical_Expense", "Children_Schooling"
    ]]
    y = df["Poverty_Level"]

    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X, y)

    return model, label_encoders

model, label_encoders = train_model()

st.title("Poverty Prediction & Scheme Recommendation System")

age = st.number_input("Age", 18, 100)

district = st.selectbox("City", [
    "Bangalore", "Chennai", "Delhi", "Hyderabad",
    "Kolkata", "Mumbai", "Mysore", "Pune"
])

family_members = st.number_input("Family Members", 1, 15)
dependents = st.number_input("Dependents", 0, 10)

education = st.selectbox("Education Level", [
    "Diploma", "Graduate", "High School",
    "No Education", "PUC", "Primary"
])

employment = st.selectbox("Employment Type", [
    "Daily Wage", "Farmer", "Government Job",
    "Private Job", "Self Employed", "Unemployed"
])

monthly_income = st.number_input("Monthly Income", 1000, 100000)

house_type = st.selectbox("House Type", ["Kutcha", "Pucca", "Semi-Pucca"])

land_owned = st.number_input("Land Owned Acres", 0.0, 20.0)

electricity = st.selectbox("Electricity", ["No", "Yes"])

water_source = st.selectbox("Water Source", [
    "Piped Water", "Public Tap", "River", "Well"
])

toilet_type = st.selectbox("Toilet Type", ["No Toilet", "Private", "Shared"])

savings = st.number_input("Savings", 0, 1000000)
loans = st.number_input("Loans", 0, 1000000)
medical_expense = st.number_input("Medical Expense", 0, 50000)
children_schooling = st.number_input("Children Schooling", 0, 10)

poverty_labels = {
    0: "Extreme Poverty",
    1: "Low Poverty",
    2: "Moderate Poverty"
}

scheme_map = {
    0: ["PMAY", "MGNREGA", "PDS", "Ayushman Bharat", "Ujjwala Yojana"],
    1: ["Digital India", "Startup India", "Stand Up India"],
    2: ["Skill India", "PM Kisan", "Jan Dhan Yojana", "Mudra Loan"]
}

if st.button("Predict"):

    def encode(col, value):
        return int(label_encoders[col].transform([value])[0])

    input_data = pd.DataFrame([[
        age,
        encode("District", district),
        family_members,
        dependents,
        encode("Education_Level", education),
        encode("Employment_Type", employment),
        monthly_income,
        encode("House_Type", house_type),
        land_owned,
        encode("Electricity", electricity),
        encode("Water_Source", water_source),
        encode("Toilet_Type", toilet_type),
        savings,
        loans,
        medical_expense,
        children_schooling
    ]], columns=[
        "Age", "District", "Family_Members", "Dependents",
        "Education_Level", "Employment_Type", "Monthly_Income",
        "House_Type", "Land_Owned_Acres", "Electricity",
        "Water_Source", "Toilet_Type", "Savings", "Loans",
        "Medical_Expense", "Children_Schooling"
    ])

    prediction = model.predict(input_data)
    pred = int(prediction[0])

    st.success(f"Poverty Level: {poverty_labels.get(pred, pred)}")

    st.subheader("Recommended Government Schemes")
    for scheme in scheme_map.get(pred, []):
        st.write("✔", scheme)
