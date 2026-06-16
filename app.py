import streamlit as st
import pandas as pd
import pickle

# Load model
try:
    with open("poverty_model.pkl", "rb") as f:
        model = pickle.load(f)
except Exception as e:
    st.error(f"❌ Failed to load model: {e}")
    st.stop()

st.title("Poverty Prediction & Scheme Recommendation System")

age = st.number_input("Age", 18, 100)

district = st.selectbox(
    "City",
    [
        "Bangalore",
        "Chennai",
        "Delhi",
        "Hyderabad",
        "Kolkata",
        "Mumbai",
        "Mysore",
        "Pune"
    ]
)

family_members = st.number_input("Family Members", 1, 15)

dependents = st.number_input("Dependents", 0, 10)

education = st.selectbox(
    "Education Level",
    [
        "Diploma",
        "Graduate",
        "High School",
        "No Education",
        "PUC",
        "Primary"
    ]
)

employment = st.selectbox(
    "Employment Type",
    [
        "Daily Wage",
        "Farmer",
        "Government Job",
        "Private Job",
        "Self Employed",
        "Unemployed"
    ]
)

monthly_income = st.number_input("Monthly Income", 1000, 100000)

house_type = st.selectbox(
    "House Type",
    [
        "Kutcha",
        "Pucca",
        "Semi-Pucca"
    ]
)

land_owned = st.number_input("Land Owned Acres", 0.0, 20.0)

electricity = st.selectbox(
    "Electricity",
    [
        "No",
        "Yes"
    ]
)

water_source = st.selectbox(
    "Water Source",
    [
        "Piped Water",
        "Public Tap",
        "River",
        "Well"
    ]
)

toilet_type = st.selectbox(
    "Toilet Type",
    [
        "No Toilet",
        "Private",
        "Shared"
    ]
)

savings = st.number_input("Savings", 0, 1000000)

loans = st.number_input("Loans", 0, 1000000)

medical_expense = st.number_input("Medical Expense", 0, 50000)

children_schooling = st.number_input("Children Schooling", 0, 10)

# Correct mappings (LabelEncoder assigns alphabetically)
district_map = {
    "Bangalore": 0,
    "Chennai": 1,
    "Delhi": 2,
    "Hyderabad": 3,
    "Kolkata": 4,
    "Mumbai": 5,
    "Mysore": 6,
    "Pune": 7
}

education_map = {
    "Diploma": 0,
    "Graduate": 1,
    "High School": 2,
    "No Education": 3,
    "PUC": 4,
    "Primary": 5
}

employment_map = {
    "Daily Wage": 0,
    "Farmer": 1,
    "Government Job": 2,
    "Private Job": 3,
    "Self Employed": 4,
    "Unemployed": 5
}

house_map = {
    "Kutcha": 0,
    "Pucca": 1,
    "Semi-Pucca": 2
}

electricity_map = {
    "No": 0,
    "Yes": 1
}

water_map = {
    "Piped Water": 0,
    "Public Tap": 1,
    "River": 2,
    "Well": 3
}

toilet_map = {
    "No Toilet": 0,
    "Private": 1,
    "Shared": 2
}

poverty_labels = {
    0: "Extreme Poverty",
    1: "Low Poverty",
    2: "Moderate Poverty"
}

# Schemes from actual dataset per poverty level
scheme_map = {
    0: ["PMAY", "MGNREGA", "PDS", "Ayushman Bharat", "Ujjwala Yojana"],
    1: ["Digital India", "Startup India", "Stand Up India"],
    2: ["Skill India", "PM Kisan", "Jan Dhan Yojana", "Mudra Loan"]
}

if st.button("Predict"):

    input_data = pd.DataFrame(
        [[
            age,
            district_map[district],
            family_members,
            dependents,
            education_map[education],
            employment_map[employment],
            monthly_income,
            house_map[house_type],
            land_owned,
            electricity_map[electricity],
            water_map[water_source],
            toilet_map[toilet_type],
            savings,
            loans,
            medical_expense,
            children_schooling
        ]],
        columns=[
            "Age",
            "District",
            "Family_Members",
            "Dependents",
            "Education_Level",
            "Employment_Type",
            "Monthly_Income",
            "House_Type",
            "Land_Owned_Acres",
            "Electricity",
            "Water_Source",
            "Toilet_Type",
            "Savings",
            "Loans",
            "Medical_Expense",
            "Children_Schooling"
        ]
    )

    prediction = model.predict(input_data)
    pred = int(prediction[0])

    st.success(f"Poverty Level: {poverty_labels.get(pred, pred)}")

    st.subheader("Recommended Government Schemes")
    for scheme in scheme_map.get(pred, []):
        st.write("✔", scheme)
