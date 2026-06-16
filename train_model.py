import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

df = pd.read_csv("dataset.csv")

df.columns = df.columns.str.strip()

label_encoders = {}

categorical_cols = [
    "District",
    "Education_Level",
    "Employment_Type",
    "House_Type",
    "Electricity",
    "Water_Source",
    "Toilet_Type",
    "Poverty_Level"
]

for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    label_encoders[col] = le

X = df[[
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
]]

y = df["Poverty_Level"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

model.fit(X_train, y_train)

pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, pred))
print("Model Features:", model.n_features_in_)

with open("poverty_model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("label_encoders.pkl", "wb") as f:
    pickle.dump(label_encoders, f)

print("Model Saved Successfully")
