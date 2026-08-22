# streamlit front end for the wellness package model - takes customer inputs and returns a prediction
# expects model.joblib (built by train.py) to sit next to this file

import os
import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = os.path.join(os.path.dirname(__file__), "model.joblib")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


def main():
    st.set_page_config(page_title="Wellness Tourism Package Predictor", page_icon="🧳")
    st.title("Wellness Tourism Package - Purchase Predictor")
    st.write("Fill in the customer details below to check if they're likely to buy the package.")

    if not os.path.exists(MODEL_PATH):
        st.error("model.joblib not found - run the pipeline first to train and commit a model.")
        return

    model = load_model()

    col1, col2 = st.columns(2)
    with col1:
        age = st.number_input("Age", 18, 100, 35)
        contact = st.selectbox("Type of Contact", ["Self Enquiry", "Company Invited"])
        city_tier = st.selectbox("City Tier", [1, 2, 3])
        occupation = st.selectbox("Occupation", ["Salaried", "Small Business", "Large Business", "Freelancer"])
        gender = st.selectbox("Gender", ["Male", "Female"])
        marital_status = st.selectbox("Marital Status", ["Single", "Married", "Divorced"])
        designation = st.selectbox("Designation", ["Executive", "Manager", "Senior Manager", "AVP", "VP"])
        income = st.number_input("Monthly Income", 0, value=22000, step=500)

    with col2:
        visitors = st.number_input("Number of Persons Visiting", 1, 10, 3)
        children = st.number_input("Number of Children Visiting", 0, 5, 0)
        star_rating = st.selectbox("Preferred Property Star", [3, 4, 5])
        trips = st.number_input("Trips per Year", 0, 25, 3)
        passport = st.selectbox("Has Passport?", ["No", "Yes"])
        car = st.selectbox("Owns a Car?", ["No", "Yes"])

    st.subheader("Pitch Details")
    col3, col4 = st.columns(2)
    with col3:
        product = st.selectbox("Product Pitched", ["Basic", "Standard", "Deluxe", "Super Deluxe", "King"])
        pitch_duration = st.number_input("Pitch Duration (min)", 1, 60, 15)
    with col4:
        followups = st.number_input("Number of Follow-ups", 0, 10, 3)
        satisfaction = st.selectbox("Pitch Satisfaction Score", [1, 2, 3, 4, 5])

    if st.button("Predict"):
        row = pd.DataFrame([{
            "Age": age,
            "TypeofContact": contact,
            "CityTier": city_tier,
            "DurationOfPitch": pitch_duration,
            "Occupation": occupation,
            "Gender": gender,
            "NumberOfPersonVisiting": visitors,
            "NumberOfFollowups": followups,
            "ProductPitched": product,
            "PreferredPropertyStar": star_rating,
            "MaritalStatus": marital_status,
            "NumberOfTrips": trips,
            "Passport": 1 if passport == "Yes" else 0,
            "PitchSatisfactionScore": satisfaction,
            "OwnCar": 1 if car == "Yes" else 0,
            "NumberOfChildrenVisiting": children,
            "Designation": designation,
            "MonthlyIncome": income,
        }])

        pred = model.predict(row)[0]
        proba = model.predict_proba(row)[0][1] if hasattr(model, "predict_proba") else None

        if pred == 1:
            st.success("Likely to purchase the Wellness Tourism Package")
        else:
            st.warning("Unlikely to purchase the Wellness Tourism Package")

        if proba is not None:
            st.write(f"Purchase probability: {proba:.1%}")

        with st.expander("Input data"):
            st.dataframe(row)


if __name__ == "__main__":
    main()
