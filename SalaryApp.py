import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
import matplotlib.pyplot as plt

st.title("Salary Predictor")
st.write("Predict a salary given years of professional experience using linear regression.")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

with open(os.path.join(BASE_DIR, "Salaries.h5"), "rb") as f:
    model = pickle.load(f)

years = st.slider("Years of experience", 0.0, 15.0, 5.0, 0.1)

if st.button("Predict"):
    prediction = model.predict([[years]])[0]
    st.write(f"Predicted salary: **${prediction:,.2f}**")

    # Show the regression line for context
    fig, ax = plt.subplots()
    data = {
        "YearsExperience": [1.1, 1.3, 1.5, 2.0, 2.2, 2.9, 3.0, 3.2, 3.2, 3.7,
                           3.9, 4.0, 4.0, 4.1, 4.5, 4.9, 5.1, 5.3, 5.9, 6.0,
                           6.8, 7.1, 7.9, 8.2, 8.7, 9.0, 9.5, 9.6, 10.3, 10.5],
        "Salary":          [39343, 46205, 37731, 43525, 39891, 56642, 60150, 54445, 64445, 57189,
                           63218, 55794, 56957, 57081, 61111, 67938, 66029, 83088, 81363, 93940,
                           91738, 98273, 101302, 113812, 109431, 105582, 116969, 112635, 122391, 121872]
    }
    df = pd.DataFrame(data)
    xs = np.linspace(0, 15, 50).reshape(-1, 1)
    ax.scatter(df["YearsExperience"], df["Salary"], label="Training data")
    ax.plot(xs, model.predict(xs), color="red", label="Line of best fit")
    ax.scatter([years], [prediction], color="green", s=120, label="Your prediction", zorder=5)
    ax.set_xlabel("Years of experience")
    ax.set_ylabel("Salary ($)")
    ax.legend()
    st.pyplot(fig)
