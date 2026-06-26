import numpy as np
import pandas as pd
import streamlit as st
import pickle as pkl

df=pd.read_csv("final_data.xls")

st.title("Car Price Prediction Project")

companies=sorted(df["company"].unique())
company=st.sidebar.selectbox("select company",companies)
names=sorted(df["name"].unique())
name=st.sidebar.selectbox("select name",names)
year=st.sidebar.number_input("Enter year",min_value=2000,max_value=2024,step=1)
kms_driven=st.sidebar.number_input("Enter kilometers driven",min_value=10000,max_value=400000,step=5000)
fuel_type=st.sidebar.selectbox("select fuel type",["Petrol", "Diesel"])

if st.sidebar.button("Predict Price"):
    model = pkl.load(open("model.pkl", "rb+"))
    data = [[company, name, year, kms_driven, fuel_type]]
    columns = ['company', 'name', 'year', 'kms_driven', 'fuel_type']
    df = pd.DataFrame(data, columns=columns)
    st.write(df)
    result = model.predict(df)
    st.write("Predicted price:", round(result[0,0]))
