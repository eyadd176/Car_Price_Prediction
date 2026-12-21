from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from xgboost import XGBRegressor

st.set_page_config(page_title="Used car prices | Egypt")
folder = Path(__file__).parent


@st.cache_resource
def load_model():
    model = XGBRegressor(enable_categorical=True)
    model.load_model(folder / "car_price.json")
    return model


model = load_model()
options = pd.read_csv(folder / "car_options.csv", keep_default_na=False)

st.title("Used car price estimator")
st.caption("Egypt · August 2026 listings. Change any detail to update the estimate.")

left, right = st.columns(2)
brands = sorted(options["brand"].unique())
brand = left.selectbox("Brand", brands, index=brands.index("Toyota"))
cars = options[options["brand"] == brand]
name = right.selectbox("Model", cars["model"].unique())
cars = cars[cars["model"] == name]

left, right = st.columns(2)
years = sorted(cars["year"].unique(), reverse=True)
year = left.selectbox("Model year", years, index=years.index(cars["year"].iloc[0]))
mileage = right.number_input("Mileage (km)", min_value=10, max_value=900000,value=100000, step=1000)
cars = cars[cars["year"] == year]

left, right = st.columns(2)
gear = left.selectbox("Transmission", cars["transmission"].unique())
cars = cars[cars["transmission"] == gear]
fuel = right.selectbox("Fuel type", cars["fuel"].unique(),format_func=lambda value: "Petrol" if value == "Gas" else value)


car = pd.DataFrame({
    "brand": [brand], "model": [name], "year": [year],
    "mileage_km": [float(mileage)], "transmission": [gear], "fuel": [fuel]})
for col in ["brand", "model", "transmission", "fuel"]:
    car[col] = car[col].astype("category")


price = np.exp(model.predict(car)[0])
count = cars.loc[cars["fuel"] == fuel, "listings"].sum()

with st.container(border=True):
    st.metric("Estimated asking price", f"{price:,.0f} EGP")
    st.write(f"**{year} {brand} {name}** · {mileage:,} km")
    if count == 1:
        st.caption("Only one training listing matched these specifications, excluding mileage. Treat this estimate with caution.")
    else:
        st.caption(f"{count} training listings matched this model, year, transmission and fuel type.")

st.caption("Actual sale prices can vary with trim, condition and accident history.")
