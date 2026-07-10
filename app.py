import streamlit as st
import numpy as np
import pandas as pd

from tensorflow.keras.models import load_model

st.set_page_config(
    page_title="CryptoCast",
    page_icon="₿",
    layout="wide"
)

st.title("₿ CryptoCast")

st.write(
    "Multi-Horizon Bitcoin Price Forecasting Using Deep Learning"
)

model_name = st.sidebar.selectbox(

    "Select Model",

    [
        "CNN",
        "RNN",
        "LSTM",
        "Transformer"
    ]

)

forecast = st.sidebar.selectbox(

    "Forecast Horizon",

    [
        "1 Day",
        "3 Day",
        "7 Day"
    ]

)

forecast_days = forecast.split()[0]

model_path = (
    f"saved_models/"
    f"{model_name.lower()}_{forecast_days}d.keras"
)

model = load_model(model_path)

results = pd.read_csv(
    "reports/model_results.csv"
)

selected = results[
    (results["Model"] == model_name)
    &
    (results["Horizon"] == forecast)
]

st.subheader("Performance")

c1, c2, c3 = st.columns(3)

c1.metric("MAE", round(selected.iloc[0]["MAE"],4))
c2.metric("RMSE", round(selected.iloc[0]["RMSE"],4))
c3.metric("MAPE", round(selected.iloc[0]["MAPE"],2))

X_test = np.load(
    f"data/X_test_{forecast_days}d.npy"
)

sample = X_test[-1]

prediction = model.predict(
    sample.reshape(1,*sample.shape),
    verbose=0
)

st.subheader("Prediction")

st.write(prediction.flatten())

chart = pd.DataFrame({

    "Prediction": prediction.flatten()

})

st.line_chart(chart)

overall_best = results.loc[results["MAE"].idxmin()]

st.subheader("🏆 Overall Best Model")

c1, c2, c3 = st.columns(3)

c1.metric("Model", overall_best["Model"])
c2.metric("Horizon", overall_best["Horizon"])
c3.metric("MAE", round(overall_best["MAE"], 4))

st.write(f"**RMSE:** {overall_best['RMSE']:.4f}")
st.write(f"**MAPE:** {overall_best['MAPE']:.2f}%")

st.subheader("🥇 Best Model by Forecast Horizon")

best_by_horizon = (
    results.loc[results.groupby("Horizon")["MAE"].idxmin()]
    .sort_values("Horizon")
)

st.dataframe(best_by_horizon, use_container_width=True)

st.subheader("🏅 Horizon Winners")

for _, row in best_by_horizon.iterrows():

    st.success(
        f"{row['Horizon']} → {row['Model']} "
        f"(MAE: {row['MAE']:.4f})"
    )

ranking = results.sort_values("MAE").reset_index(drop=True)

ranking.index = ranking.index + 1

st.subheader("📊 Overall Model Ranking")

st.dataframe(ranking, use_container_width=True)

chart = results.pivot(
    index="Model",
    columns="Horizon",
    values="MAE"
)

st.subheader("📈 MAE Comparison Across Horizons")

st.bar_chart(chart)