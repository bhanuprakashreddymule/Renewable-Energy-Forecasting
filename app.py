
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import json

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Renewable Energy Intelligence",
    page_icon="⚡",
    layout="wide"
)

# Dashboard styling
st.markdown("""
<style>
.stApp {
    background-color: #0B1120;
    color: #F1F5F9;
}
[data-testid="stSidebar"] {
    background-color: #111827;
}
[data-testid="stMetric"] {
    background-color: #162235;
    border: 1px solid #26364A;
    padding: 18px;
    border-radius: 12px;
}
[data-testid="stMetricValue"] {
    color: #34D399;
}
h1, h2, h3 {
    color: #F1F5F9;
}
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_data():

    energy = pd.read_csv(
        BASE_DIR / "data" / "cleaned_energy_data.csv",
        parse_dates=["timestamp"]
    )

    results = pd.read_csv(
        BASE_DIR / "reports" / "model_results.csv"
    )

    predictions = pd.read_csv(
        BASE_DIR / "reports" / "test_predictions.csv",
        parse_dates=["timestamp"]
    )

    importance = pd.read_csv(
        BASE_DIR / "reports" / "feature_importance.csv"
    )

    with open(
        BASE_DIR / "models" / "metadata.json"
    ) as file:
        metadata = json.load(file)

    return energy, results, predictions, importance, metadata


energy, results, predictions, importance, metadata = load_data()

best_name = metadata["best_model"]

best = results[
    results["Model"] == best_name
].iloc[0]

baseline = results[
    results["Model"] == "Persistence Baseline"
].iloc[0]

improvement = (
    (baseline["RMSE"] - best["RMSE"])
    / baseline["RMSE"] * 100
)

# Sidebar
st.sidebar.title("⚡ ENERGY INTELLIGENCE")

st.sidebar.caption(
    "Germany | Renewable Power Analytics"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Energy Analytics",
        "Model Performance",
        "Forecast Explorer",
        "Explainable AI"
    ]
)

st.sidebar.divider()

st.sidebar.markdown("**Developed by**")
st.sidebar.write("Bhanu Prakash Reddy Mule")

st.sidebar.markdown("**Data source**")
st.sidebar.markdown(
    "[Open Power System Data]"
    "(https://data.open-power-system-data.org/time_series/)"
)

st.sidebar.caption("Historical dataset | 2015–2020")


def show_chart(fig):

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0B1120",
        plot_bgcolor="#111827",
        margin=dict(l=30, r=30, t=60, b=30)
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# PAGE 1: OVERVIEW
if page == "Overview":

    st.title("Renewable Energy Intelligence")

    st.caption(
        "Explainable AI for Renewable Energy "
        "Forecasting in Germany"
    )

    st.divider()

    a, b, c, d = st.columns(4)

    a.metric(
        "Peak Generation",
        f"{energy['renewable_generation'].max():,.0f} MW"
    )

    b.metric(
        "Forecast Horizon",
        "24 Hours"
    )

    c.metric(
        "Best Model R²",
        f"{best['R2']:.4f}"
    )

    d.metric(
        "RMSE Improvement",
        f"{improvement:.2f}%"
    )

    st.subheader("Historical Renewable Power Generation")

    monthly = energy.set_index(
        "timestamp"
    ).resample("MS")[
        "renewable_generation"
    ].mean().reset_index()

    fig = px.area(
        monthly,
        x="timestamp",
        y="renewable_generation",
        color_discrete_sequence=["#10B981"],
        labels={
            "timestamp": "Date",
            "renewable_generation": "Average generation (MW)"
        }
    )

    show_chart(fig)

    left, right = st.columns(2)

    with left:

        st.subheader("Project Objective")

        st.write(
            "Forecast Germany's combined wind and "
            "solar electricity generation 24 hours ahead "
            "using historical generation patterns "
            "and calendar features."
        )

    with right:

        st.subheader("Research Findings")

        st.write(
            f"{best_name} was selected using "
            "validation RMSE."
        )

        st.write(
            f"The selected model reduced test RMSE "
            f"by {improvement:.2f}% compared with "
            "the persistence baseline."
        )


# PAGE 2: ENERGY ANALYTICS
elif page == "Energy Analytics":

    st.title("Renewable Energy Analytics")

    energy["year"] = energy["timestamp"].dt.year

    years = sorted(energy["year"].unique())

    selected_years = st.multiselect(
        "Select years",
        years,
        default=years
    )

    filtered = energy[
        energy["year"].isin(selected_years)
    ]

    if filtered.empty:

        st.warning("Select at least one year.")
        st.stop()

    monthly = filtered.set_index(
        "timestamp"
    ).resample("MS")[
        ["solar_generation", "wind_generation"]
    ].mean().reset_index()

    fig = px.line(
        monthly,
        x="timestamp",
        y=["solar_generation", "wind_generation"],
        title="Wind vs Solar Generation",
        color_discrete_sequence=["#F59E0B", "#38BDF8"],
        labels={"value": "Generation (MW)"}
    )

    show_chart(fig)

    hourly = filtered.groupby(
        filtered["timestamp"].dt.hour
    )[
        ["solar_generation", "wind_generation"]
    ].mean().reset_index()

    fig = px.line(
        hourly,
        x="timestamp",
        y=["solar_generation", "wind_generation"],
        markers=True,
        title="Average Hourly Generation (UTC)",
        color_discrete_sequence=["#F59E0B", "#38BDF8"],
        labels={
            "timestamp": "Hour",
            "value": "Generation (MW)"
        }
    )

    show_chart(fig)

    st.subheader("Statistical Summary")

    st.dataframe(
        filtered[
            [
                "solar_generation",
                "wind_generation",
                "renewable_generation"
            ]
        ].describe().round(2),
        use_container_width=True
    )


# PAGE 3: MODEL PERFORMANCE
elif page == "Model Performance":

    st.title("Machine Learning Performance")

    st.success(f"Selected Model: {best_name}")

    a, b, c = st.columns(3)

    a.metric("MAE", f"{best['MAE']:,.2f} MW")
    b.metric("RMSE", f"{best['RMSE']:,.2f} MW")
    c.metric("R² Score", f"{best['R2']:.4f}")

    metric = st.selectbox(
        "Evaluation metric",
        ["RMSE", "MAE", "R2"]
    )

    fig = px.bar(
        results,
        x="Model",
        y=metric,
        color="Model",
        text_auto=".3s",
        title=f"Model Comparison — {metric}"
    )

    show_chart(fig)

    st.subheader("Complete Test Results")

    st.dataframe(
        results.round(4),
        hide_index=True,
        use_container_width=True
    )

    st.info(
        "Lower MAE and RMSE indicate better performance. "
        "Higher R² is preferable. R² is not "
        "classification accuracy."
    )


# PAGE 4: FORECAST EXPLORER
elif page == "Forecast Explorer":

    st.title("24-Hour Forecast Explorer")

    st.caption(
        "Explore out-of-sample historical forecasts "
        "from the held-out test period."
    )

    model_name = st.selectbox(
        "Select forecasting model",
        results["Model"].tolist(),
        index=results["Model"].tolist().index(best_name)
    )

    dates = sorted(
        predictions["timestamp"].dt.date.unique()
    )

    selected_date = st.selectbox(
        "Select forecast date (UTC)",
        dates
    )

    daily = predictions[
        predictions["timestamp"].dt.date == selected_date
    ].copy()

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=daily["timestamp"],
        y=daily["Actual"],
        name="Actual Generation",
        line=dict(color="#38BDF8", width=3)
    ))

    fig.add_trace(go.Scatter(
        x=daily["timestamp"],
        y=daily[model_name],
        name="Predicted Generation",
        line=dict(
            color="#F59E0B",
            width=3,
            dash="dash"
        )
    ))

    fig.update_layout(
        title="Actual vs Predicted Generation",
        yaxis_title="Generation (MW)",
        xaxis_title="Time (UTC)"
    )

    show_chart(fig)

    daily["Absolute Error"] = (
        daily["Actual"] - daily[model_name]
    ).abs()

    a, b, c = st.columns(3)

    a.metric(
        "Average Actual",
        f"{daily['Actual'].mean():,.0f} MW"
    )

    b.metric(
        "Average Predicted",
        f"{daily[model_name].mean():,.0f} MW"
    )

    c.metric(
        "Daily MAE",
        f"{daily['Absolute Error'].mean():,.0f} MW"
    )

    st.dataframe(
        daily[
            [
                "timestamp",
                "Actual",
                model_name,
                "Absolute Error"
            ]
        ].round(2),
        hide_index=True,
        use_container_width=True
    )

    st.download_button(
        "Download Forecast Results",
        daily.to_csv(index=False),
        file_name="forecast_results.csv",
        mime="text/csv"
    )


# PAGE 5: EXPLAINABLE AI
elif page == "Explainable AI":

    st.title("Explainable Artificial Intelligence")

    st.write(
        "SHAP identifies how individual features "
        "contribute to the selected model's predictions."
    )

    top = importance.head(15).sort_values("Importance")

    fig = px.bar(
        top,
        x="Importance",
        y="Feature",
        orientation="h",
        title="Global SHAP Feature Importance",
        color_discrete_sequence=["#10B981"],
        labels={
            "Importance": "Mean absolute SHAP value (MW)"
        }
    )

    show_chart(fig)

    st.subheader("SHAP Summary Analysis")

    st.image(
        str(BASE_DIR / "images" / "09_shap_summary.png")
    )

    st.subheader("Individual Prediction Explanation")

    st.image(
        str(
            BASE_DIR / "images"
            / "11_prediction_explanation.png"
        )
    )

    st.info(
        "SHAP values explain model behaviour, "
        "not causal relationships. Explanations "
        "refer to predictions before non-negative clipping."
    )

# Footer
st.divider()

st.caption(
    "Renewable Energy Intelligence | "
    "Independent educational Data Science project | "
    "Historical forecasting, not live grid predictions"
)
