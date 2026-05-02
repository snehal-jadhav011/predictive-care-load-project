import warnings
warnings.filterwarnings("ignore")

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import requests

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing


st.set_page_config(
    page_title="Predictive Forecasting of Care Load & Placement Demand",
    page_icon="📈",
    layout="wide"
)

DATA_PATH = "HHS_Unaccompanied_Alien_Children_Program.csv"


@dataclass
class ModelResult:
    name: str
    predictions: pd.Series
    mae: float
    rmse: float
    mape: float


def clean_numeric(series: pd.Series) -> pd.Series:
    return (
        series.astype(str)
        .str.replace(",", "", regex=False)
        .str.replace("*", "", regex=False)
        .replace({"nan": np.nan, "None": np.nan, "": np.nan})
        .pipe(pd.to_numeric, errors="coerce")
    )


@st.cache_data
def load_and_prepare_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)

    rename_map = {
        "Date": "date",
        "Children apprehended and placed in CBP custody*": "cbp_intake",
        "Children in CBP custody": "cbp_care",
        "Children transferred out of CBP custody": "cbp_transfer",
        "Children in HHS Care": "hhs_care",
        "Children discharged from HHS Care": "hhs_discharge",
    }

    df = df.rename(columns=rename_map)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    numeric_cols = ["cbp_intake", "cbp_care", "cbp_transfer", "hhs_care", "hhs_discharge"]

    for col in numeric_cols:
        df[col] = clean_numeric(df[col])

    df = df.dropna(subset=["date"])
    df = df.sort_values("date").drop_duplicates(subset=["date"], keep="last")
    df = df.set_index("date")

    df = df.asfreq("D")
    df[numeric_cols] = df[numeric_cols].interpolate(method="time").ffill().bfill()

    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    out["net_pressure"] = out["cbp_transfer"] - out["hhs_discharge"]

    for col in ["hhs_care", "hhs_discharge", "net_pressure", "cbp_transfer"]:
        for lag in [1, 7, 14, 21, 28]:
            out[f"{col}_lag_{lag}"] = out[col].shift(lag)

    for window in [7, 14, 28]:
        out[f"hhs_care_roll_mean_{window}"] = out["hhs_care"].shift(1).rolling(window).mean()
        out[f"hhs_care_roll_std_{window}"] = out["hhs_care"].shift(1).rolling(window).std()
        out[f"discharge_roll_mean_{window}"] = out["hhs_discharge"].shift(1).rolling(window).mean()
        out[f"net_pressure_roll_mean_{window}"] = out["net_pressure"].shift(1).rolling(window).mean()

    out["day_of_week"] = out.index.dayofweek
    out["month"] = out.index.month
    out["is_weekend"] = out["day_of_week"].isin([5, 6]).astype(int)

    return out.dropna()


def make_supervised(df_feat: pd.DataFrame, target: str, horizon: int):
    y = df_feat[target].shift(-horizon)
    X = df_feat.drop(columns=["hhs_care", "hhs_discharge"])
    valid = y.notna()
    return X.loc[valid], y.loc[valid]


def time_train_test_split(X: pd.DataFrame, y: pd.Series, test_size: float = 0.2):
    split_idx = int(len(X) * (1 - test_size))
    return X.iloc[:split_idx], X.iloc[split_idx:], y.iloc[:split_idx], y.iloc[split_idx:]


def mape_safe(y_true, y_pred) -> float:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    mask = y_true != 0

    if mask.sum() == 0:
        return np.nan

    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100


def evaluate_model(name, y_true, pred):
    pred_series = pd.Series(pred, index=y_true.index)

    mae = mean_absolute_error(y_true, pred_series)
    rmse = np.sqrt(mean_squared_error(y_true, pred_series))
    mape = mape_safe(y_true, pred_series)

    return ModelResult(
        name=name,
        predictions=pred_series,
        mae=mae,
        rmse=rmse,
        mape=mape
    )


@st.cache_data
def train_and_evaluate(
    df: pd.DataFrame,
    horizon: int,
    target: str
) -> Tuple[pd.DataFrame, Dict[str, ModelResult], List[str]]:

    df_feat = add_features(df)
    X, y = make_supervised(df_feat, target=target, horizon=horizon)

    X_train, X_test, y_train, y_test = time_train_test_split(X, y)

    results: Dict[str, ModelResult] = {}

    naive_pred = np.repeat(y_train.iloc[-1], len(y_test))
    results["Naive Persistence"] = evaluate_model("Naive Persistence", y_test, naive_pred)

    moving_avg_value = y_train.tail(7).mean()
    moving_avg_pred = np.repeat(moving_avg_value, len(y_test))
    results["7-Day Moving Average"] = evaluate_model("7-Day Moving Average", y_test, moving_avg_pred)

    try:
        arima_fit = ARIMA(y_train, order=(5, 1, 2)).fit()
        arima_pred = arima_fit.forecast(steps=len(y_test))
        arima_pred.index = y_test.index
        results["ARIMA"] = evaluate_model("ARIMA", y_test, arima_pred)
    except Exception:
        pass

    try:
        ets_fit = ExponentialSmoothing(
            y_train,
            trend="add",
            seasonal="add",
            seasonal_periods=7,
            initialization_method="estimated"
        ).fit()

        ets_pred = ets_fit.forecast(len(y_test))
        ets_pred.index = y_test.index
        results["Exponential Smoothing"] = evaluate_model(
            "Exponential Smoothing",
            y_test,
            ets_pred
        )
    except Exception:
        pass

    rf = RandomForestRegressor(
        n_estimators=300,
        max_depth=10,
        random_state=42,
        min_samples_leaf=3,
        n_jobs=-1
    )

    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)
    results["Random Forest"] = evaluate_model("Random Forest", y_test, rf_pred)

    gb = GradientBoostingRegressor(
        n_estimators=300,
        learning_rate=0.03,
        max_depth=3,
        random_state=42
    )

    gb.fit(X_train, y_train)
    gb_pred = gb.predict(X_test)
    results["Gradient Boosting"] = evaluate_model("Gradient Boosting", y_test, gb_pred)

    metrics = pd.DataFrame([
        {
            "Model": result.name,
            "MAE": round(result.mae, 2),
            "RMSE": round(result.rmse, 2),
            "MAPE (%)": round(result.mape, 2)
        }
        for result in results.values()
    ]).sort_values("MAE")

    return metrics, results, list(X.columns)


def train_final_ml_model(df: pd.DataFrame, target: str, horizon: int, model_name: str):
    df_feat = add_features(df)
    X, y = make_supervised(df_feat, target=target, horizon=horizon)

    if model_name == "Gradient Boosting":
        model = GradientBoostingRegressor(
            n_estimators=300,
            learning_rate=0.03,
            max_depth=3,
            random_state=42
        )
    else:
        model = RandomForestRegressor(
            n_estimators=300,
            max_depth=10,
            random_state=42,
            min_samples_leaf=3,
            n_jobs=-1
        )

    model.fit(X, y)
    return model, list(X.columns)


def forecast_statistical(df: pd.DataFrame, target: str, horizon: int, model_name: str):
    series = df[target].dropna()

    future_index = pd.date_range(
        series.index.max() + pd.Timedelta(days=1),
        periods=horizon,
        freq="D"
    )

    if model_name == "ARIMA":
        fit = ARIMA(series, order=(5, 1, 2)).fit()
        forecast_res = fit.get_forecast(steps=horizon)

        pred = forecast_res.predicted_mean
        conf = forecast_res.conf_int(alpha=0.2)

        out = pd.DataFrame({
            "date": future_index,
            "forecast": pred.values,
            "lower": conf.iloc[:, 0].values,
            "upper": conf.iloc[:, 1].values
        })

    else:
        fit = ExponentialSmoothing(
            series,
            trend="add",
            seasonal="add",
            seasonal_periods=7,
            initialization_method="estimated"
        ).fit()

        pred = fit.forecast(horizon)
        residual_std = np.std(fit.resid.dropna())

        out = pd.DataFrame({
            "date": future_index,
            "forecast": pred.values,
            "lower": pred.values - 1.28 * residual_std,
            "upper": pred.values + 1.28 * residual_std
        })

    out["lower"] = out["lower"].clip(lower=0)

    return out


def forecast_ml_direct(df: pd.DataFrame, target: str, horizon: int, model_name: str):
    future_dates = pd.date_range(
        df.index.max() + pd.Timedelta(days=1),
        periods=horizon,
        freq="D"
    )

    latest_features = add_features(df).iloc[[-1]]

    forecasts = []

    for h in range(1, horizon + 1):
        model, feature_cols = train_final_ml_model(
            df,
            target=target,
            horizon=h,
            model_name=model_name
        )

        pred = float(model.predict(latest_features[feature_cols])[0])
        forecasts.append(pred)

    forecast = np.array(forecasts)

    recent_std = df[target].tail(28).std()
    lower = np.clip(forecast - 1.28 * recent_std, a_min=0, a_max=None)
    upper = forecast + 1.28 * recent_std

    return pd.DataFrame({
        "date": future_dates,
        "forecast": forecast,
        "lower": lower,
        "upper": upper
    })


def plot_forecast(history: pd.Series, forecast_df: pd.DataFrame, title: str):
    fig, ax = plt.subplots(figsize=(12, 5))

    ax.plot(history.index, history.values, label="Historical")
    ax.plot(forecast_df["date"], forecast_df["forecast"], label="Forecast")

    ax.fill_between(
        forecast_df["date"],
        forecast_df["lower"],
        forecast_df["upper"],
        alpha=0.2,
        label="Uncertainty band"
    )

    ax.set_title(title)
    ax.set_xlabel("Date")
    ax.set_ylabel("Children")
    ax.legend()

    st.pyplot(fig)


def risk_summary(forecast_df: pd.DataFrame, capacity_threshold: float):
    max_forecast = float(forecast_df["forecast"].max())
    breach_days = int((forecast_df["forecast"] > capacity_threshold).sum())

    if breach_days > 0:
        first_breach_date = forecast_df.loc[
            forecast_df["forecast"] > capacity_threshold,
            "date"
        ].iloc[0]

        lead_time = (first_breach_date - forecast_df["date"].min()).days + 1
        status = f"High risk: forecast exceeds threshold in {lead_time} day(s)."

    elif max_forecast > capacity_threshold * 0.9:
        status = "Moderate risk: forecast is within 90% of threshold."

    else:
        status = "Low risk: forecast remains below threshold."

    return status, breach_days, max_forecast

def detect_surge(forecast_df: pd.DataFrame):
    growth = forecast_df["forecast"].pct_change().mean() * 100

    if growth > 5:
        return "🚨 Rapid surge expected", growth
    elif growth > 2:
        return "⚠️ Moderate growth trend", growth
    else:
        return "✅ Stable trend", growth


def simulate_scenario(df, target, horizon, model_name, intake_multiplier=1.0):
    df_sim = df.copy()
    df_sim["cbp_transfer"] = df_sim["cbp_transfer"] * intake_multiplier

    if model_name in ["ARIMA", "Exponential Smoothing"]:
        return forecast_statistical(df_sim, target, horizon, model_name)
    else:
        return forecast_ml_direct(df_sim, target, horizon, model_name)


def forecast_confidence(metrics):
    best = metrics.iloc[0]
    mape = best["MAPE (%)"]

    if mape < 10:
        return "High confidence"
    elif mape < 20:
        return "Moderate confidence"
    else:
        return "Low confidence"
    
def real_time_alert_system(
    latest_hhs,
    latest_pressure,
    forecast_df,
    capacity_threshold
):
    peak_forecast = forecast_df["forecast"].max()
    avg_growth = forecast_df["forecast"].pct_change().mean() * 100
    breach_days = (forecast_df["forecast"] > capacity_threshold).sum()

    if peak_forecast >= capacity_threshold:
        level = "🔴 CRITICAL"
        message = "Forecasted care load exceeds capacity threshold. Immediate resource planning is required."
        action = "Activate surge staffing, prepare additional shelter capacity, and review discharge acceleration options."

    elif peak_forecast >= capacity_threshold * 0.90:
        level = "🟠 WARNING"
        message = "Forecasted care load is within 90% of capacity threshold."
        action = "Prepare contingency staffing and monitor intake/discharge balance daily."

    elif avg_growth > 2 or latest_pressure > 0:
        level = "🟡 WATCH"
        message = "System pressure is increasing or forecast trend is rising."
        action = "Monitor transfers, discharges, and placement pipeline closely."

    else:
        level = "🟢 NORMAL"
        message = "Forecast remains stable and below capacity threshold."
        action = "Continue routine monitoring."

    return {
        "level": level,
        "message": message,
        "action": action,
        "peak_forecast": peak_forecast,
        "avg_growth": avg_growth,
        "breach_days": breach_days
    }

def generate_alert_history(df, forecast_df, capacity_threshold):
    history = df[["hhs_care", "cbp_transfer", "hhs_discharge"]].tail(30).copy()
    history["net_pressure"] = history["cbp_transfer"] - history["hhs_discharge"]

    history["alert_level"] = "🟢 NORMAL"
    history.loc[history["hhs_care"] >= capacity_threshold * 0.90, "alert_level"] = "🟠 WARNING"
    history.loc[history["hhs_care"] >= capacity_threshold, "alert_level"] = "🔴 CRITICAL"
    history.loc[
        (history["net_pressure"] > 0) & (history["hhs_care"] < capacity_threshold * 0.90),
        "alert_level"
    ] = "🟡 WATCH"

    forecast_alerts = forecast_df[["date", "forecast"]].copy()
    forecast_alerts = forecast_alerts.rename(columns={"date": "date", "forecast": "hhs_care"})
    forecast_alerts = forecast_alerts.set_index("date")
    forecast_alerts["cbp_transfer"] = np.nan
    forecast_alerts["hhs_discharge"] = np.nan
    forecast_alerts["net_pressure"] = np.nan

    forecast_alerts["alert_level"] = "🟢 NORMAL"
    forecast_alerts.loc[forecast_alerts["hhs_care"] >= capacity_threshold * 0.90, "alert_level"] = "🟠 WARNING"
    forecast_alerts.loc[forecast_alerts["hhs_care"] >= capacity_threshold, "alert_level"] = "🔴 CRITICAL"

    combined = pd.concat([history, forecast_alerts], axis=0)
    combined = combined.reset_index().rename(columns={"index": "date"})

    return combined

def data_quality_report(df: pd.DataFrame):
    required_cols = [
        "cbp_intake",
        "cbp_care",
        "cbp_transfer",
        "hhs_care",
        "hhs_discharge"
    ]

    report = {}

    report["Total Rows"] = len(df)
    report["Start Date"] = df.index.min().date()
    report["End Date"] = df.index.max().date()
    report["Duplicate Dates"] = df.index.duplicated().sum()
    report["Missing Values"] = int(df[required_cols].isna().sum().sum())
    report["Negative Values"] = int((df[required_cols] < 0).sum().sum())

    expected_days = pd.date_range(df.index.min(), df.index.max(), freq="D")
    missing_dates = expected_days.difference(df.index)

    report["Missing Dates"] = len(missing_dates)

    spike_count = 0
    for col in required_cols:
        rolling_mean = df[col].rolling(7).mean()
        rolling_std = df[col].rolling(7).std()
        spikes = df[col] > rolling_mean + (3 * rolling_std)
        spike_count += int(spikes.sum())

    report["Potential Spikes"] = spike_count

    return pd.DataFrame(
        list(report.items()),
        columns=["Check", "Result"]
    )

def walk_forward_validation(df, target, horizon=7, step_size=14):
    df_feat = add_features(df)
    X, y = make_supervised(df_feat, target=target, horizon=horizon)

    results = []

    start = int(len(X) * 0.5)

    for split in range(start, len(X) - horizon, step_size):
        X_train = X.iloc[:split]
        y_train = y.iloc[:split]

        X_test = X.iloc[split:split + horizon]
        y_test = y.iloc[split:split + horizon]

        model = RandomForestRegressor(
            n_estimators=200,
            max_depth=10,
            random_state=42,
            min_samples_leaf=3,
            n_jobs=-1
        )

        model.fit(X_train, y_train)
        pred = model.predict(X_test)

        mae = mean_absolute_error(y_test, pred)
        rmse = np.sqrt(mean_squared_error(y_test, pred))
        mape = mape_safe(y_test, pred)

        results.append({
            "Validation Date": y_test.index.max().date(),
            "MAE": round(mae, 2),
            "RMSE": round(rmse, 2),
            "MAPE (%)": round(mape, 2)
        })

    return pd.DataFrame(results)

def detect_model_drift(wf_results: pd.DataFrame):
    if wf_results.empty or len(wf_results) < 4:
        return {
            "status": "Insufficient validation history",
            "baseline_mape": np.nan,
            "recent_mape": np.nan,
            "drift_ratio": np.nan
        }

    baseline_mape = wf_results["MAPE (%)"].iloc[:3].mean()
    recent_mape = wf_results["MAPE (%)"].iloc[-3:].mean()

    drift_ratio = recent_mape / baseline_mape if baseline_mape != 0 else np.nan

    if drift_ratio > 1.25:
        status = "🔴 Model drift detected"
    elif drift_ratio > 1.10:
        status = "🟠 Possible drift warning"
    else:
        status = "🟢 No significant drift"

    return {
        "status": status,
        "baseline_mape": baseline_mape,
        "recent_mape": recent_mape,
        "drift_ratio": drift_ratio
    }

def forecast_from_api(target, horizon, api_url="http://127.0.0.1:8002/predict"):
    try:
        response = requests.post(
            api_url,
            json={
                "target": target,
                "horizon": horizon
            },
            timeout=20
        )

        response.raise_for_status()
        data = response.json()

        forecast_df = pd.DataFrame(data["predictions"])
        forecast_df["date"] = pd.to_datetime(forecast_df["date"])
        forecast_df["lower"] = forecast_df["forecast"] * 0.95
        forecast_df["upper"] = forecast_df["forecast"] * 1.05

        return forecast_df, True

    except Exception as e:
        st.warning(f"API unavailable, using local model instead. Reason: {e}")
        return None, False

st.title("📈 Predictive Forecasting of Care Load & Placement Demand")

try:
    res = requests.get("http://127.0.0.1:8002/health", timeout=2)
    
    if res.status_code == 200:
        st.success("✅ API is live")
    else:
        st.warning("⚠️ API responding but unhealthy")

except requests.exceptions.RequestException:
    st.error("❌ API is down")

st.caption(
    "UAC/HHS operational forecasting dashboard for care load, discharge demand, and capacity stress signals."
)

df = load_and_prepare_data(DATA_PATH)

with st.sidebar:
    st.header("Controls")

    try:
        res = requests.get("http://127.0.0.1:8002/health", timeout=2)
        if res.status_code == 200:
            st.success("API: LIVE")
        else:
            st.warning("API: ISSUE")
    except:
        st.error("API: DOWN")

    target_label = st.selectbox(
        "Forecast target",
        ["Children in HHS Care", "Children discharged from HHS Care"],
        key="target_selectbox"
    )

    target = "hhs_care" if target_label == "Children in HHS Care" else "hhs_discharge"

    horizon = st.slider(
        "Forecast horizon in days",
        min_value=7,
        max_value=30,
        value=14,
        step=1,
        key="horizon_slider"
    )

    model_choice = st.selectbox(
        "Forecast model",
        ["Random Forest", "Gradient Boosting", "ARIMA", "Exponential Smoothing"],
        key="model_selectbox"
    )

    default_threshold = int(df["hhs_care"].quantile(0.90))

    capacity_threshold = st.number_input(
        "Capacity stress threshold",
        min_value=0,
        value=default_threshold,
        step=100,
        key="capacity_threshold_input"
    )

    st.divider()
    st.subheader("Scenario Simulation")

    scenario = st.slider(
        "Increase CBP Transfers (%)",
        min_value=0,
        max_value=50,
        value=0,
        step=5,
        key="scenario_slider"
    )

    scenario_multiplier = 1 + (scenario / 100)

    st.divider()
    st.write("Dataset range")
    st.write(f"{df.index.min().date()} → {df.index.max().date()}")

latest_hhs = df["hhs_care"].iloc[-1]
latest_discharge = df["hhs_discharge"].iloc[-1]
latest_pressure = (df["cbp_transfer"] - df["hhs_discharge"]).iloc[-1]

k1, k2, k3, k4 = st.columns(4)

k1.metric("Latest HHS Care Load", f"{latest_hhs:,.0f}")
k2.metric("Latest Daily Discharges", f"{latest_discharge:,.0f}")
k3.metric("Latest Net Pressure", f"{latest_pressure:,.0f}")
k4.metric("Capacity Threshold", f"{capacity_threshold:,.0f}")

st.subheader("0. Data Quality Monitoring")

dq_report = data_quality_report(df)

st.dataframe(dq_report, use_container_width=True)

if dq_report.loc[dq_report["Check"] == "Missing Values", "Result"].iloc[0] > 0:
    st.warning("Missing values detected. Review preprocessing strategy.")
elif dq_report.loc[dq_report["Check"] == "Negative Values", "Result"].iloc[0] > 0:
    st.warning("Negative values detected. Validate source data.")
else:
    st.success("Data quality checks passed.")

st.subheader("1. Historical Operational Trends")

hist_cols = st.columns(2)

with hist_cols[0]:
    st.line_chart(df[["hhs_care"]])

with hist_cols[1]:
    st.line_chart(df[["cbp_transfer", "hhs_discharge"]])


st.subheader("2. Model Comparison")

with st.spinner("Training and evaluating models..."):
    metrics, results, feature_cols = train_and_evaluate(
        df,
        horizon=horizon,
        target=target
    )

st.dataframe(metrics, use_container_width=True)

best_model = metrics.iloc[0]["Model"]
st.info(f"Best model by MAE for the selected target/horizon: **{best_model}**")

st.subheader("Model Accuracy Summary")

best = metrics.iloc[0]

st.success(
    f"Best Model: {best['Model']}\n\n"
    f"MAE: {best['MAE']}\n"
    f"RMSE: {best['RMSE']}\n"
    f"MAPE: {best['MAPE (%)']}%\n\n"
    f"Interpretation:\n"
    f"Model predictions are within ~{best['MAPE (%)']}% error."
)

st.subheader("3. Backtest Performance")

model_list = list(results.keys())
best_model_name = metrics.iloc[0]["Model"]

default_index = model_list.index(best_model_name) if best_model_name in model_list else 0

selected_eval_model = st.selectbox(
    "Choose model to view backtest",
    model_list,
    index=default_index,
    key="backtest_selectbox"
)

st.subheader("4. Future Forecast & Uncertainty")

with st.spinner("Generating forecast..."):
    forecast_df, api_used = forecast_from_api(
        target=target,
        horizon=horizon
    )

    if not api_used:
        forecast_df = simulate_scenario(
            df,
            target=target,
            horizon=horizon,
            model_name=model_choice,
            intake_multiplier=scenario_multiplier
        )

if api_used:
    st.success("Forecast generated using FastAPI backend.")
else:
    st.info("Forecast generated using local Streamlit model.")
history_window = df[target].tail(120)

plot_forecast(
    history_window,
    forecast_df,
    title=f"{target_label} forecast using {model_choice}"
)

st.dataframe(
    forecast_df.assign(date=forecast_df["date"].dt.date).round(2),
    use_container_width=True
)

st.subheader("5. Walk-Forward Validation")

with st.spinner("Running walk-forward validation..."):
    wf_results = walk_forward_validation(
        df,
        target=target,
        horizon=7,
        step_size=14
    )

st.dataframe(wf_results, use_container_width=True)

if not wf_results.empty:
    avg_mape = wf_results["MAPE (%)"].mean()
    st.metric("Average Walk-Forward MAPE", f"{avg_mape:.2f}%")

    st.line_chart(wf_results.set_index("Validation Date")[["MAPE (%)"]])

    if avg_mape < 10:
        st.success("Walk-forward validation indicates strong model reliability.")
    elif avg_mape < 20:
        st.warning("Walk-forward validation indicates moderate model reliability.")
    else:
        st.error("Walk-forward validation indicates weak model reliability.")

st.subheader("6. Model Drift Detection")

drift = detect_model_drift(wf_results)

d1, d2, d3 = st.columns(3)

d1.metric("Baseline MAPE", f"{drift['baseline_mape']:.2f}%")
d2.metric("Recent MAPE", f"{drift['recent_mape']:.2f}%")
d3.metric("Drift Ratio", f"{drift['drift_ratio']:.2f}x")

if "detected" in drift["status"]:
    st.error(drift["status"])
    st.info("Recommendation: retrain the model and review recent operational changes.")
elif "warning" in drift["status"]:
    st.warning(drift["status"])
    st.info("Recommendation: monitor model performance more frequently.")
else:
    st.success(drift["status"])

st.subheader("Model Retraining Control")

st.write(
    "Use this when new data is added or model drift is detected."
)

if st.button("Retrain Model"):
    st.cache_data.clear()
    st.success("Model cache cleared. Please refresh the app or rerun to retrain with latest data.")

st.subheader("7.🚨 Real-Time Operational Alert System")

alert = real_time_alert_system(
    latest_hhs=latest_hhs,
    latest_pressure=latest_pressure,
    forecast_df=forecast_df,
    capacity_threshold=capacity_threshold
)

if "CRITICAL" in alert["level"]:
    st.error(f"{alert['level']}: {alert['message']}")
elif "WARNING" in alert["level"]:
    st.warning(f"{alert['level']}: {alert['message']}")
elif "WATCH" in alert["level"]:
    st.warning(f"{alert['level']}: {alert['message']}")
else:
    st.success(f"{alert['level']}: {alert['message']}")

a1, a2, a3 = st.columns(3)

a1.metric("Peak Forecast", f"{alert['peak_forecast']:,.0f}")
a2.metric("Avg Forecast Growth", f"{alert['avg_growth']:.2f}%")
a3.metric("Days Above Threshold", int(alert["breach_days"]))

st.info(f"Recommended Action: {alert['action']}")

st.subheader("8.📋 Alert History & Trend Tracking")

alert_history = generate_alert_history(
    df,
    forecast_df,
    capacity_threshold
)

st.dataframe(
    alert_history.assign(date=alert_history["date"].dt.date).tail(45),
    use_container_width=True
)

trend_df = alert_history.set_index("date")[["hhs_care"]]

st.line_chart(trend_df)

critical_count = (alert_history["alert_level"] == "🔴 CRITICAL").sum()
warning_count = (alert_history["alert_level"] == "🟠 WARNING").sum()
watch_count = (alert_history["alert_level"] == "🟡 WATCH").sum()

c1, c2, c3 = st.columns(3)
c1.metric("Critical Days", int(critical_count))
c2.metric("Warning Days", int(warning_count))
c3.metric("Watch Days", int(watch_count))


st.subheader("9. Early-Warning Capacity Signal")

if target == "hhs_care":
    status, breach_days, max_forecast = risk_summary(
        forecast_df,
        capacity_threshold
    )

    if "High risk" in status:
        st.error(status)
    elif "Moderate risk" in status:
        st.warning(status)
    else:
        st.success(status)

    r1, r2, r3 = st.columns(3)

    r1.metric("Max Forecasted Care Load", f"{max_forecast:,.0f}")
    r2.metric("Days Above Threshold", breach_days)
    r3.metric("Forecast Stability Index", f"{forecast_df['forecast'].std():,.1f}")

else:
    st.info(
        "Capacity breach alert is mainly used for HHS care load. "
        "For discharge demand, monitor rising forecasted placements."
    )


if model_choice in ["Random Forest", "Gradient Boosting"]:
    st.subheader("6. Feature Importance")

    final_model, final_features = train_final_ml_model(
        df,
        target=target,
        horizon=horizon,
        model_name=model_choice
    )

    if hasattr(final_model, "feature_importances_"):
        imp = pd.DataFrame({
            "Feature": final_features,
            "Importance": final_model.feature_importances_
        }).sort_values("Importance", ascending=False).head(15)

        st.bar_chart(imp.set_index("Feature"))

st.subheader("10. Production Readiness Summary")

readiness_items = {
    "Data Quality Monitoring": "Implemented",
    "Model Comparison": "Implemented",
    "Walk-Forward Validation": "Implemented",
    "Model Drift Detection": "Implemented",
    "Scenario Simulation": "Implemented",
    "Real-Time Alert System": "Implemented",
    "Alert History Tracking": "Implemented",
    "Retraining Control": "Implemented",
    "Forecast Explainability": "Implemented"
}

readiness_df = pd.DataFrame(
    list(readiness_items.items()),
    columns=["Production Capability", "Status"]
)

st.dataframe(readiness_df, use_container_width=True)

st.success(
    "This project now includes core production ML monitoring components: "
    "data validation, model validation, drift detection, retraining control, "
    "scenario analysis, alerting, and explainability."
)        


st.subheader("11. Executive Interpretation")

st.markdown(
    """
**How to use this dashboard:**

- Use **HHS Care Load** forecast to plan shelter, medical, casework, and placement capacity.
- Use **Discharge Demand** forecast to estimate sponsor-placement workload.
- Compare machine learning and statistical models instead of trusting one model blindly.
- Treat the uncertainty band as a planning range, not an exact prediction.
- Capacity warnings are triggered when forecasted HHS care load exceeds the selected operational threshold.
"""
)