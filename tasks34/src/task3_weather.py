"""Task 3: next-step CO2 forecasting from the previous two hours of weather data.

Pipeline
--------
1. Remove the duplicated timestamp and convert the -9999 sentinel to NaN.
2. Linearly interpolate sensor gaps for features, but keep a separate mask for
   observed CO2 values.  A supervised example is only used when the 12 input
   CO2 values and the target CO2 value are observed and all 13 timestamps are
   exactly 10 minutes apart.
3. Summarise the 12 x 21 window into level, mean, variability, first value,
   2-hour change, and least-squares slope features (21 * 6 = 126 features),
   and add four calendar features (hour-of-day and day-of-year sin/cos).
4. Forecast the residual y_{t+1} - CO2_t with Ridge regression and a 5-seed
   MLP ensemble, and combine the two residual forecasts with equal weights.
5. Evaluate with a chronological 80/20 train/test split.  Model/feature choices
   were examined with rolling-origin validation blocks *inside* the first 80%.

Example
-------
python src/task3_weather.py --weather data/weather.csv --out outputs
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

# One thread keeps BLAS reductions deterministic across runs.  This is
# important for an exactly reproducible report; the models are still fast.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from common import ROOT, configure_matplotlib, ensure_dir, save_json


WINDOW = 12
RIDGE_ALPHA = 100.0
MLP_SEEDS = (11, 23, 37, 53, 71)
BLEND_WEIGHT_MLP = 0.5
VALIDATION_FOLDS = ((0.50, 0.60), (0.60, 0.70), (0.70, 0.80))


def load_weather(path: str | Path) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, dict]:
    """Clean the weather table and return usable rows plus diagnostics."""
    raw = pd.read_csv(path, parse_dates=["date"])
    diagnostics: dict = {
        "raw_rows": int(len(raw)),
        "raw_columns": int(raw.shape[1]),
        "raw_numeric_features": int(raw.shape[1] - 1),
        "duplicate_timestamps": int(raw["date"].duplicated().sum()),
    }
    df = raw.drop_duplicates("date").sort_values("date").reset_index(drop=True)
    diagnostics["rows_after_dedup"] = int(len(df))
    numeric = [c for c in df.columns if c != "date"]
    df[numeric] = df[numeric].replace(-9999, np.nan)
    diagnostics["sentinel_counts"] = {
        c: int((raw[c] == -9999).sum()) for c in numeric if (raw[c] == -9999).any()
    }
    diagnostics["missing_by_column"] = {
        c: int(df[c].isna().sum()) for c in numeric if df[c].isna().any()
    }
    co2_valid = df["CO2 (ppm)"].notna().to_numpy()
    df[numeric] = df[numeric].interpolate(method="linear", limit_direction="both")

    gaps = df["date"].diff().dt.total_seconds().fillna(600.0).to_numpy()
    diagnostics["non_10min_gaps"] = int((gaps > 600.0).sum())
    diagnostics["max_gap_minutes"] = float(gaps.max() / 60.0)
    diagnostics["date_start"] = str(df["date"].min())
    diagnostics["date_end"] = str(df["date"].max())
    return df, co2_valid, gaps, diagnostics


def make_windows(
    df: pd.DataFrame,
    co2_valid: np.ndarray,
    gaps: np.ndarray,
    window: int = WINDOW,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Return design matrices, targets, last CO2 values, dates and feature names."""
    numeric = [c for c in df.columns if c != "date"]
    co2 = df["CO2 (ppm)"].to_numpy(dtype=float)
    values = df[numeric].to_numpy(dtype=float)

    rows = np.arange(window, len(df))
    keep = np.array(
        [
            co2_valid[t - window : t + 1].all()
            and (gaps[t - window + 1 : t + 1] == 600.0).all()
            for t in rows
        ]
    )
    rows = rows[keep]
    target_dates = df["date"].iloc[rows].reset_index(drop=True)
    y = co2[rows]
    last = co2[rows - 1]

    windows = np.stack([values[t - window : t] for t in rows])  # (n, 12, 21)
    last_values = windows[:, -1, :]
    mean_values = windows.mean(axis=1)
    std_values = windows.std(axis=1)
    first_values = windows[:, 0, :]
    delta_values = last_values - first_values
    tt = np.arange(window, dtype=float)
    slope_values = (
        (windows * tt[None, :, None]).sum(axis=1) - window * tt.mean() * mean_values
    ) / ((tt**2).sum() - window * tt.mean() ** 2)

    levels = [
        ("last", last_values),
        ("mean", mean_values),
        ("std", std_values),
        ("first", first_values),
        ("delta", delta_values),
        ("slope", slope_values),
    ]
    blocks = [block for _, block in levels]
    feature_names = [f"{stat}_{name}" for stat, _ in levels for name in numeric]
    X_summary = np.concatenate(blocks, axis=1)

    hour = target_dates.dt.hour.to_numpy() + target_dates.dt.minute.to_numpy() / 60.0
    doy = target_dates.dt.dayofyear.to_numpy()
    X_time = np.column_stack(
        [
            np.sin(2 * np.pi * hour / 24.0),
            np.cos(2 * np.pi * hour / 24.0),
            np.sin(2 * np.pi * doy / 365.25),
            np.cos(2 * np.pi * doy / 365.25),
        ]
    )
    X = np.concatenate([X_summary, X_time], axis=1).astype(np.float64)
    feature_names += ["hour_sin", "hour_cos", "doy_sin", "doy_cos"]
    return X, y, last, target_dates.to_numpy(), rows, feature_names


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(mean_squared_error(y_true, y_pred) ** 0.5),
        "MAPE_pct": float(mean_absolute_percentage_error(y_true, y_pred) * 100.0),
        "R2": float(r2_score(y_true, y_pred)),
    }


def fit_ridge_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_eval: np.ndarray,
    last_train: np.ndarray,
    last_eval: np.ndarray,
    seeds: tuple[int, ...] = MLP_SEEDS,
) -> dict[str, np.ndarray]:
    """Fit Ridge and 5 MLP seeds on residual targets; return predictions in ppm."""
    scaler = StandardScaler().fit(X_train)
    Z_train = scaler.transform(X_train)
    Z_eval = scaler.transform(X_eval)
    residual_train = y_train - last_train

    ridge_model = Ridge(alpha=RIDGE_ALPHA).fit(Z_train, residual_train)
    ridge = last_eval + ridge_model.predict(Z_eval)

    mlp_predictions = []
    for seed in seeds:
        mlp = MLPRegressor(
            hidden_layer_sizes=(128, 64),
            activation="relu",
            solver="adam",
            alpha=1e-4,
            batch_size=256,
            learning_rate_init=1e-3,
            max_iter=200,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=15,
            random_state=seed,
        ).fit(Z_train, residual_train)
        mlp_predictions.append(last_eval + mlp.predict(Z_eval))
    mlp_mean = np.mean(mlp_predictions, axis=0)
    blend = BLEND_WEIGHT_MLP * mlp_mean + (1.0 - BLEND_WEIGHT_MLP) * ridge
    return {"ridge": ridge, "mlp": mlp_mean, "blend": blend}


def make_figures(
    df: pd.DataFrame,
    target_dates: np.ndarray,
    y: np.ndarray,
    predictions: dict[str, np.ndarray],
    figure_dir: Path,
) -> None:
    configure_matplotlib()
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates

    dates = pd.to_datetime(target_dates)
    n_test = len(predictions["blend"])
    test_dates = dates[-n_test:]
    y_test = y[-n_test:]

    # Figure 1: the full CO2 series and the chronological split.
    fig, ax = plt.subplots(figsize=(8.4, 2.8))
    ax.plot(df["date"], df["CO2 (ppm)"], color="#4C78A8", lw=0.7)
    split_date = pd.Timestamp(df["date"].iloc[0]) + (
        pd.Timestamp(df["date"].iloc[-1]) - pd.Timestamp(df["date"].iloc[0])
    ) * 0.8
    ax.axvspan(df["date"].min(), split_date, color="#C9D7E8", alpha=0.28, label="Training (80%)")
    ax.axvspan(split_date, df["date"].max(), color="#F3B37B", alpha=0.28, label="Test (20%)")
    ax.set_xlabel("Time")
    ax.set_ylabel("CO2 (ppm)")
    ax.set_title("CO2 concentration during the observation period")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.legend(loc="upper left", ncol=2, framealpha=0.9)
    fig.savefig(figure_dir / "fig_task3_timeseries.png")
    plt.close(fig)

    # Figure 2: test forecasts over the whole period and over the last 3 days.
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.2))
    ax = axes[0]
    ax.plot(test_dates, y_test, color="#222222", lw=0.7, label="Actual")
    ax.plot(test_dates, predictions["blend"], color="#E45756", lw=0.7, label="Ridge-MLP blend")
    ax.set_title("Test period forecast")
    ax.set_ylabel("CO2 (ppm)")
    ax.set_xlabel("Time")
    ax.legend(loc="upper left", framealpha=0.9)
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=7))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))

    ax = axes[1]
    zoom = test_dates >= test_dates.max() - pd.Timedelta(days=3)
    ax.plot(test_dates[zoom], y_test[zoom], color="#222222", lw=0.9, label="Actual")
    ax.plot(test_dates[zoom], predictions["blend"][zoom], color="#E45756", lw=0.9, label="Ridge-MLP blend")
    ax.set_title("Last three days of the test period")
    ax.set_xlabel("Time")
    ax.legend(loc="upper right", framealpha=0.9)
    ax.xaxis.set_major_locator(mdates.HourLocator(interval=24))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    ax.tick_params(axis="x", labelrotation=0)
    fig.tight_layout()
    fig.savefig(figure_dir / "fig_task3_predictions.png")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weather", default=str(ROOT / "data" / "weather.csv"))
    parser.add_argument("--out", default=str(ROOT / "outputs"))
    args = parser.parse_args()

    out = ensure_dir(args.out)
    figure_dir = ensure_dir(out / "figures")

    df, co2_valid, gaps, diagnostics = load_weather(args.weather)
    X, y, last, target_dates, rows, feature_names = make_windows(df, co2_valid, gaps)
    n = len(X)
    n_train = int(0.8 * n)

    diagnostics.update(
        {
            "windows": int(n),
            "features": int(X.shape[1]),
            "window_length": WINDOW,
            "train_size": int(n_train),
            "test_size": int(n - n_train),
            "train_target_start": str(pd.Timestamp(target_dates[0])),
            "train_target_end": str(pd.Timestamp(target_dates[n_train - 1])),
            "test_target_start": str(pd.Timestamp(target_dates[n_train])),
            "test_target_end": str(pd.Timestamp(target_dates[-1])),
            "co2_min": float(y.min()),
            "co2_max": float(y.max()),
        }
    )

    # Rolling-origin validation inside the first 80%.  This is used only for
    # model design; the final 20% is untouched until the final evaluation.
    validation_rows = []
    for i, (start, end) in enumerate(VALIDATION_FOLDS, start=1):
        a, b = int(start * n), int(end * n)
        preds = fit_ridge_mlp(X[:a], y[:a], X[a:b], last[:a], last[a:b])
        validation_rows.append(
            {
                "fold": i,
                "train_end": str(pd.Timestamp(target_dates[a - 1])),
                "val_start": str(pd.Timestamp(target_dates[a])),
                "val_end": str(pd.Timestamp(target_dates[b - 1])),
                "val_size": int(b - a),
                "Persistence_RMSE": float(mean_squared_error(y[a:b], last[a:b]) ** 0.5),
                "Ridge_RMSE": float(mean_squared_error(y[a:b], preds["ridge"]) ** 0.5),
                "MLP_RMSE": float(mean_squared_error(y[a:b], preds["mlp"]) ** 0.5),
                "Blend_RMSE": float(mean_squared_error(y[a:b], preds["blend"]) ** 0.5),
            }
        )
    validation = pd.DataFrame(validation_rows)
    validation.to_csv(out / "weather_rolling_validation.csv", index=False)

    # Final fit on the first 80%, evaluation on the untouched final 20%.
    test_preds = fit_ridge_mlp(X[:n_train], y[:n_train], X[n_train:], last[:n_train], last[n_train:])
    persistence = last[n_train:]
    test_metrics = {
        "Persistence": regression_metrics(y[n_train:], persistence),
        "Ridge": regression_metrics(y[n_train:], test_preds["ridge"]),
        "MLP_ensemble": regression_metrics(y[n_train:], test_preds["mlp"]),
        "Ridge_MLP_blend": regression_metrics(y[n_train:], test_preds["blend"]),
    }
    pd.DataFrame(test_metrics).T.to_csv(out / "weather_test_metrics.csv")

    predictions = pd.DataFrame(
        {
            "target_date": pd.to_datetime(target_dates[n_train:]),
            "actual_co2": y[n_train:],
            "last_co2": persistence,
            "persistence": persistence,
            "ridge": test_preds["ridge"],
            "mlp_ensemble": test_preds["mlp"],
            "ridge_mlp_blend": test_preds["blend"],
        }
    )
    predictions.to_csv(out / "weather_test_predictions.csv", index=False)

    persistence_rmse = test_metrics["Persistence"]["RMSE"]
    blend_rmse = test_metrics["Ridge_MLP_blend"]["RMSE"]
    summary = {
        "task": "Task 3 - next-step CO2 forecasting",
        "windowing": {
            "window": WINDOW,
            "horizon": 1,
            "sampling_interval_minutes": 10,
            "feature_count": int(X.shape[1]),
            "feature_groups": ["last", "mean", "std", "first", "delta", "slope", "hour_sin", "hour_cos", "doy_sin", "doy_cos"],
        },
        "data": diagnostics,
        "validation": {
            "protocol": "rolling-origin folds: 50-60%, 60-70%, 70-80%",
            "folds": validation_rows,
            "mean_RMSE": {
                "Persistence": float(validation["Persistence_RMSE"].mean()),
                "Ridge": float(validation["Ridge_RMSE"].mean()),
                "MLP_ensemble": float(validation["MLP_RMSE"].mean()),
                "Ridge_MLP_blend": float(validation["Blend_RMSE"].mean()),
            },
        },
        "test": test_metrics,
        "improvement_over_persistence_pct": float((persistence_rmse - blend_rmse) / persistence_rmse * 100.0),
        "model": {
            "target_transform": "y_(t+1) - CO2_t",
            "ridge_alpha": RIDGE_ALPHA,
            "mlp_hidden_layers": [128, 64],
            "mlp_seeds": list(MLP_SEEDS),
            "blend_weight_mlp": BLEND_WEIGHT_MLP,
            "scaler": "fit on each training split only",
        },
    }
    save_json(summary, out / "weather_results.json")
    make_figures(df, target_dates, y, test_preds, figure_dir)

    print(pd.DataFrame(test_metrics).T.round(4).to_string())
    print(f"\nBlend improvement over persistence: {summary['improvement_over_persistence_pct']:.2f}%")
    print(f"Saved figures to {figure_dir}")


if __name__ == "__main__":
    main()
