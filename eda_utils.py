"""EDA checks for a data pipeline: impossible values, distribution shift, a summary."""

import numpy as np
import pandas as pd


def check_impossible_values(df: pd.DataFrame, constraints: dict) -> pd.DataFrame:
    """Return a copy of df plus one True/False '{col}_flagged' column per constraint.

    constraints maps a column name to its allowed (min, max).
    """
    result = df.copy()
    for col, limits in constraints.items():
        low, high = limits
        # | means "or", row by row: True where the value is below low or above high
        result[f"{col}_flagged"] = (df[col] < low) | (df[col] > high)
    return result


def detect_distribution_shift(train_col: pd.Series | np.ndarray,
                              inference_col: pd.Series | np.ndarray,
                              n_bins: int = 10) -> tuple[float, str]:
    """Population Stability Index of inference_col against train_col, and its label.

    PSI = sum over bins of (actual - expected) * ln(actual / expected), where
    expected and actual are the shares of each sample that fall in the bin.
    """
    train_arr = np.asarray(train_col, dtype=float)
    inf_arr = np.asarray(inference_col, dtype=float)

    # the bins span BOTH samples, so no value from either falls off the ends
    edges = np.linspace(min(train_arr.min(), inf_arr.min()),
                        max(train_arr.max(), inf_arr.max()),
                        n_bins + 1)
    expected_counts = np.histogram(train_arr, bins=edges)[0]
    actual_counts = np.histogram(inf_arr, bins=edges)[0]

    # adding a small eps keeps an empty bin from producing log(0)
    eps = 1e-4
    expected_pct = expected_counts / len(train_arr) + eps
    actual_pct = actual_counts / len(inf_arr) + eps

    psi = float(np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct)))

    if psi < 0.1:
        label = "stable"
    elif psi < 0.25:
        label = "moderate_shift"
    else:
        label = "significant_shift"
    return psi, label


def eda_summary(df: pd.DataFrame) -> dict:
    """Shape, dtypes, missing values, duplicate rows, describe() and outlier counts, as a dict."""
    # select_dtypes(include="number") keeps only the numeric columns
    numeric = df.select_dtypes(include="number")

    # Tukey's rule: an outlier is more than 1.5 IQRs outside the middle half
    outlier_counts = {}
    for col in numeric.columns:
        q1 = numeric[col].quantile(0.25)
        q3 = numeric[col].quantile(0.75)
        iqr = q3 - q1
        is_outlier = (numeric[col] < q1 - 1.5 * iqr) | (numeric[col] > q3 + 1.5 * iqr)
        outlier_counts[col] = int(is_outlier.sum())

    return {
        "shape": df.shape,
        "dtypes": df.dtypes.to_dict(),
        "missing": df.isna().sum().to_dict(),            # every column, zeros included
        "duplicates": int(df.duplicated().sum()),        # whole-row copies only
        "numeric_summary": numeric.describe().to_dict(),
        "outlier_counts": outlier_counts,                # every numeric column
    }


# runs only as `python eda_utils.py`, not on import
if __name__ == "__main__":
    demo = pd.DataFrame({"gdp": [1200.0, -35.0, 25000.0, 8.4],
                         "trade_pct": [45.0, 0.6, 310.0, 62.0]})
    flagged = check_impossible_values(demo, {"gdp": (0, 1e6), "trade_pct": (0, 200)})
    print(flagged)
    print(detect_distribution_shift(demo["gdp"], demo["gdp"] * 1.3))
    print(eda_summary(demo)["outlier_counts"])
