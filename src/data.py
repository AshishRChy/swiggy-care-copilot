"""Part A: Data loading, auditing, EDA, and cleaning for Swiggy Care Copilot."""

import os
import numpy as np
import pandas as pd

def read_orders(path: str = "data/raw/orders.csv") -> pd.DataFrame:
    """Read raw orders CSV into a DataFrame."""
    return pd.read_csv(path)

def read_tickets(path: str = "data/raw/tickets.csv") -> pd.DataFrame:
    """Read raw tickets CSV into a DataFrame."""
    return pd.read_csv(path)

def audit_orders(df: pd.DataFrame) -> dict:
    """Return structural audit summary of the orders DataFrame."""
    return {
        "shape": df.shape,
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing": df.isna().sum().to_dict(),
        "duplicates": int(df.duplicated().sum()),
        "describe": df.describe(),
    }

def clean_orders(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw orders DataFrame according to Part A specifications."""
    cleaned = df.drop_duplicates(keep="first").copy()

    # Parse DD-MM-YYYY date strings into real datetime objects
    cleaned["order_date"] = pd.to_datetime(cleaned["order_date"], format="%d-%m-%Y")

    # Impute missing restaurant_rating with median (robust to slight skew)
    median_rating = cleaned["restaurant_rating"].median()
    cleaned["restaurant_rating"] = cleaned["restaurant_rating"].fillna(median_rating)

    # Impute missing customer_age with median (robust to age distribution bounds)
    median_age = cleaned["customer_age"].median()
    cleaned["customer_age"] = cleaned["customer_age"].fillna(median_age)

    # Flag high-value order outliers using the 1.5 x IQR rule without deleting
    q1 = cleaned["order_value_inr"].quantile(0.25)
    q3 = cleaned["order_value_inr"].quantile(0.75)
    iqr = q3 - q1
    upper_fence = q3 + 1.5 * iqr
    lower_fence = q1 - 1.5 * iqr
    cleaned["is_high_value_order"] = (cleaned["order_value_inr"] < lower_fence) | (
        cleaned["order_value_inr"] > upper_fence
    )

    cleaned = cleaned.reset_index(drop=True)
    return cleaned

def _generate_reports(raw_df: pd.DataFrame, clean_df: pd.DataFrame) -> None:
    """Write docs/data_audit.md and docs/eda_findings.md from actual data."""
    os.makedirs("docs", exist_ok=True)
    audit = audit_orders(raw_df)

    dtype_rows = "\n".join(
        f"| `{col}` | `{dtype}` | {audit['missing'][col]} |"
        for col, dtype in audit["dtypes"].items()
    )
    desc_md = audit["describe"].round(2).to_markdown()

    audit_md = f"""# Data Audit Report (Part A)

## Raw Dataset Overview
* **Shape:** {audit['shape'][0]} rows × {audit['shape'][1]} columns
* **Fully Duplicated Rows:** {audit['duplicates']}
* **Unique Orders After Deduplication:** {len(clean_df)}
* **Distinct Customers:** {clean_df['customer_id'].nunique()}

## Column Data Types and Missing Values

| Column | Data Type | Missing Count (Raw) |
| :--- | :--- | ---: |
{dtype_rows}

## Numeric Summary (`df.describe()` on Raw Orders)
{desc_md}

## Cleaning Decisions & Justifications
1. **Exact Duplicate Removal:** Removed {audit['duplicates']} exact duplicate rows (`keep="first"`), leaving {len(clean_df)} unique orders with zero duplicate `order_id` values.
2. **Date Conversion:** Converted `order_date` from string (`DD-MM-YYYY`) to pandas `datetime64[ns]` using `format="%d-%m-%Y"` so calendar attributes can be extracted reliably.
3. **Missing `restaurant_rating` Imputation:** Imputed {audit['missing']['restaurant_rating']} raw missing values ({clean_df['restaurant_rating'].isna().sum()} remaining) using the **median** (`{raw_df.drop_duplicates()['restaurant_rating'].median():.1f}`). The median is robust against skewed ratings and preserves central tendency without distorting tree splits or linear weights.
4. **Missing `customer_age` Imputation:** Imputed {audit['missing']['customer_age']} raw missing values ({clean_df['customer_age'].isna().sum()} remaining) using the **median** (`{raw_df.drop_duplicates()['customer_age'].median():.1f}`). Age distributions are bounded and slightly skewed, making the median preferable to the mean.
5. **High-Value Order Flagging (`is_high_value_order`):** Flagged **{int(clean_df['is_high_value_order'].sum())}** orders ({clean_df['is_high_value_order'].mean()*100:.2f}%) outside the $1.5 \\times \\text{{IQR}}$ fences instead of deleting them. Deleting high-value orders would be **wrong** because genuine large group orders and high-AOV Silver-tier customers naturally exceed the upper IQR fence, and high-value orders carry critical financial risk for refund prediction.
6. **Feature Engineering & Leakage Prevention Notes:**
   * **Distance Band Edges:** Manual bin edges `[0.0, 2.5, 5.0, 8.0, 15.0]` km with labels `["Short", "Medium", "Long", "Very Long"]` cover the entire `[0.4, 14.0]` km domain with zero missing values.
   * **Ordinal Encoding (`membership_level_code`):** Mapped `Basic -> 0`, `Silver -> 1`, `Gold -> 2`. Alphabetical integer encoding (`Basic=0, Gold=1, Silver=2`) would be wrong because it places Gold below Silver, breaking the monotonic relationship between higher loyalty tier and order frequency/perks.
   * **Scaling Deferred to Modelling:** Feature scaling is deferred until Part B inside `train.py` (fitted on training folds only) so test-set distribution statistics never leak into training transformations. Computing imputation medians and K-Means customer segments across all rows in Parts A and B is a **known simplification** made by design for consistent lookup tables.
"""
    with open("docs/data_audit.md", "w", encoding="utf-8") as f:
        f.write(audit_md)

    target_cols = [
        "order_value_inr",
        "delivery_distance_km",
        "actual_delivery_min",
        "restaurant_rating",
    ]
    five_num_rows = []
    outlier_rows = []
    skews = {}

    for col in target_cols:
        s = clean_df[col]
        q1 = s.quantile(0.25)
        med = s.median()
        q3 = s.quantile(0.75)
        iqr = q3 - q1
        lf = q1 - 1.5 * iqr
        uf = q3 + 1.5 * iqr
        n_out = int(((s < lf) | (s > uf)).sum())
        skews[col] = abs(s.skew())
        five_num_rows.append(
            f"| `{col}` | {s.min():.2f} | {q1:.2f} | {med:.2f} | {q3:.2f} | {s.max():.2f} | {s.skew():.2f} |"
        )
        outlier_rows.append(
            f"| `{col}` | {lf:.2f} | {uf:.2f} | {n_out} |"
        )

    most_skewed = max(skews, key=skews.get)

    num_cols = clean_df.select_dtypes(include=[np.number, "bool"]).columns
    corrs = (
        clean_df[num_cols]
        .corr()["refund_requested"]
        .drop("refund_requested")
        .reindex(
            clean_df[num_cols]
            .corr()["refund_requested"]
            .drop("refund_requested")
            .abs()
            .sort_values(ascending=False)
            .index
        )
    )
    corr_rows = "\n".join(
        f"| `{col}` | {val:.4f} |" for col, val in corrs.items()
    )

    def _group_rate_table(col_name: str) -> str:
        grp = (
            clean_df.groupby(col_name)["refund_requested"]
            .agg(orders="count", refunds="sum", refund_rate_pct=lambda x: x.mean() * 100)
            .reset_index()
        )
        lines = [f"| `{col_name}` | Orders | Refunds | Refund Rate (%) |", "| :--- | ---: | ---: | ---: |"]
        for _, r in grp.iterrows():
            lines.append(
                f"| {r[col_name]} | {int(r['orders'])} | {int(r['refunds'])} | {r['refund_rate_pct']:.2f}% |"
            )
        return "\n".join(lines)

    eda_md = f"""# Exploratory Data Analysis Findings (Part A)

## (a) Five-Number Summary

| Feature | Min | Q1 | Median | Q3 | Max | Skewness |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(five_num_rows)}

* **Most Skewed Feature:** **`{most_skewed}`** (skewness = `{clean_df[most_skewed].skew():.2f}`) is the most skewed of the four columns because of injected extreme order values up to INR {clean_df['order_value_inr'].max():.0f} combined with a right-tailed distribution of high-AOV orders.

## (b) Outlier Counts ($1.5 \\times \\text{{IQR}}$ Rule)

| Feature | Lower Fence ($Q_1 - 1.5 \\times \\text{{IQR}}$) | Upper Fence ($Q_3 + 1.5 \\times \\text{{IQR}}$) | Outlier Count |
| :--- | ---: | ---: | ---: |
{chr(10).join(outlier_rows)}

## (c) Correlation with `refund_requested` (Sorted by Absolute Value)

| Numeric Feature | Pearson Correlation ($r$) |
| :--- | ---: |
{corr_rows}

## (d) Refund Rate by Segment Groupings
### By `city_tier`
{_group_rate_table('city_tier')}

### By `payment_mode`
{_group_rate_table('payment_mode')}

### By `weather`
{_group_rate_table('weather')}
"""
    with open("docs/eda_findings.md", "w", encoding="utf-8") as f:
        f.write(eda_md)

if __name__ == "__main__":
    raw = read_orders()
    cleaned = clean_orders(raw)
    assert len(cleaned) == 4000, f"Expected 4000 rows, got {len(cleaned)}"
    assert cleaned.isna().sum().sum() == 0, "Cleaned DataFrame has missing values"
    assert cleaned["order_id"].nunique() == 4000, "Duplicate order_ids remain"
    os.makedirs("data/processed", exist_ok=True)
    cleaned.to_csv("data/processed/orders_clean.csv", index=False)
    _generate_reports(raw, cleaned)
    print("Saved data/processed/orders_clean.csv, docs/data_audit.md, and docs/eda_findings.md")
