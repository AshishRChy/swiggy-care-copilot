# Data Audit Report (Part A)

## Raw Dataset Overview
* **Shape:** 4080 rows × 21 columns
* **Fully Duplicated Rows:** 80
* **Unique Orders After Deduplication:** 4000
* **Distinct Customers:** 1048

## Column Data Types and Missing Values

| Column | Data Type | Missing Count (Raw) |
| :--- | :--- | ---: |
| `order_id` | `object` | 0 |
| `customer_id` | `object` | 0 |
| `order_date` | `object` | 0 |
| `order_hour` | `int64` | 0 |
| `city` | `object` | 0 |
| `city_tier` | `object` | 0 |
| `cuisine_category` | `object` | 0 |
| `membership_level` | `object` | 0 |
| `payment_mode` | `object` | 0 |
| `weather` | `object` | 0 |
| `items_count` | `int64` | 0 |
| `order_value_inr` | `int64` | 0 |
| `delivery_distance_km` | `float64` | 0 |
| `promised_eta_min` | `int64` | 0 |
| `actual_delivery_min` | `int64` | 0 |
| `restaurant_rating` | `float64` | 169 |
| `customer_age` | `float64` | 195 |
| `customer_tenure_days` | `int64` | 0 |
| `orders_last_90d` | `int64` | 0 |
| `avg_order_value_inr` | `int64` | 0 |
| `refund_requested` | `int64` | 0 |

## Numeric Summary (`df.describe()` on Raw Orders)
|       |   order_hour |   items_count |   order_value_inr |   delivery_distance_km |   promised_eta_min |   actual_delivery_min |   restaurant_rating |   customer_age |   customer_tenure_days |   orders_last_90d |   avg_order_value_inr |   refund_requested |
|:------|-------------:|--------------:|------------------:|-----------------------:|-------------------:|----------------------:|--------------------:|---------------:|-----------------------:|------------------:|----------------------:|-------------------:|
| count |      4080    |       4080    |           4080    |                4080    |            4080    |               4080    |             3911    |        3885    |                4080    |           4080    |               4080    |            4080    |
| mean  |        17.28 |          3.59 |            397.34 |                   4.13 |              36.51 |                 50.96 |                4.08 |          40.8  |                 557.57 |             10.91 |                370.72 |               0.11 |
| std   |         3.78 |          1.58 |            370.4  |                   2.37 |               9.92 |                 18.84 |                0.49 |          13.89 |                 293.42 |              5.78 |                184.17 |               0.31 |
| min   |        10    |          1    |             95    |                   0.4  |              15    |                 13    |                2.5  |          18    |                   3    |              1    |                156    |               0    |
| 25%   |        14    |          2    |            244.75 |                   2.4  |              29    |                 39    |                3.7  |          28    |                 417.75 |              5    |                262    |               0    |
| 50%   |        18    |          3    |            312    |                   3.7  |              35    |                 49    |                4.1  |          41    |                 588    |             13    |                298.5  |               0    |
| 75%   |        20    |          5    |            430    |                   5.4  |              42    |                 59    |                4.4  |          53    |                 755    |             15    |                355    |               0    |
| max   |        23    |          9    |           8874    |                  14    |              80    |                290    |                5    |          65    |                1309    |             22    |                963    |               1    |

## Cleaning Decisions & Justifications
1. **Exact Duplicate Removal:** Removed 80 exact duplicate rows (`keep="first"`), leaving 4000 unique orders with zero duplicate `order_id` values.
2. **Date Conversion:** Converted `order_date` from string (`DD-MM-YYYY`) to pandas `datetime64[ns]` using `format="%d-%m-%Y"` so calendar attributes can be extracted reliably.
3. **Missing `restaurant_rating` Imputation:** Imputed 169 raw missing values (0 remaining) using the **median** (`4.1`). The median is robust against skewed ratings and preserves central tendency without distorting tree splits or linear weights.
4. **Missing `customer_age` Imputation:** Imputed 195 raw missing values (0 remaining) using the **median** (`41.0`). Age distributions are bounded and slightly skewed, making the median preferable to the mean.
5. **High-Value Order Flagging (`is_high_value_order`):** Flagged **410** orders (10.25%) outside the $1.5 \times \text{IQR}$ fences instead of deleting them. Deleting high-value orders would be **wrong** because genuine large group orders and high-AOV Silver-tier customers naturally exceed the upper IQR fence, and high-value orders carry critical financial risk for refund prediction.
6. **Feature Engineering & Leakage Prevention Notes:**
   * **Distance Band Edges:** Manual bin edges `[0.0, 2.5, 5.0, 8.0, 15.0]` km with labels `["Short", "Medium", "Long", "Very Long"]` cover the entire `[0.4, 14.0]` km domain with zero missing values.
   * **Ordinal Encoding (`membership_level_code`):** Mapped `Basic -> 0`, `Silver -> 1`, `Gold -> 2`. Alphabetical integer encoding (`Basic=0, Gold=1, Silver=2`) would be wrong because it places Gold below Silver, breaking the monotonic relationship between higher loyalty tier and order frequency/perks.
   * **Scaling Deferred to Modelling:** Feature scaling is deferred until Part B inside `train.py` (fitted on training folds only) so test-set distribution statistics never leak into training transformations. Computing imputation medians and K-Means customer segments across all rows in Parts A and B is a **known simplification** made by design for consistent lookup tables.
