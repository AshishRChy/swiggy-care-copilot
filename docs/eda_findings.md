# Exploratory Data Analysis Findings (Part A)

## (a) Five-Number Summary

| Feature | Min | Q1 | Median | Q3 | Max | Skewness |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `order_value_inr` | 95.00 | 245.00 | 311.00 | 429.00 | 8874.00 | 12.59 |
| `delivery_distance_km` | 0.40 | 2.40 | 3.70 | 5.40 | 14.00 | 1.06 |
| `actual_delivery_min` | 13.00 | 39.00 | 49.00 | 59.00 | 290.00 | 2.60 |
| `restaurant_rating` | 2.50 | 3.80 | 4.10 | 4.40 | 5.00 | -0.14 |

* **Most Skewed Feature:** **`order_value_inr`** (skewness = `12.59`) is the most skewed of the four columns because of injected extreme order values up to INR 8874 combined with a right-tailed distribution of high-AOV orders.

## (b) Outlier Counts ($1.5 \times \text{IQR}$ Rule)

| Feature | Lower Fence ($Q_1 - 1.5 \times \text{IQR}$) | Upper Fence ($Q_3 + 1.5 \times \text{IQR}$) | Outlier Count |
| :--- | ---: | ---: | ---: |
| `order_value_inr` | -31.00 | 705.00 | 410 |
| `delivery_distance_km` | -2.10 | 9.90 | 105 |
| `actual_delivery_min` | 9.00 | 89.00 | 105 |
| `restaurant_rating` | 2.90 | 5.30 | 23 |

## (c) Correlation with `refund_requested` (Sorted by Absolute Value)

| Numeric Feature | Pearson Correlation ($r$) |
| :--- | ---: |
| `actual_delivery_min` | 0.3323 |
| `restaurant_rating` | -0.1200 |
| `order_hour` | 0.0784 |
| `items_count` | 0.0503 |
| `avg_order_value_inr` | 0.0366 |
| `orders_last_90d` | -0.0364 |
| `is_high_value_order` | 0.0220 |
| `customer_tenure_days` | -0.0175 |
| `delivery_distance_km` | 0.0161 |
| `promised_eta_min` | 0.0143 |
| `customer_age` | -0.0072 |
| `order_value_inr` | 0.0032 |

## (d) Refund Rate by Segment Groupings
### By `city_tier`
| `city_tier` | Orders | Refunds | Refund Rate (%) |
| :--- | ---: | ---: | ---: |
| Metro | 3183 | 320 | 10.05% |
| Tier-2 | 817 | 107 | 13.10% |

### By `payment_mode`
| `payment_mode` | Orders | Refunds | Refund Rate (%) |
| :--- | ---: | ---: | ---: |
| Card | 743 | 80 | 10.77% |
| Cash on Delivery | 694 | 84 | 12.10% |
| UPI | 2157 | 217 | 10.06% |
| Wallet | 406 | 46 | 11.33% |

### By `weather`
| `weather` | Orders | Refunds | Refund Rate (%) |
| :--- | ---: | ---: | ---: |
| Clear | 3230 | 314 | 9.72% |
| Rain | 770 | 113 | 14.68% |
