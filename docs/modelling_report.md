# Modelling Report: Customer Segmentation & Refund Risk (Part B)


| $K$ | Inertia | Silhouette Score |
| :--- | ---: | ---: |
| 2 | 1473.63 | 0.5337 |
| 3 | 465.91 | 0.7000 |
| 4 | 362.45 | 0.5825 |
| 5 | 305.23 | 0.5777 |
| 6 | 260.35 | 0.4919 |

**Choice of $K = 3$:** $K = 3$ achieves the highest silhouette score across the tested range while marking the sharpest elbow in inertia reduction before diminishing returns set in at $K = 4$. Structurally, three clusters cleanly separate customers into distinct behavioral tiers (high-frequency loyalists, high-AOV occasional buyers, and low-tenure/low-frequency users) without fragmenting cohesive groups.


| Segment Name | Customers | Mean Orders (90d) | Mean AOV (INR) | Mean Tenure (Days) | Orders | Order Refund Rate (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Frequent Loyalists | 412 | 14.00 | 278.58 | 704.6 | 2605 | 9.90% |
| High-Value Occasional | 270 | 5.12 | 740.00 | 511.0 | 720 | 12.78% |
| New / Low-Frequency | 366 | 2.22 | 325.95 | 61.0 | 675 | 11.41% |
