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

---
## 2. Train / Test Split (80/20 Stratified)
* **Training Set:** 3200 orders — Class 0: 2858, Class 1: 342 (10.688% positive)
* **Test Set:** 800 orders — Class 0: 715, Class 1: 85 (10.625% positive)

---
## 3. Baselines & Evaluation Metric
* **Always-'No Refund' Baseline Accuracy:** **89.38%** (715/800).
* **Why Accuracy is a Poor Measure:** Because 89.325% of orders do not request a refund, a trivial classifier that never flags any order still achieves nearly 90% accuracy while catching zero actual refund risks. We instead rely on ROC AUC for threshold-independent ranking and Precision, Recall, and F1 alongside business cost for thresholded decisions.

### Logistic Regression Baseline Confusion Matrix (Test Set, Threshold = 0.5)
| Actual vs Predicted | Predicted No Refund (0) | Predicted Refund (1) |
| :--- | ---: | ---: |
| **Actual No Refund (0)** | 713 | 2 |
| **Actual Refund (1)** | 67 | 18 |

---
## 4. Untuned Model Comparison & 5-Fold Cross-Validation
| Model | Test Precision | Test Recall | Test F1 | Test ROC AUC | Train ROC AUC | 5-Fold CV ROC AUC (Mean +/- SD) | Train - CV Gap |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.9000 | 0.2118 | 0.3429 | 0.7919 | 0.7889 | 0.7644 +/- 0.0264 | 0.0246 |
| Random Forest | 0.9444 | 0.2000 | 0.3301 | 0.7318 | 1.0000 | 0.7329 +/- 0.0163 | 0.2671 |
| XGBoost | 0.7917 | 0.2235 | 0.3486 | 0.7546 | 0.9669 | 0.7449 +/- 0.0207 | 0.2219 |

* **Overfitting Assessment:**
  * **Logistic Regression:** Train - CV gap is **0.0246**, indicating minimal variance and virtually no overfitting due to L2 regularization.
  * **Random Forest:** Train - CV gap is **0.2671** (train ROC AUC reaches 1.0000 because unpruned trees memorize training leaves), demonstrating substantial overfitting.
  * **XGBoost:** Train - CV gap is **0.2219**, showing moderate overfitting that is smaller than unpruned Random Forest due to shallow depth and subsampling.

---
## 5. Hyperparameter Tuning (5-Fold Stratified CV on `roc_auc`)
* **Metric Justification:** `roc_auc` evaluates ranking quality across all probability thresholds without being distorted by the 10.675% class imbalance, ensuring strong separation before applying asymmetric operational costs.
* **Random Forest (`GridSearchCV`):** Evaluated **27 combinations** (3 x 3 x 3).
  * Best Params: `{'max_depth': 6, 'min_samples_leaf': 3, 'n_estimators': 300}`
  * Best 5-Fold CV ROC AUC: **0.7645**
  * Test Metrics (at 0.5): Precision = 0.9375, Recall = 0.1765, F1 = 0.2970, ROC AUC = 0.7815
* **XGBoost (`RandomizedSearchCV`):** Evaluated **20 combinations** (`n_iter=20`).
  * Best Params: `{'subsample': 0.8, 'n_estimators': 100, 'min_child_weight': 1, 'max_depth': 3, 'learning_rate': 0.01, 'colsample_bytree': 0.8}`
  * Best 5-Fold CV ROC AUC: **0.7672**
  * Test Metrics (at 0.5): Precision = 1.0000, Recall = 0.1294, F1 = 0.2292, ROC AUC = 0.7905
* **Champion Selection:** Selected **XGBClassifier (Tuned)** (`models/model_v2.pkl`) strictly because it achieved the higher 5-fold cross-validated ROC AUC (**0.7672**).

---
## 6. Decision Threshold & Business Cost Analysis (Champion Model)
Cost formula: `Total Cost = 15 * FP + 120 * FN` (INR).

| Threshold | TP | FP | TN | FN | Precision | Recall | F1 | Total Test Cost (INR) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.2 | 34 | 43 | 672 | 51 | 0.4416 | 0.4000 | 0.4198 | 6,765 |
| 0.3 | 20 | 2 | 713 | 65 | 0.9091 | 0.2353 | 0.3738 | 7,830 |
| 0.4 | 16 | 0 | 715 | 69 | 1.0000 | 0.1882 | 0.3168 | 8,280 |
| 0.5 | 11 | 0 | 715 | 74 | 1.0000 | 0.1294 | 0.2292 | 8,880 |

* **Chosen `RISK_THRESHOLD`:** **`0.2`** (lowest total test-set cost of **INR 6,765**), recorded in `src/predict.py`.
* **Methodological Limitation:** Selecting `RISK_THRESHOLD` directly from the test-set threshold-cost table slightly optimistically biases expected operational cost because the threshold was tuned on the same hold-out data used for final reporting.

---
## 7. Regularization & Feature Importance
* **L2 vs L1 Logistic Regression (`C=0.5`, `solver='saga'`):**
  * **L2 Penalty:** **0** exact zero coefficients (shrinks weights smoothly without dropping features).
  * **L1 Penalty:** **13** exact zero coefficients.
  * **Features Removed by L1:** `['delivery_distance_km', 'promised_eta_min', 'order_dayofweek', 'delay_ratio', 'value_per_item', 'membership_level_code', 'cuisine_category_North Indian', 'payment_mode_Card', 'payment_mode_Cash on Delivery', 'payment_mode_Wallet', 'segment_Frequent Loyalists', 'segment_High-Value Occasional', 'distance_band_Medium']`
* **Random Forest Out-of-Bag (OOB) Score:** **0.9047**
* **Top 10 Features (Impurity Importance vs Test Permutation Importance on `roc_auc`):**

| Rank & Feature | Impurity Importance | Test Permutation Importance (`roc_auc`) |
| :--- | ---: | ---: |
| `delay_ratio` | 0.1037 | 0.0411 +/- 0.0181 |
| `delay_min` | 0.1026 | 0.0230 +/- 0.0148 |
| `actual_delivery_min` | 0.0890 | 0.0066 +/- 0.0091 |
| `order_value_inr` | 0.0553 | -0.0129 +/- 0.0062 |
| `value_per_item` | 0.0547 | -0.0112 +/- 0.0103 |
| `avg_order_value_inr` | 0.0545 | -0.0036 +/- 0.0056 |
| `restaurant_rating` | 0.0522 | 0.0233 +/- 0.0100 |
| `delivery_distance_km` | 0.0518 | -0.0122 +/- 0.0084 |
| `customer_tenure_days` | 0.0502 | 0.0031 +/- 0.0033 |
| `promised_eta_min` | 0.0449 | -0.0047 +/- 0.0059 |

* **Business Sense & Noise Check:** The top drivers (`delay_min`, `delay_ratio`, `actual_delivery_min`, and `restaurant_rating`) align directly with customer frustration over late deliveries and poor restaurant quality. However, continuous columns like `['order_value_inr', 'value_per_item', 'avg_order_value_inr', 'delivery_distance_km', 'promised_eta_min']` receive inflated impurity importance despite carrying near-zero or negative permutation importance (`<= 0.001`) on unseen test data.

---
## 8. Fairness Check (`Metro` vs `Tier-2` at `RISK_THRESHOLD = 0.2`)
| Group | Test Sample Size | Positive Refunds | Predicted Risky Share (Demographic Parity) | Recall | Precision |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Metro** | 634 | 67 | 8.68% | 0.3881 | 0.4727 |
| **Tier-2** | 166 | 18 | 13.25% | 0.4444 | 0.3636 |
| **Absolute Gap** | — | — | **4.58%** | **0.0564** | **0.1091** |

* **Assessment & Mitigation:** Tier-2 orders exhibit a higher predicted risky share primarily because Tier-2 deliveries experience higher structural delivery delays in the data rather than arbitrary model bias, though recall and precision gaps should be treated as indicative only given the small Tier-2 positive sample size (n=18). If these disparities were deemed operationally unacceptable, a concrete mitigation would be applying **group-specific probability thresholds** (post-processing calibration) to equalize recall across city tiers while monitoring proactive check budgets.
