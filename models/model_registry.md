# Model Registry

| File Name | Training Data File | Model Type | Key Hyperparameters | Test ROC AUC | Test F1 (at 0.5) | Date |
| :--- | :--- | :--- | :--- | ---: | ---: | :--- |
| `models/model_v1.pkl` | `data/processed/orders_model.csv` | LogisticRegression | `max_iter=1000` | 0.7919 | 0.3429 | 2026-12-21 |
| `models/model_v2.pkl` | `data/processed/orders_model.csv` | XGBClassifier (Tuned) | `{'subsample': 0.8, 'n_estimators': 100, 'min_child_weight': 1, 'max_depth': 3, 'learning_rate': 0.01, 'colsample_bytree': 0.8}` | 0.7905 | 0.2292 | 2026-12-21 |
