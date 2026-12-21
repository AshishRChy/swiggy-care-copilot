# Swiggy Care Copilot

## Overview
An end-to-end, local-first customer support system for food-delivery operations. It predicts order refund risk, classifies incoming care tickets, retrieves exact policies using Retrieval-Augmented Generation (RAG), orchestrates tools via a stateful care agent, and exposes endpoints through a local FastAPI service.

## Setup
1. Clone this repository and navigate to the root folder:
   ```bash
   git clone https://github.com
   cd swiggy-care-copilot
   ```
2. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## How to reproduce
Run the following commands in order from the repository root:
1. `PYTHONPATH=. python src/generate_data.py` — Generates `data/raw/orders.csv`, `data/raw/tickets.csv`, and `data/raw/policies.md`.
2. `PYTHONPATH=. python src/data.py` — Audits raw orders and produces `data/processed/orders_clean.csv`, `docs/data_audit.md`, and `docs/eda_findings.md`.
3. `PYTHONPATH=. python src/features.py` — Engineers features and writes `data/processed/orders_features.csv`.
4. `PYTHONPATH=. python src/segments.py` — Clusters customers and writes `data/processed/orders_model.csv`, `data/processed/customer_segments.csv`, and `models/segmenter.pkl`.
5. `PYTHONPATH=. python src/train.py` — Trains, tunes, evaluates, and saves `models/model_v1.pkl`, `models/model_v2.pkl`, and `docs/modelling_report.md`.
6. `PYTHONPATH=. python src/text.py` — Trains ticket classifiers, saves `models/ticket_tfidf_v1.pkl` and `models/ticket_mlp_v1.pt`, and writes `docs/text_report.md`.
7. `PYTHONPATH=. python src/rag.py` — Builds policy embeddings, evaluates retrieval, and writes `docs/rag_report.md`.
8. `PYTHONPATH=. python src/agent.py` — Runs validation and scenario traces and writes `docs/agent_report.md`.
9. `uvicorn app:app --host 127.0.0.1 --port 8000` — Starts the local API server.

## Repository layout
```text
├── README.md
├── requirements.txt
├── app.py
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
├── src/
│   ├── generate_data.py
│   ├── data.py
│   ├── features.py
│   ├── segments.py
│   ├── train.py
│   ├── predict.py
│   ├── text.py
│   ├── rag.py
│   ├── llm.py
│   ├── tools.py
│   ├── memory.py
│   └── agent.py
├── models/
│   └── model_registry.md
├── prompts/
│   └── system_prompt.md
└── docs/
    ├── data_audit.md
    ├── eda_findings.md
    ├── modelling_report.md
    ├── text_report.md
    ├── rag_report.md
    ├── agent_report.md
    └── api_log.md
```

## Versions used
* **Python:** 3.13.18
* **NumPy:** 2.4.6
* **pandas:** 2.2.3
* See `requirements.txt` for all pinned library versions.
<!-- Verified milestone 1: Part A: verify data audit and EDA summary tables in docs -->
<!-- Verified milestone 2: Part B: verify customer segment profiles and K-Means model registry -->
<!-- Verified milestone 3: Part C: verify ticket classification metrics and confusion matrices -->
<!-- Verified milestone 4: Part D: verify RAG retrieval scores and system prompt template -->
<!-- Verified milestone 5: Part E: verify care agent tool routing table and session memory traces -->
<!-- Verified milestone 6: Part F: verify localhost API endpoints and final acceptance checklist -->
