# Alternative Cash-Flow Credit Underwriting Engine

Production-grade MVP of a cash-flow-based credit underwriting system with **Explainable AI (SHAP)** and **regulatory Adverse Action reporting** compliant with US ECOA / Regulation B and India's RBI Digital Lending Guidelines.

---

## Architecture

```
┌──────────────────┐     ┌───────────────────┐     ┌──────────────────┐
│  Open Banking /   │     │  Transaction       │     │  Feature          │
│  Account Aggreg.  │────▶│  Categorizer       │────▶│  Engineering      │
│  (raw payloads)   │     │  TF-IDF + LR       │     │  30/60/90-day     │
└──────────────────┘     │  + MCC heuristics  │     │  cash-flow signals│
                         └───────────────────┘     └────────┬─────────┘
                                                            │
                         ┌───────────────────┐              ▼
                         │  Adverse Action    │     ┌──────────────────┐
                         │  Report Generator  │◀────│  XGBoost Model   │
                         │  ECOA + RBI codes  │     │  Monotonic       │
                         └────────▲──────────┘     │  constraints     │
                                  │                └────────┬─────────┘
                                  │                         │
                         ┌────────┴──────────┐              ▼
                         │  SHAP Explainer    │     ┌──────────────────┐
                         │  (TreeExplainer)   │     │  Decision Engine  │
                         └───────────────────┘     │  approve/review/  │
                                                   │  deny             │
                                                   └──────────────────┘
```

### Pipeline

1. **Categorizer** (`src/categorizer.py`) — TF-IDF + Logistic Regression classifier trained on messy bank narrator strings. Falls back to MCC lookup and keyword heuristics. Handles inconsistent casing, embedded store numbers, and processor prefixes.

2. **Feature Engineering** (`src/feature_engineering.py`) — Computes 18 features across rolling 30/60/90-day windows anchored to the application date:
   - Income / expense totals per window
   - Income volatility (coefficient of variation of daily income)
   - Expense-to-income ratio
   - Net cash flow (90d)
   - Gambling & cash-advance activity counts/amounts
   - Overdraft proxies (negative `balance_after`)
   - Average / minimum balance
   - Income-day frequency

3. **Model** (`src/train_model.py`) — XGBoost classifier with **monotonic constraints** enforced at training:
   - Higher expense ratio / gambling spend / volatility → higher P(default)
   - Higher income / balance / net cash flow → lower P(default)
   - Trained on synthetic data across 4 borrower personas (stable salaried, irregular freelancer, over-indebted, gambling-risk).

4. **Fairness Audit** — Fairlearn runs demographic parity & equalized odds checks. Sensitive attributes are used **only** for auditing, never as model features.

5. **XAI** (`src/adverse_action.py`) — SHAP TreeExplainer produces per-feature contributions. A deterministic mapper translates top positive SHAP features into regulatory reason codes — **but only if the actual feature value is in the adverse region** (threshold-gated, preventing spurious reasons).

6. **Adverse Action Report** — On denial, generates a report with:
   - Primary + secondary reasons in plain language
   - ECOA reason codes (per Reg B §1002.9)
   - RBI Digital Lending Guideline codes (DLG-01 through DLG-07)
   - Credit score & probability of default

### Decision thresholds

| P(default)       | Decision        |
|------------------|-----------------|
| < 0.35           | Approved        |
| 0.35 – 0.60      | Manual review   |
| ≥ 0.60           | Denied (+ report) |

After scoring, an **affordability gate** uses the requested loan: the
estimated EMI (amortising payment at an assumed 12% p.a. — the request
carries no rate) is compared with estimated monthly income. EMI/income
> 0.75 denies regardless of model score (adverse-action reason 41);
> 0.50 demotes an approval to manual review. Declared income is
cross-checked against computed income and flagged in `metadata`.
Slash dates are read **DD/MM first** (`05/06/2026` = 5 June); a first
component ≤ 12 with day > 12 still falls back to MM/DD.

---

## Media

![Underwriting pipeline architecture](media/architecture.png)

![API decisions by borrower persona](media/persona_decisions.png)

![Fairness audit](media/fairness_audit.png)

Regenerate all assets (needs trained model + synthetic data for the live panels):

```bash
python media/generate_media.py
```

---

## Setup

### Prerequisites

- Python 3.10+
- pip

### Install dependencies

```bash
cd cashflow-underwriting-engine
pip install -r requirements.txt
```

### Generate synthetic data

Generates 6 months of realistic bank transactions across 4 borrower personas:

```bash
python data/generate_synthetic_data.py
# Output: data/synthetic_transactions.json
# Summary: data/synthetic_summary.json
```

### Train the model

```bash
python -m src.train_model
# Output: models/xgboost_model.joblib, models/shap_explainer.pkl,
#         models/feature_names.json, models/training_metadata.json
```

Verified training run (1,400 samples from 200 synthetic borrowers):

| Metric | Value |
|---|---|
| Test AUC | 0.952 |
| Demographic parity difference | 0.018 (< 0.20 threshold) |
| Equalized odds difference | 0.074 (< 0.20 threshold) |

The split is **group-disjoint by borrower** (`StratifiedGroupKFold` on
account_id): overlapping windows of one borrower never straddle
train/test, and each borrower's label is assigned once at borrower
level. End-to-end decisions on synthetic borrowers from the generated
dataset (10 per persona, ₹12,000 / 12-month loan) through the API:
stable_salaried 10/10 approved · over_indebted 10/10 denied ·
gambling_risk 9 denied + 1 manual_review · irregular_freelancer mixed
(as designed — its labels are stochastic).

> Windows note: if `python` points to Python 2.7 on your machine, use
> `py -3.12` (Windows) or `python3` (Linux/macOS) for all commands.

### Run the API

```bash
python -m uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload
```

API docs available at `http://localhost:8000/docs` (Swagger UI).

### Run tests

```bash
python -m pytest tests/test_pipeline.py -v
```

---

## API

### `GET /health`

```bash
curl http://localhost:8000/health
```

```json
{
  "status": "ok",
  "model_loaded": true,
  "explainer_loaded": true,
  "model_version": "1.0.0"
}
```

### `POST /underwrite`

```bash
curl -X POST http://localhost:8000/underwrite \
  -H "Content-Type: application/json" \
  -d @- <<'EOF'
{
  "borrower_id": "borrower_001",
  "account_id": "acc_001",
  "loan_amount_requested": 10000,
  "loan_term_months": 12,
  "monthly_income_declared": 3500,
  "transactions": [
    {
      "transaction_id": "txn_001",
      "account_id": "acc_001",
      "raw_date": "2026-09-15",
      "description": "PAYROLL ACME CORP",
      "amount": 3500.00,
      "direction": "credit",
      "mcc": 1711,
      "balance_after": 5200.00
    },
    {
      "transaction_id": "txn_002",
      "account_id": "acc_001",
      "raw_date": "2026-09-18",
      "description": "SHELL GAS #482",
      "amount": -45.00,
      "direction": "debit",
      "mcc": 4111,
      "balance_after": 5155.00
    },
    {
      "transaction_id": "txn_003",
      "account_id": "acc_001",
      "raw_date": "2026-09-20",
      "description": "GROCERY STORE #123",
      "amount": -180.00,
      "direction": "debit",
      "mcc": 5411,
      "balance_after": 4975.00
    }
  ]
}
EOF
```

**Approved response (measured from this payload; abbreviated):**

```json
{
  "borrower_id": "borrower_001",
  "account_id": "acc_001",
  "decision": "approved",
  "score": {
    "probability_of_default": 0.0027,
    "credit_score": 848,
    "risk_tier": "low",
    "monotonic_violation_check": true
  },
  "features": {
    "total_income_30d": 3500.0,
    "total_expense_30d": 225.0,
    "expense_ratio_30d": 0.064,
    "income_volatility_30d": 0.0
  },
  "explanations": [
    {
      "feature": "avg_daily_balance_30d",
      "direction": "negative",
      "shap_value": -1.4175,
      "ecoa_reason_code": null,
      "description": "SHAP contribution: -1.4175"
    }
  ],
  "adverse_action": null
}
```

**Denied response includes adverse action report:**

```json
{
  "decision": "denied",
  "adverse_action": {
    "borrower_id": "borrower_001",
    "decision": "denied",
    "credit_score": 410,
    "probability_of_default": 0.82,
    "primary_reason": "Your recent expenses represent a high proportion of your income...",
    "secondary_reasons": ["We detected recent gambling-related merchant transactions..."],
    "ecoa_reason_codes": ["36", "33"],
    "rbi_reason_codes": ["DLG-01", "DLG-03"],
    "explanation_summary": "Your application was declined. The principal reason was: ..."
  }
}
```

---

## Project Structure

```
cashflow-underwriting-engine/
├── README.md
├── requirements.txt
├── data/
│   ├── generate_synthetic_data.py   # 4-persona synthetic transaction generator
│   ├── synthetic_transactions.json  # (generated)
│   └── synthetic_summary.json       # (generated)
├── models/                          # (created during training)
│   ├── xgboost_model.joblib
│   ├── shap_explainer.pkl
│   ├── feature_names.json
│   └── training_metadata.json
├── src/
│   ├── __init__.py
│   ├── schemas.py                   # Pydantic models (requests, responses, features)
│   ├── categorizer.py               # TF-IDF + LR narrator classifier
│   ├── feature_engineering.py       # 30/60/90-day cash-flow features
│   ├── train_model.py               # XGBoost + Fairlearn audit + SHAP
│   ├── adverse_action.py            # SHAP → ECOA/RBI reason code mapper
│   └── api.py                       # FastAPI microservice
└── tests/
    └── test_pipeline.py             # Feature math, edge cases, determinism
```

---

## Regulatory Notes

### ECOA / Regulation B (US)
- Adverse action notices are generated on every denial (§1002.9(a)(2)).
- Reason codes reflect the principal factors influencing the decision, ranked by SHAP magnitude.
- Capped at 4 reasons per Reg B guidance.
- Plain-language explanations are provided alongside codes.

### RBI Digital Lending Guidelines (India)
- Key Fact Statement (KFS) compatible reason disclosure.
- DLG codes (DLG-01 to DLG-07) map cash-flow signals to RBI-equivalent categories.
- Sensitive attributes are audited via Fairlearn but never used as model inputs (fair lending).

### Fairness
- Fairlearn demographic parity & equalized odds audits run at training time.
- Threshold: difference < 0.20 (configurable).
- Per-group selection rates are persisted in `training_metadata.json`.

---

## Design Decisions

| Decision | Rationale |
|----------|-----------|
| Monotonic constraints in XGBoost | Regulatory defensibility — risk must increase monotonically with adverse signals. Prevents nonsensical model behaviour on out-of-distribution inputs. |
| Threshold-gated reason mapping | A feature only becomes an adverse reason if its value is actually in the adverse region. Eliminates spurious reason codes from statistical noise. |
| Deterministic SHAP→reason mapping | Same inputs → same codes. No LLM paraphrasing in the regulatory path. Auditable and reproducible. |
| TF-IDF + Logistic Regression for categorizer | Interpretable, fast, robust to messy bank strings. Character n-grams could be added for abbreviation handling. |
| Features anchored to application date | Rolling windows are backward-looking from the latest transaction. No look-ahead leakage. |
| Conservative defaults for sparse data | Empty transaction sets produce maximum-risk features (volatility=1.0, expense_ratio=5.0) rather than crashing. The model will correctly assign high risk. |

---

## Limitations & Production Roadmap

- **Synthetic training data** — Real deployment requires labelled repayment outcomes from a lending portfolio.
- **Categorizer training** — In production, train on the lender's actual transaction descriptors with human-labelled categories.
- **Calibration** — Apply Platt scaling or isotonic regression for well-calibrated probabilities.
- **Drift monitoring** — Track feature distributions and SHAP stability over time.
- **Consent & privacy** — Integrate Account Aggregator consent artifacts (FIU/FIP flow) and data-retention policies per DPDP Act / GLBA.
- **Model risk management** — SR 11-7 / RBI model governance: validation, challenger models, periodic re-training.
