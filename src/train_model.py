"""
Train the XGBoost credit model with monotonic constraints,
run Fairlearn bias audit, and persist model + SHAP explainer.

Training data
-------------
Synthetic transactions in ``data/synthetic_transactions.json``
are featurized per borrower-account, then labelled by persona:
  - stable_salaried    → non-default (label 0)
  - irregular_freelancer → mixed (label 0 or 1, weighted 70/30)
  - over_indebted      → default (label 1)
  - gambling_risk      → default (label 1)

Sensitive attributes for the bias audit: an independent synthetic
audit group (balanced within each persona; see
_audit group assignment in _build_training_frame).
Persona cannot be the audit attribute because it determines the
label by construction. In production this would be a real protected
attribute like gender/age, collected separately, NEVER used as a
model feature, and used only for auditing.

Monotonic constraints
---------------------
Rationale: as a risk feature worsens (higher expense ratio, higher
gambling spend, lower balance), P(default) must not decrease.

  increasing (1):  expense_ratio, income_volatility, gambling_amount,
                   n_gambling, n_cash_advance, overdraft_count
  decreasing (-1): total_income, avg_daily_balance, min_balance,
                   net_cash_flow, n_income_days
  unconstrained (0): others
"""

from __future__ import annotations

import json
import pickle
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import classification_report, roc_auc_score
import xgboost as xgb

from .categorizer import CategorizerConfig, TransactionCategorizer, normalize_transactions
from .feature_engineering import compute_features, features_to_dict

# ── Paths ───────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "synthetic_transactions.json"
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODELS_DIR / "xgboost_model.joblib"
EXPLAINER_PATH = MODELS_DIR / "shap_explainer.pkl"
FEATURE_NAMES_PATH = MODELS_DIR / "feature_names.json"
CAT_PATH = MODELS_DIR / "categorizer.pkl"

# ── Feature list (must match FeatureSummary fields) ─────────────────────────
FEATURE_NAMES = [
    "total_income_30d",
    "total_expense_30d",
    "total_income_60d",
    "total_expense_60d",
    "total_income_90d",
    "total_expense_90d",
    "avg_daily_balance_30d",
    "min_balance_30d",
    "n_transactions_30d",
    "n_income_days_30d",
    "income_volatility_30d",
    "expense_ratio_30d",
    "net_cash_flow_90d",
    "n_gambling_txns_90d",
    "gambling_amount_90d",
    "n_cash_advance_txns_90d",
    "overdraft_count_30d",
    "n_unique_merchants_90d",
]

# Monotonic constraints: +1 means P(default) increases with feature,
# -1 means P(default) decreases, 0 unconstrained.
MONOTONIC_CONSTRAINTS = {
    "total_income_30d": -1,
    "total_expense_30d": 0,       # ambiguous: high spend may be high income
    "total_income_60d": -1,
    "total_expense_60d": 0,
    "total_income_90d": -1,
    "total_expense_90d": 0,
    "avg_daily_balance_30d": -1,
    "min_balance_30d": -1,
    "n_transactions_30d": 0,     # volume alone is ambiguous
    "n_income_days_30d": -1,     # more income days → lower risk
    "income_volatility_30d": 1,
    "expense_ratio_30d": 1,
    "net_cash_flow_90d": -1,
    "n_gambling_txns_90d": 1,
    "gambling_amount_90d": 1,
    "n_cash_advance_txns_90d": 1,
    "overdraft_count_30d": 1,
    "n_unique_merchants_90d": 0,  # diversity is not monotonic
}

MONOTONIC_TUPLE = tuple(MONOTONIC_CONSTRAINTS[f] for f in FEATURE_NAMES)

# ── Persona → label mapping ──────────────────────────────────────────────────
PERSONA_LABELS: dict[str, float] = {
    "stable_salaried": 0.0,
    "irregular_freelancer": 0.3,   # handled specially below — weighted sampling
    "over_indebted": 1.0,
    "gambling_risk": 1.0,
}


def _build_training_frame(categorizer: TransactionCategorizer) -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """
    Load synthetic transactions, group by borrower-account, featurize,
    and assign default labels. Returns (X, y, audit_groups, account_ids).

    Labels are assigned **per borrower** (in particular, a freelancer's
    stochastic label is drawn once per account, not per window), and
    account_ids are returned so the train/test split can be grouped by
    borrower — overlapping windows of one borrower must never straddle
    the split.
    """
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Synthetic data not found at {DATA_PATH}. "
            "Run `python data/generate_synthetic_data.py` first."
        )

    with open(DATA_PATH) as f:
        raw = json.load(f)

    raw_txns = raw["transactions"]
    # Convert synthetic format → TransactionNormalized-friendly dicts
    converted = []
    for t in raw_txns:
        converted.append(
            {
                "transaction_id": t["id"],
                "account_id": t.get("account_id") or f"acc_{t['persona']}",
                "raw_date": t["date_raw"],
                "description": t["description"],
                "amount": t["amount"],
                "direction": "credit" if t["amount"] >= 0 else "debit",
                "mcc": t["mcc"],
                "balance_after": t["balance_after"],
                "currency": "INR",
            }
        )

    normalized = normalize_transactions(converted, categorizer)

    # Group by account_id: the generator emits one account per borrower.
    # Each sample is a 90-day window slid over that borrower's history.
    rng = np.random.default_rng(seed=42)

    rows: list[dict] = []
    labels: list[float] = []
    sensitive: list[str] = []
    groups: list[str] = []

    # Group normalized txns by account_id (persona)
    by_account: dict[str, list] = {}
    for txn in normalized:
        by_account.setdefault(txn.account_id, []).append(txn)

    # Sliding 90-day windows per borrower account.
    # account_id format: acc_<persona>_<idx> -> persona is the middle part.
    def _persona_of(account_id: str) -> str:
        parts = account_id.split("_")
        return "_".join(parts[1:-1]) if len(parts) >= 3 else account_id.replace("acc_", "")

    # Independent audit attribute (synthetic stand-in for a protected
    # attribute such as gender/age band). It must be independent of
    # persona/label by construction -- persona determines the label, so
    # using it as the sensitive attribute would make demographic parity
    # meaningless (always maximally violated). Accounts are assigned
    # alternately within each persona, so both audit groups contain the
    # same persona mix and the audit measures the model, not sampling
    # noise in group composition. In production, replace with the real
    # protected attribute, collected separately and NEVER used as a
    # model feature.
    _audit_assignments: dict[str, str] = {}
    _persona_counter: dict[str, int] = {}
    for _acct in by_account:
        _p = _persona_of(_acct)
        _n = _persona_counter.get(_p, 0)
        _audit_assignments[_acct] = "group_a" if _n % 2 == 0 else "group_b"
        _persona_counter[_p] = _n + 1

    def _audit_group(account_id: str) -> str:
        return _audit_assignments[account_id]

    for account_id, txns in by_account.items():
        persona = _persona_of(account_id)
        if persona not in PERSONA_LABELS:
            raise ValueError(f"Unknown persona {persona!r} for account {account_id!r}")
        # One label per borrower. Freelancers are stochastic at the
        # borrower level (30% positive), never re-rolled per window.
        if persona == "irregular_freelancer":
            borrower_label = 1.0 if rng.random() < 0.3 else 0.0
        else:
            borrower_label = PERSONA_LABELS[persona]

        txns_sorted = sorted(txns, key=lambda t: t.transaction_date)
        # Sliding windows: start dates offset by 15 days
        start = txns_sorted[0].transaction_date
        end = txns_sorted[-1].transaction_date
        cursor = start
        while cursor + timedelta(days=90) <= end:
            window_end = cursor + timedelta(days=90)
            window_txns = [t for t in txns_sorted if cursor < t.transaction_date <= window_end]
            if len(window_txns) >= 20:  # minimum density
                feats = compute_features(window_txns, reference_date=window_end)
                fd = features_to_dict(feats)
                rows.append(fd)
                labels.append(borrower_label)
                # Sensitive attribute for audit only (never a feature)
                sensitive.append(_audit_group(account_id))
                groups.append(account_id)
            cursor += timedelta(days=15)

    X_df = pd.DataFrame(rows, columns=FEATURE_NAMES)
    y = pd.Series(labels, name="default")
    sens = pd.Series(sensitive, name="audit_group")
    grp = pd.Series(groups, name="account_id")

    return X_df, y, sens, grp


def train_and_evaluate() -> dict:
    """
    Full training pipeline:
      1. Build training frame from synthetic data.
      2. Split train/test.
      3. Train XGBoost with monotonic constraints.
      4. Evaluate (AUC, classification report).
      5. Fairlearn bias audit (demographic parity & equalized odds).
      6. Persist model, explainer, feature names.
    """
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    categorizer = TransactionCategorizer(
        CategorizerConfig(vocabulary={}, model_path=CAT_PATH)
    )
    categorizer.load_or_train()
    X, y, sensitive, groups = _build_training_frame(categorizer)

    print(f"Training samples: {len(X)}")
    print(f"Class distribution: {Counter(y)}")
    print(f"Feature names: {FEATURE_NAMES}")

    # Group-disjoint split: all windows of a borrower go to exactly one
    # side, so the test AUC measures generalisation to unseen borrowers.
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    train_idx, test_idx = next(sgkf.split(X, y, groups))
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    sens_test = sensitive.iloc[test_idx]

    # ── XGBoost with monotonic constraints ─────────────────────────────────
    model = xgb.XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.08,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=1.5,
        reg_alpha=0.1,
        monotone_constraints=MONOTONIC_TUPLE,
        eval_metric="logloss",
        random_state=42,
    )
    model.fit(X_train, y_train)

    # ── Evaluation ──────────────────────────────────────────────────────────
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    auc = roc_auc_score(y_test, y_proba)
    print(f"\n── XGBoost Evaluation ──")
    print(f"Test AUC: {auc:.4f}")
    print(classification_report(y_test, y_pred, target_names=["non-default", "default"]))

    # ── SHAP explainer ──────────────────────────────────────────────────────
    explainer = shap.TreeExplainer(model)
    # Quick sanity: compute SHAP on a small test slice (modern Explainer
    # call API preferred; shap_values() is deprecatedupstream).
    sample = X_test.iloc[:5]
    try:
        shap_vals = explainer(sample).values
    except Exception:
        shap_vals = explainer.shap_values(sample)
    # shap_values shape: (n_samples, n_features) for binary XGBoost
    print(f"SHAP values computed: shape={np.array(shap_vals).shape}")

    # ── Fairlearn bias audit ────────────────────────────────────────────────
    try:
        from fairlearn.metrics import (
            demographic_parity_difference,
            equalized_odds_difference,
            MetricFrame,
        )

        dp_diff = demographic_parity_difference(y_test, y_pred, sensitive_features=sens_test)
        eo_diff = equalized_odds_difference(y_test, y_pred, sensitive_features=sens_test)

        print(f"\n── Fairness Audit (Fairlearn) ──")
        print(f"Demographic parity difference: {dp_diff:.4f}  (threshold: < 0.20)")
        print(f"Equalized odds difference:    {eo_diff:.4f}  (threshold: < 0.20)")

        # Per-group selection rates
        mf = MetricFrame(
            metrics={"selection_rate": lambda y_true, y_pred: y_pred.mean()},
            y_true=y_test, y_pred=y_pred, sensitive_features=sens_test,
        )
        print("Selection rate by group:")
        print(mf.by_group)

        bias_report = {
            "demographic_parity_difference": float(dp_diff),
            "equalized_odds_difference": float(eo_diff),
            "selection_rate_by_group": mf.by_group.to_dict(),
            "passed_dp_threshold": bool(dp_diff < 0.20),
            "passed_eo_threshold": bool(eo_diff < 0.20),
        }
    except ImportError:
        print("fairlearn not installed — skipping bias audit.")
        bias_report = {"note": "fairlearn not available"}

    # ── Persistence ─────────────────────────────────────────────────────────
    joblib.dump(model, MODEL_PATH)
    with open(EXPLAINER_PATH, "wb") as f:
        pickle.dump(explainer, f)
    with open(FEATURE_NAMES_PATH, "w") as f:
        json.dump(FEATURE_NAMES, f, indent=2)

    print(f"\n[OK] Model saved to {MODEL_PATH}")
    print(f"[OK] Explainer saved to {EXPLAINER_PATH}")
    print(f"[OK] Feature names saved to {FEATURE_NAMES_PATH}")

    # Save training metadata
    meta = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "n_training_samples": int(len(X_train)),
        "n_test_samples": int(len(X_test)),
        "test_auc": float(auc),
        "feature_names": FEATURE_NAMES,
        "monotonic_constraints": MONOTONIC_TUPLE,
        "class_distribution": {str(k): int(v) for k, v in Counter(y).items()},
        "bias_audit": bias_report,
    }
    with open(MODELS_DIR / "training_metadata.json", "w") as f:
        json.dump(meta, f, indent=2)

    return meta


if __name__ == "__main__":
    train_and_evaluate()