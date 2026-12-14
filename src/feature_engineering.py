"""
Rolling cash-flow stability & risk signal extractor.

Computes features over 30/60/90-day windows anchored to the most
recent transaction date (i.e. the application date). All features
are dollar/currency-denominated unless noted otherwise.

Feature philosophy
------------------
- Credit decisions on cash-flow data should reflect *stability*,
  *liquidity buffer*, and *behavioral risk signals*, not just raw totals.
- Income volatility (CV) matters more than average income for
  irregular earners.
- Gambling / cash-advance activity is a strong negative signal.
- Overdraft proxies (balance drops below thresholds) are captured
  via ``balance_after`` when available.
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Optional

import numpy as np
import pandas as pd

from .schemas import TransactionCategory, TransactionNormalized, FeatureSummary


# ── Type aliases ────────────────────────────────────────────────────────────
FeatureDict = dict[str, float]


def _window_transactions(
    df: pd.DataFrame, reference_date, days: int
) -> pd.DataFrame:
    """
    Filter DataFrame to transactions within ``days`` of reference_date
    (inclusive of reference_date, exclusive of start).
    """
    cutoff = reference_date - timedelta(days=days)
    return df[(df["transaction_date"] > cutoff) & (df["transaction_date"] <= reference_date)]


def compute_window_features(
    df: pd.DataFrame, reference_date, days: int
) -> dict:
    """
    Compute aggregate stats for a single rolling window.

    Returns a dict with:
      - total_income, total_expense, net_cash_flow
      - n_transactions, n_income_days
      - gambling_amount, n_gambling, n_cash_advance
      - unique_merchants
      - overdraft_count (balance_after < 0)
    """
    window = _window_transactions(df, reference_date, days)
    if window.empty:
        return {
            "total_income": 0.0,
            "total_expense": 0.0,
            "net_cash_flow": 0.0,
            "n_transactions": 0,
            "n_income_days": 0,
            "gambling_amount": 0.0,
            "n_gambling": 0,
            "n_cash_advance": 0,
            "unique_merchants": 0,
            "overdraft_count": 0,
            "avg_daily_balance": 0.0,
            "min_balance": 0.0,
            "has_balance_data": 0,
        }

    income = window[window["amount"] > 0]["amount"].sum()
    expense = -window[window["amount"] < 0]["amount"].sum()  # positive magnitude

    gambling = window[window["category"] == TransactionCategory.GAMBLING.value]
    cash_adv = window[window["category"] == TransactionCategory.CASH_ADVANCE.value]

    # Overdraft proxy: balance_after < 0 (if available)
    balances = window["balance_after"].dropna()
    overdraft_count = int((balances < 0).sum()) if not balances.empty else 0
    # Daily balance = last balance_after of each day (a per-transaction
    # mean would overweight days with many transactions).
    if not balances.empty:
        daily_last = (
            window.dropna(subset=["balance_after"])
            .sort_values("transaction_date")
            .groupby("transaction_date")["balance_after"]
            .last()
        )
        avg_daily_balance = float(daily_last.mean())
        min_balance = float(daily_last.min())
    else:
        avg_daily_balance = 0.0
        min_balance = 0.0

    income_days = window[window["amount"] > 0]["transaction_date"].nunique()

    return {
        "total_income": float(income),
        "total_expense": float(expense),
        "net_cash_flow": float(income - expense),
        "n_transactions": int(len(window)),
        "n_income_days": int(income_days),
        "gambling_amount": float(-gambling["amount"].sum()) if not gambling.empty else 0.0,
        "n_gambling": int(len(gambling)),
        "n_cash_advance": int(len(cash_adv)),
        "unique_merchants": int(window["clean_description"].nunique()) if "clean_description" in window else 0,
        "overdraft_count": overdraft_count,
        "avg_daily_balance": avg_daily_balance,
        "min_balance": min_balance,
        "has_balance_data": int(not balances.empty),
    }


def compute_income_volatility(
    df: pd.DataFrame, reference_date, days: int = 30
) -> float:
    """
    Income coefficient of variation (std / mean) over the window.

    Uses daily-aggregated income. With fewer than 2 income days in the
    window, the lookback widens to 90 days before giving up: a single
    monthly payday inside 30 days is not evidence of instability
    (return 0.0; income frequency itself is captured separately by
    ``n_income_days_30d``). No income at all returns 1.0.
    """
    window = _window_transactions(df, reference_date, days)
    income_df = window[window["amount"] > 0]
    if income_df.empty:
        return 1.0

    daily_income = income_df.groupby("transaction_date")["amount"].sum()
    if len(daily_income) < 2:
        wide = _window_transactions(df, reference_date, max(days, 90))
        wide_income = wide[wide["amount"] > 0]
        daily_income = wide_income.groupby("transaction_date")["amount"].sum()
        if len(daily_income) < 2:
            return 0.0 if len(daily_income) == 1 else 1.0

    mean = daily_income.mean()
    if mean == 0:
        return 1.0
    cv = daily_income.std() / mean
    return float(min(cv, 2.0))  # cap at 2.0 to avoid extreme outliers


def compute_expense_ratio(df: pd.DataFrame, reference_date, days: int = 30) -> float:
    """Expense-to-income ratio for a window. Capped at 5.0."""
    w = compute_window_features(df, reference_date, days)
    income = w["total_income"]
    if income == 0:
        # No income → ratio is undefined; use a high value signalling stress
        return 5.0 if w["total_expense"] > 0 else 0.0
    ratio = w["total_expense"] / income
    return float(min(ratio, 5.0))


def compute_features(
    transactions: list[TransactionNormalized],
    reference_date: Optional[date] = None,
) -> FeatureSummary:
    """
    Compute the full 18-feature set used for model scoring.

    Anchoring:
      - reference_date defaults to the latest transaction date.
      - 30/60/90-day windows are counted backwards from reference_date.

    Empty / sparse inputs produce zero-filled features with
    sensible defaults rather than raising — the model will assign
    a high-risk score, which is the correct conservative behaviour.

    Returns a FeatureSummary.
    """
    if not transactions:
        return FeatureSummary(
            total_income_30d=0.0,
            total_expense_30d=0.0,
            total_income_60d=0.0,
            total_expense_60d=0.0,
            total_income_90d=0.0,
            total_expense_90d=0.0,
            avg_daily_balance_30d=0.0,
            min_balance_30d=0.0,
            n_transactions_30d=0,
            n_income_days_30d=0,
            income_volatility_30d=1.0,
            expense_ratio_30d=5.0,
            net_cash_flow_90d=0.0,
            n_gambling_txns_90d=0,
            gambling_amount_90d=0.0,
            n_cash_advance_txns_90d=0,
            overdraft_count_30d=0,
            n_unique_merchants_90d=0,
            balance_data_available_30d=0,
        )

    # Build DataFrame
    records = [
        {
            "transaction_date": t.transaction_date,
            "amount": t.amount,
            "category": t.category.value,
            "clean_description": t.clean_description,
            "balance_after": t.balance_after,
            "is_risk_mcc": t.is_risk_mcc,
        }
        for t in transactions
    ]
    df = pd.DataFrame(records)

    if reference_date is None:
        reference_date = df["transaction_date"].max()

    w30 = compute_window_features(df, reference_date, 30)
    w60 = compute_window_features(df, reference_date, 60)
    w90 = compute_window_features(df, reference_date, 90)

    income_vol = compute_income_volatility(df, reference_date, 30)
    expense_ratio = compute_expense_ratio(df, reference_date, 30)

    return FeatureSummary(
        total_income_30d=w30["total_income"],
        total_expense_30d=w30["total_expense"],
        total_income_60d=w60["total_income"],
        total_expense_60d=w60["total_expense"],
        total_income_90d=w90["total_income"],
        total_expense_90d=w90["total_expense"],
        avg_daily_balance_30d=w30["avg_daily_balance"],
        min_balance_30d=w30["min_balance"],
        n_transactions_30d=w30["n_transactions"],
        n_income_days_30d=w30["n_income_days"],
        income_volatility_30d=income_vol,
        expense_ratio_30d=expense_ratio,
        net_cash_flow_90d=w90["net_cash_flow"],
        n_gambling_txns_90d=w90["n_gambling"],
        gambling_amount_90d=w90["gambling_amount"],
        n_cash_advance_txns_90d=w90["n_cash_advance"],
        overdraft_count_30d=w30["overdraft_count"],
        n_unique_merchants_90d=w90["unique_merchants"],
        balance_data_available_30d=w30["has_balance_data"],
    )


def features_to_dict(features: FeatureSummary) -> FeatureDict:
    """Convert FeatureSummary to a plain dict for model inference."""
    return features.model_dump()


def features_to_vector(features: FeatureSummary, feature_names: list[str]) -> np.ndarray:
    """
    Convert FeatureSummary to a numpy array in the order specified
    by feature_names (must match training-time column order).
    """
    d = features.model_dump()
    return np.array([[d.get(name, 0.0) for name in feature_names]], dtype=float)
