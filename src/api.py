"""
FastAPI microservice exposing `/underwrite` and `/health` endpoints.

The underwriting pipeline:
  1. Normalize & categorize raw transactions (TF-IDF classifier).
  2. Compute 30/60/90-day cash-flow features.
  3. Score with XGBoost (monotonic constraints enforced at training).
  4. Compute SHAP explanations.
  5. If denied, generate a regulatory Adverse Action Report.

Run:
    uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload
"""

from __future__ import annotations

import json
import logging
import pickle
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import shap
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from .adverse_action import build_adverse_action_report, shap_dict_to_explainable
from .categorizer import TransactionCategorizer, normalize_transactions
from .feature_engineering import compute_features, features_to_dict
from .schemas import (
    FeatureSummary,
    HealthResponse,
    ModelScore,
    UnderwriteRequest,
    UnderwriteResponse,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ── Paths ───────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODELS_DIR / "xgboost_model.joblib"
EXPLAINER_PATH = MODELS_DIR / "shap_explainer.pkl"
FEATURE_NAMES_PATH = MODELS_DIR / "feature_names.json"

# ── Global model state ──────────────────────────────────────────────────────
_model = None
_explainer = None
_feature_names: list[str] = []
_categorizer: Optional[TransactionCategorizer] = None


def _load_feature_names() -> list[str]:
    if FEATURE_NAMES_PATH.exists():
        with open(FEATURE_NAMES_PATH) as f:
            return json.load(f)
    return [
        "total_income_30d", "total_expense_30d",
        "total_income_60d", "total_expense_60d",
        "total_income_90d", "total_expense_90d",
        "avg_daily_balance_30d", "min_balance_30d",
        "n_transactions_30d", "n_income_days_30d",
        "income_volatility_30d", "expense_ratio_30d",
        "net_cash_flow_90d", "n_gambling_txns_90d",
        "gambling_amount_90d", "n_cash_advance_txns_90d",
        "overdraft_count_30d", "n_unique_merchants_90d",
    ]


def _score_to_credit_score(prob: float) -> int:
    """Map P(default) → credit score on 300–850 scale (inverted)."""
    score = int(850 - prob * 550)
    return max(300, min(850, score))


def _risk_tier(prob: float) -> str:
    if prob < 0.25:
        return "low"
    if prob < 0.55:
        return "medium"
    return "high"


def _compute_shap_dict(feature_vector: np.ndarray) -> dict[str, float]:
    """
    Compute SHAP values for a single applicant and return as a dict.
    Falls back to zero contributions if explainer is unavailable.
    """
    if _explainer is None or _model is None:
        return {name: 0.0 for name in _feature_names}

    try:
        shap_vals = _explainer.shap_values(feature_vector)
        # Handle different SHAP output shapes across versions
        arr = np.array(shap_vals)
        if arr.ndim == 3:
            # (n_samples, n_features, n_classes) or (n_classes, n_samples, n_features)
            # For binary XGBoost typically shape (1, n_features) or (n_samples, n_features)
            arr = arr[0] if arr.shape[0] == len(_feature_names) else arr[:, :, 1]
            if arr.ndim == 2:
                arr = arr[0]
        elif arr.ndim == 2 and arr.shape[0] > 1:
            arr = arr[-1]  # positive class
        elif arr.ndim == 2 and arr.shape[1] == 1:
            arr = arr[:, 0]
        arr = arr.flatten()
        if len(arr) != len(_feature_names):
            logger.warning(f"SHAP shape mismatch: got {len(arr)}, expected {len(_feature_names)}")
            return {name: 0.0 for name in _feature_names}
        return {name: float(val) for name, val in zip(_feature_names, arr)}
    except Exception as e:
        logger.warning(f"SHAP computation failed: {e}")
        return {name: 0.0 for name in _feature_names}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model, explainer, and categorizer at startup."""
    global _model, _explainer, _feature_names, _categorizer

    _feature_names = _load_feature_names()

    if MODEL_PATH.exists():
        _model = joblib.load(MODEL_PATH)
        logger.info("[OK] XGBoost model loaded")
    else:
        logger.warning(f"[WARN]  Model not found at {MODEL_PATH}. Run train_model.py first.")

    if EXPLAINER_PATH.exists():
        with open(EXPLAINER_PATH, "rb") as f:
            _explainer = pickle.load(f)
        logger.info("[OK] SHAP explainer loaded")
    else:
        logger.warning("[WARN]  SHAP explainer not found.")

    _categorizer = TransactionCategorizer()
    _categorizer.load_or_train()
    logger.info("[OK] Transaction categorizer ready")

    yield

    # Shutdown cleanup
    _model = None
    _explainer = None
    _categorizer = None
    logger.info("Shutdown complete.")


app = FastAPI(
    title="Alternative Cash-Flow Credit Underwriting Engine",
    description="Open Banking / AA cash-flow underwriting with XAI & ECOA/RBI adverse action reporting.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """Liveness + model readiness probe."""
    return HealthResponse(
        status="ok" if _model is not None else "degraded",
        model_loaded=_model is not None,
        explainer_loaded=_explainer is not None,
        model_version="1.0.0",
    )


@app.exception_handler(ValueError)
async def value_error_handler(request: Request, exc: ValueError):
    return JSONResponse(status_code=422, content={"detail": str(exc)})


@app.post("/underwrite", response_model=UnderwriteResponse)
async def underwrite(req: UnderwriteRequest) -> UnderwriteResponse:
    """
    Full underwriting pipeline for a single borrower application.

    Steps:
      1. Normalize & categorize transactions.
      2. Compute 30/60/90-day cash-flow features.
      3. Score with XGBoost.
      4. Compute SHAP explanations.
      5. Decide (approved / denied / manual_review).
      6. On denial, generate Adverse Action Report.

    Decision thresholds:
      - P(default) < 0.35  → approved
      - 0.35 ≤ P < 0.60    → manual_review
      - P ≥ 0.60           → denied (adverse action report generated)
    """
    if _model is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Run `python -m src.train_model` first.",
        )
    if _categorizer is None:
        raise HTTPException(status_code=503, detail="Categorizer not initialized.")

    # ── 1. Normalize & categorize ──────────────────────────────────────────
    try:
        normalized = normalize_transactions(
            [t.model_dump() for t in req.transactions],
            _categorizer,
        )
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Transaction normalization failed: {e}")

    # ── 2. Feature engineering ─────────────────────────────────────────────
    app_date = req.application_date
    features: FeatureSummary = compute_features(normalized, reference_date=app_date)

    # ── 3. Model scoring ───────────────────────────────────────────────────
    feature_dict = features_to_dict(features)
    X = np.array([[feature_dict.get(name, 0.0) for name in _feature_names]], dtype=float)

    try:
        prob_default = float(_model.predict_proba(X)[0, 1])
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Model prediction failed: {e}")

    credit_score = _score_to_credit_score(prob_default)
    tier = _risk_tier(prob_default)

    # Monotonicity spot-check: verify that increasing expense_ratio
    # does not decrease P(default) (should hold by construction)
    monotonic_ok = True
    try:
        prob_idx = _feature_names.index("expense_ratio_30d")
        X_perturbed = X.copy()
        X_perturbed[0, prob_idx] = X[0, prob_idx] + 0.5
        prob_perturbed = float(_model.predict_proba(X_perturbed)[0, 1])
        monotonic_ok = prob_perturbed >= prob_default - 1e-9
    except Exception:
        pass

    score = ModelScore(
        probability_of_default=prob_default,
        credit_score=credit_score,
        risk_tier=tier,
        monotonic_violation_check=monotonic_ok,
    )

    # ── 4. SHAP explanations ───────────────────────────────────────────────
    shap_dict = _compute_shap_dict(X)
    explanations = shap_dict_to_explainable(shap_dict, features)

    # ── 5. Decision ────────────────────────────────────────────────────────
    if prob_default < 0.35:
        decision = "approved"
    elif prob_default < 0.60:
        decision = "manual_review"
    else:
        decision = "denied"

    # ── 6. Adverse action report (on denial) ───────────────────────────────
    adverse_action = None
    if decision == "denied":
        adverse_action = build_adverse_action_report(
            borrower_id=req.borrower_id,
            account_id=req.account_id,
            application_date=app_date,
            score=score,
            features=features,
            shap_values=shap_dict,
            decision=decision,
        )

    return UnderwriteResponse(
        borrower_id=req.borrower_id,
        account_id=req.account_id,
        decision=decision,
        score=score,
        features=features,
        explanations=explanations,
        adverse_action=adverse_action,
        metadata={
            "n_transactions_processed": len(normalized),
            "model_version": "1.0.0",
            "decision_thresholds": {"approved_below": 0.35, "denied_above": 0.60},
        },
    )