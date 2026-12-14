#!/usr/bin/env python3
"""
Generate LinkedIn/GitHub media assets for Glassbox Underwriter.

Outputs (PNG, 200 dpi) into this directory:
  architecture.png          pipeline diagram
  persona_decisions.png     API decision counts per synthetic persona
  fairness_audit.png        Fairlearn DP/EO differences vs 0.20 threshold
  roc_curve.png             group-disjoint test-fold ROC (needs model+data)
  shap_explanations.png     top SHAP drivers for a denied applicant (needs model+data)
  api_approved.png          terminal-style card: approved response (needs model)
  api_denied.png            terminal-style card: affordability-gate denial (needs model)

Aggregate decision counts and headline metrics are the verified numbers
from the training/API runs documented in the README; they are embedded
so the core charts render even without trained artifacts. SHAP/ROC/API
panels are computed live from models/ + data/ when present and skipped
(with a printed note) otherwise.

Run:  python media/generate_media.py
"""

from __future__ import annotations

import json
import textwrap
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

MEDIA_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MEDIA_DIR.parent

import sys  # noqa: E402
sys.path.insert(0, str(PROJECT_ROOT))  # so `src` imports work from media/
MODELS_DIR = PROJECT_ROOT / "models"
DATA_PATH = PROJECT_ROOT / "data" / "synthetic_transactions.json"

# ── Validation-palette constants (dataviz reference palette, light mode) ────
INK = "#191919"
SECONDARY = "#666666"
GRID = "#e7e7e7"
BASELINE = "#c2c2c2"
BLUE = "#257de0"        # categorical slot 1 / diverging negative pole
RED = "#ec4647"         # categorical slot 8 / diverging positive pole
GOOD = "#0aac23"        # status: good
WARNING = "#fbb315"     # status: warning
CRITICAL = "#dc3c3d"    # status: critical
SURFACE_DARK = "#191919"
INK_DARK = "#efefef"
INK_DARK_SEC = "#9c9c9c"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "text.color": INK,
    "axes.edgecolor": BASELINE,
    "axes.labelcolor": SECONDARY,
    "xtick.color": SECONDARY,
    "ytick.color": INK,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})


def _clean(ax, grid_axis="x"):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def _save(fig, name, dark=False):
    path = MEDIA_DIR / name
    fig.savefig(path, dpi=200, bbox_inches="tight",
                facecolor=SURFACE_DARK if dark else "white")
    plt.close(fig)
    print(f"[OK] {path.name}")
    return path


# ── 1. Persona decisions (status palette + direct labels, never colour alone)
def chart_persona_decisions():
    # Verified API outcomes: 10 borrowers/persona, 12,000 loan over 12 months.
    data = [
        ("Stable salaried",       {"approved": 10, "manual_review": 0, "denied": 0}),
        ("Irregular freelancer",  {"approved": 6,  "manual_review": 2, "denied": 2}),
        ("Gambling-risk",         {"approved": 0,  "manual_review": 1, "denied": 9}),
        ("Over-indebted",         {"approved": 0,  "manual_review": 0, "denied": 10}),
    ]
    styles = {
        "approved": (GOOD, "Approved", "white"),
        "manual_review": (WARNING, "Manual review", INK),
        "denied": (CRITICAL, "Denied", "white"),
    }
    fig, ax = plt.subplots(figsize=(10, 4.6))
    y = range(len(data))[::-1]
    for yi, (persona, counts) in zip(y, data):
        left = 0
        for key in ("approved", "manual_review", "denied"):
            n = counts[key]
            if n == 0:
                continue
            colour, _, label_colour = styles[key]
            ax.barh(yi, n, left=left, height=0.58, color=colour,
                    edgecolor="white", linewidth=2)
            ax.text(left + n / 2, yi, str(n), ha="center", va="center",
                    fontsize=12, fontweight="bold", color=label_colour)
            left += n
    handles = [plt.Rectangle((0, 0), 1, 1, color=styles[k][0]) for k in styles]
    ax.legend(handles, [styles[k][1] for k in styles], loc="lower center",
              bbox_to_anchor=(0.5, -0.34), ncol=3, frameon=False, fontsize=11)
    ax.set_yticks(list(y), [d[0] for d in data], fontsize=12)
    ax.set_xlim(0, 10)
    ax.set_xticks(range(0, 11, 2))
    ax.set_xlabel("Borrowers (of 10 per persona)", fontsize=11)
    ax.set_title("API decisions by borrower persona", fontsize=16,
                 fontweight="bold", loc="left", color=INK, pad=24)
    ax.text(0, 1.045, "Synthetic data · 12,000 loan over 12 months · affordability gate active",
            transform=ax.transAxes, fontsize=10.5, color=SECONDARY)
    _clean(ax, grid_axis="x")
    return _save(fig, "persona_decisions.png")


# ── 2. Fairness audit vs threshold ───────────────────────────────────────────
def chart_fairness():
    meta_path = MODELS_DIR / "training_metadata.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        audit = meta["bias_audit"]
        dp, eo = audit["demographic_parity_difference"], audit["equalized_odds_difference"]
    else:  # verified fallback numbers from the documented training run
        dp, eo = 0.0183, 0.0735
    labels = ["Demographic parity\ndifference", "Equalized odds\ndifference"]
    values = [dp, eo]
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    bars = ax.bar(labels, values, width=0.52, color=BLUE, edgecolor="white", linewidth=1.5)
    ax.axhline(0.20, color=CRITICAL, linestyle="--", linewidth=1.6)
    ax.text(1.42, 0.215, "threshold 0.20", color=CRITICAL, fontsize=11,
            fontweight="bold", ha="right")
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.012, f"{v:.3f}",
                ha="center", fontsize=13, fontweight="bold", color=INK)
    ax.set_ylim(0, 0.26)
    ax.set_ylabel("Difference (lower is fairer)", fontsize=11)
    ax.set_title("Fairness audit — Fairlearn, group-disjoint test fold",
                 fontsize=15, fontweight="bold", loc="left", color=INK)
    ax.tick_params(axis="x", labelsize=11.5)
    _clean(ax, grid_axis="y")
    return _save(fig, "fairness_audit.png")


# ── 3. Architecture diagram ──────────────────────────────────────────────────
def chart_architecture():
    fig, ax = plt.subplots(figsize=(12, 4.2))
    ax.set_xlim(0, 12); ax.set_ylim(0, 4.2); ax.axis("off")
    boxes = [
        ("Bank\ntransactions", "Open Banking / AA payloads"),
        ("Categorizer", "TF-IDF + LR · MCC · keywords"),
        ("Cash-flow\nfeatures", "18 signals · 30/60/90-day windows"),
        ("XGBoost\nscorer", "monotonic constraints"),
        ("SHAP +\naffordability", "EMI gate · declared-income check"),
        ("Decision +\nreport", "approve / review / deny · ECOA + RBI codes"),
    ]
    w, h, gap, y0 = 1.85, 1.5, 0.14, 1.35
    x = 0.12
    for i, (title, sub) in enumerate(boxes):
        face = BLUE if i in (0, 5) else "#eef4fc"
        tcol = "white" if i in (0, 5) else INK
        scol = "#d6e6fb" if i in (0, 5) else SECONDARY
        box = FancyBboxPatch((x, y0), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                             facecolor=face, edgecolor=BASELINE, linewidth=1.2)
        ax.add_patch(box)
        wrapped = "\n".join(textwrap.wrap(sub, 24))
        ax.text(x + w / 2, y0 + h - 0.38, title, ha="center", va="center",
                fontsize=11, fontweight="bold", color=tcol, linespacing=1.25)
        ax.text(x + w / 2, y0 + h / 2 - 0.28, wrapped, ha="center", va="center",
                fontsize=9, color=scol, linespacing=1.35)
        if i < len(boxes) - 1:
            ax.add_patch(FancyArrowPatch((x + w + 0.02, y0 + h / 2),
                                         (x + w + gap - 0.02, y0 + h / 2),
                                         arrowstyle="-|>", mutation_scale=16,
                                         color=SECONDARY, linewidth=1.6))
        x += w + gap
    # audit side-note under the scorer
    ax.text(6.0, 0.95, "Fairlearn bias audit at training time (sensitive attribute never a model feature)",
            ha="center", fontsize=10.5, style="italic", color=SECONDARY)
    ax.annotate("", xy=(6.9, y0), xytext=(6.9, 1.12),
                arrowprops=dict(arrowstyle="-|>", color=SECONDARY, lw=1.2,
                                linestyle="--", shrinkA=0, shrinkB=0))
    ax.set_title("Glassbox Underwriter — underwriting pipeline", fontsize=16,
                 fontweight="bold", loc="left", color=INK, pad=14)
    fig.text(0.01, 0.02, "FastAPI service: POST /underwrite · GET /health",
             fontsize=10.5, color=SECONDARY)
    return _save(fig, "architecture.png")


# ── Helpers needing trained artifacts ────────────────────────────────────────
def _load_testclient():
    from fastapi.testclient import TestClient
    from src.api import app
    return TestClient(app)


def _gambling_payload():
    txns_all = json.loads(DATA_PATH.read_text())["transactions"]
    by_acct = defaultdict(list)
    for t in txns_all:
        by_acct[t["account_id"]].append(t)
    acct = sorted(a for a in by_acct if a.startswith("acc_gambling_risk"))[0]
    mine = sorted(by_acct[acct], key=lambda x: x["date"])[-150:]
    return acct, {
        "borrower_id": acct, "account_id": acct,
        "loan_amount_requested": 12000, "loan_term_months": 12,
        "transactions": [{
            "transaction_id": t["id"] + str(i), "account_id": t["account_id"],
            "raw_date": t["date"], "description": t["description"],
            "amount": t["amount"],
            "direction": "credit" if t["amount"] >= 0 else "debit",
            "mcc": t["mcc"], "balance_after": t["balance_after"],
        } for i, t in enumerate(mine)],
    }


def chart_shap():
    acct, payload = _gambling_payload()
    with _load_testclient() as client:
        resp = client.post("/underwrite", json=payload).json()
    top = sorted(resp["explanations"], key=lambda e: -abs(e["shap_value"]))[:10][::-1]
    fig, ax = plt.subplots(figsize=(10, 5.2))
    for yi, e in enumerate(top):
        colour = RED if e["shap_value"] > 0 else BLUE
        ax.barh(yi, e["shap_value"], height=0.62, color=colour,
                edgecolor="white", linewidth=1.5)
        va_x = e["shap_value"] + (0.08 if e["shap_value"] >= 0 else -0.08)
        ha = "left" if e["shap_value"] >= 0 else "right"
        ax.text(va_x, yi, f"{e['shap_value']:+.2f}", va="center", ha=ha,
                fontsize=10.5, fontweight="bold", color=INK)
    ax.axvline(0, color=INK, linewidth=1.2)
    ax.set_yticks(range(len(top)), [e["feature"] for e in top], fontsize=11)
    ax.set_xlabel("SHAP value (risk-increasing →  ·  ← protective)", fontsize=11)
    ax.set_title("Why this applicant was denied — top SHAP drivers", fontsize=15,
                 fontweight="bold", loc="left", color=INK, pad=24)
    ax.text(0, 1.045,
            f"{acct} · decision={resp['decision']} · P(default)={resp['score']['probability_of_default']:.2f} "
            f"· score={resp['score']['credit_score']}",
            transform=ax.transAxes, fontsize=10.5, color=SECONDARY)
    vals = [e["shap_value"] for e in top]
    ax.set_xlim(min(vals) - 0.45, max(vals) * 1.22)
    _clean(ax, grid_axis="x")
    return _save(fig, "shap_explanations.png")


def chart_roc():
    import joblib
    from sklearn.metrics import roc_auc_score, roc_curve
    from sklearn.model_selection import StratifiedGroupKFold
    from src.categorizer import TransactionCategorizer
    from src.train_model import _build_training_frame

    categorizer = TransactionCategorizer()
    categorizer.load_or_train()
    X, y, _sens, groups = _build_training_frame(categorizer)
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    _tr, te = next(sgkf.split(X, y, groups))
    model = joblib.load(MODELS_DIR / "xgboost_model.joblib")
    proba = model.predict_proba(X.iloc[te])[:, 1]
    fpr, tpr, _ = roc_curve(y.iloc[te], proba)
    auc = roc_auc_score(y.iloc[te], proba)
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    ax.plot(fpr, tpr, color=BLUE, linewidth=2.4)
    ax.plot([0, 1], [0, 1], color=SECONDARY, linestyle="--", linewidth=1.4)
    ax.fill_between(fpr, tpr, color=BLUE, alpha=0.10)
    ax.text(0.96, 0.06, f"AUC = {auc:.3f}", ha="right", fontsize=14,
            fontweight="bold", color=INK)
    ax.text(0.96, 0.14, "group-disjoint test fold", ha="right", fontsize=10.5, color=SECONDARY)
    ax.set_xlabel("False positive rate", fontsize=11)
    ax.set_ylabel("True positive rate", fontsize=11)
    ax.set_title("ROC — default prediction on unseen borrowers", fontsize=15,
                 fontweight="bold", loc="left", color=INK)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    _clean(ax, grid_axis="both")
    return _save(fig, "roc_curve.png")


README_PAYLOAD = {
    "borrower_id": "borrower_001", "account_id": "acc_001",
    "loan_amount_requested": 10000, "loan_term_months": 12,
    "monthly_income_declared": 3500,
    "transactions": [
        {"transaction_id": "txn_001", "account_id": "acc_001", "raw_date": "2026-09-15",
         "description": "PAYROLL ACME CORP", "amount": 3500.00, "direction": "credit",
         "mcc": 1711, "balance_after": 5200.00},
        {"transaction_id": "txn_002", "account_id": "acc_001", "raw_date": "2026-09-18",
         "description": "SHELL GAS #482", "amount": -45.00, "direction": "debit",
         "mcc": 4111, "balance_after": 5155.00},
        {"transaction_id": "txn_003", "account_id": "acc_001", "raw_date": "2026-09-20",
         "description": "GROCERY STORE #123", "amount": -180.00, "direction": "debit",
         "mcc": 5411, "balance_after": 4975.00},
    ],
}


def _terminal_card(lines, filename, title):
    fig, ax = plt.subplots(figsize=(11, 5.4))
    fig.patch.set_facecolor(SURFACE_DARK)
    ax.set_xlim(0, 10); ax.set_ylim(0, 5.4); ax.axis("off")
    for i, (dx) in enumerate([0.35, 0.75, 1.15]):
        ax.add_patch(plt.Circle((dx, 5.05), 0.09,
                                color=[CRITICAL, WARNING, GOOD][i], clip_on=False))
    ax.text(1.5, 5.05, title, fontsize=12, color=INK_DARK_SEC, va="center")
    y = 4.62
    for text, colour, bold in lines:
        ax.text(0.35, y, text, fontsize=11.5, family="monospace",
                color=colour, fontweight="bold" if bold else "normal", va="top")
        y -= 0.34
    return _save(fig, filename, dark=True)


def chart_api_cards():
    with _load_testclient() as client:
        ok = client.post("/underwrite", json=README_PAYLOAD).json()
        huge_payload = json.loads(json.dumps(README_PAYLOAD))
        huge_payload["loan_amount_requested"] = 5000000
        denied = client.post("/underwrite", json=huge_payload).json()

    def lines_for(resp, loan):
        m = resp["metadata"]
        out = [
            (f"$ curl -X POST localhost:8001/underwrite  # loan={loan:,}", INK_DARK_SEC, False),
            ("{", INK_DARK, False),
            (f'  "decision": "{resp["decision"]}",', GOOD if resp["decision"] == "approved" else CRITICAL, True),
            (f'  "probability_of_default": {resp["score"]["probability_of_default"]:.4f},', INK_DARK, False),
            (f'  "credit_score": {resp["score"]["credit_score"]},', INK_DARK, False),
            (f'  "emi_to_income_ratio": {m["emi_to_income_ratio"]:.2f},', INK_DARK, False),
        ]
        if resp.get("adverse_action"):
            aa = resp["adverse_action"]
            out += [
                (f'  "ecoa_reason_codes": {aa["ecoa_reason_codes"]},', INK_DARK, False),
                (f'  "rbi_reason_codes": {aa["rbi_reason_codes"]},', INK_DARK, False),
            ]
            for chunk in textwrap.wrap(
                    f'"primary_reason": "{aa["primary_reason"]}"', 78):
                out.append((f"  {chunk}", INK_DARK_SEC, False))
        else:
            out.append(('  "adverse_action": null,', INK_DARK, False))
        out.append(("}", INK_DARK, False))
        return out

    _terminal_card(lines_for(ok, 10000), "api_approved.png",
                   "Glassbox Underwriter — approved application")
    _terminal_card(lines_for(denied, 5000000), "api_denied.png",
                   "Glassbox Underwriter — denied by affordability gate (reason 41)")


def main():
    chart_architecture()
    chart_persona_decisions()
    chart_fairness()
    have_model = (MODELS_DIR / "xgboost_model.joblib").exists()
    have_data = DATA_PATH.exists()
    for name, fn, needed in [
        ("roc_curve.png", chart_roc, have_model and have_data),
        ("shap_explanations.png", chart_shap, have_model and have_data),
    ]:
        if needed:
            try:
                fn()
            except Exception as exc:  # stale artifacts etc. — core charts still ship
                print(f"[SKIP] {name}: {exc}")
        else:
            print(f"[SKIP] {name}: trained model / synthetic data not found")
    if have_model:
        try:
            chart_api_cards()
        except Exception as exc:
            print(f"[SKIP] api cards: {exc}")
    else:
        print("[SKIP] api cards: trained model not found")


if __name__ == "__main__":
    main()
