"""
NLP transaction narrator classifier.

Trains a TF-IDF + Logistic Regression model on messy bank-statement
strings to map merchant descriptors to normalized categories.

Design principles
-----------------
- Raw bank strings are notoriously messy: inconsistent casing, abbreviations,
  embedded store numbers, truncated text from field-width limits.
- The classifier must be robust to these variations. We normalize
  descriptions by upper-casing, stripping punctuation, removing
  common bank-processor prefixes, and extracting TF-IDF word n-gram
  features (1-2 grams).

The model is trained from keyword seed descriptors (see
``TransactionCategorizer.load_or_train``) and persisted next to the
project's ``models/`` directory for the API to load at startup. If no
trained model is available, MCC lookup and keyword heuristics still
apply.
"""

from __future__ import annotations

import re
import pickle
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from .schemas import TransactionCategory, TransactionNormalized, Direction, TransactionStatus


# ---------------------------------------------------------------------------
# Description normalization
# ---------------------------------------------------------------------------
BANK_PREFIXES = [
    "POS ", "PURCHASE ", "DEBIT ", "ATM ", "ACH ", "CARD ", "EFT ",
    "TRANSFER ", "PAYMENT ", "BILL PAY ", " ONLINE ", " CASH ",
]

def normalize_description(raw: str) -> str:
    """
    Normalize a raw bank descriptor for classification.

    Steps:
      1. Upper-case.
      2. Strip common bank-processor prefixes.
      3. Remove store numbers, alphanumeric noise.
      4. Collapse whitespace.
    """
    text = raw.upper().strip()
    for prefix in BANK_PREFIXES:
        if text.startswith(prefix):
            text = text[len(prefix):].strip()
    # Remove punctuation except spaces and dots already handled
    text = re.sub(r"[^A-Z0-9 ]", " ", text)
    # Remove standalone numbers (store IDs, terminal codes)
    text = re.sub(r"\b\d+[A-Z]?\b", "", text)
    # Collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ---------------------------------------------------------------------------
# Rule-based MCC heuristics (fallback when TF-IDF model unavailable)
# ---------------------------------------------------------------------------
MCC_TO_CATEGORY: dict[int, TransactionCategory] = {
    # Income / payroll
    1711: TransactionCategory.SALARY,
    1722: TransactionCategory.SALARY,
    1733: TransactionCategory.SALARY,
    5200: TransactionCategory.INCOME,
    5541: TransactionCategory.INCOME,
    5811: TransactionCategory.INCOME,
    8999: TransactionCategory.INCOME,
    # Expenses
    5411: TransactionCategory.GROCERIES,
    5499: TransactionCategory.GROCERIES,
    5812: TransactionCategory.DINING,
    5813: TransactionCategory.DINING,
    1011: TransactionCategory.UTILITIES,
    1022: TransactionCategory.UTILITIES,
    1031: TransactionCategory.UTILITIES,
    4111: TransactionCategory.TRANSPORT,
    4121: TransactionCategory.TRANSPORT,
    4131: TransactionCategory.TRANSPORT,
    8011: TransactionCategory.HEALTH,
    8021: TransactionCategory.HEALTH,
    8049: TransactionCategory.HEALTH,
    5912: TransactionCategory.SHOPPING,
    5942: TransactionCategory.SHOPPING,
    5999: TransactionCategory.SHOPPING,
    7011: TransactionCategory.RENT,
    7022: TransactionCategory.RENT,
    7832: TransactionCategory.ENTERTAINMENT,
    7841: TransactionCategory.ENTERTAINMENT,
    # Risk categories
    1221: TransactionCategory.GAMBLING,
    7995: TransactionCategory.GAMBLING,
    7996: TransactionCategory.GAMBLING,
    7999: TransactionCategory.GAMBLING,
    6514: TransactionCategory.CASH_ADVANCE,
}

RISK_MCC_SET = {7995, 7996, 7999, 1221, 6514}

KEYWORD_MAP = {
    TransactionCategory.GAMBLING: ["CASINO", "GAMBLING", "BETTING", "GAMING", "LOTTERY", "SLOT"],
    TransactionCategory.GROCERIES: ["GROCERY", "SUPERMARKET", "FOOD MART", "GROCERIES"],
    TransactionCategory.DINING: ["RESTAURANT", "DINER", "EATERY", "TAVERN", "BAR", "GRILL"],
    TransactionCategory.UTILITIES: ["ELECTRIC", "POWER UTILITY", "GAS COMPANY", "WATER DEPT"],
    TransactionCategory.TRANSPORT: ["GAS STATION", "PARKING", "METRO", "TRANSIT", "SHELL", "EXXON"],
    TransactionCategory.HEALTH: ["DR.", "MD", "CLINIC", "DENTAL", "HEALTH CENTER", "DOCTOR"],
    TransactionCategory.SHOPPING: ["CLOTHING", "SPORTS AUTHORITY", "DEPARTMENT STORE", "MALL"],
    TransactionCategory.RENT: ["RENT", "HOUSING PAYMENT", "APARTMENT"],
    TransactionCategory.ENTERTAINMENT: ["CINEMA", "MOVIE", "CLUB", "THEATER"],
    TransactionCategory.SALARY: ["PAYROLL", "SALARY", "WAGES", "EMPLOYER"],
    TransactionCategory.INCOME: ["DIRECT DEPOSIT", "TRANSFER IN", "ACH CREDIT"],
}


# ---------------------------------------------------------------------------
# Classifier (TF-IDF + Logistic Regression)
# ---------------------------------------------------------------------------
@dataclass
class CategorizerConfig:
    vocabulary: dict[str, str]  # text-token → category mapping for seeding
    # Anchored to the project root (not the process CWD) so launching the
    # API from any directory loads/saves the same categorizer. ``None``
    # resolves to ``<project_root>/models/categorizer.pkl``.
    model_path: Optional[Path] = None
    ngram_range: tuple[int, int] = (1, 2)
    max_features: int = 5000

    def resolved_model_path(self) -> Path:
        if self.model_path is not None:
            return self.model_path
        return Path(__file__).resolve().parent.parent / "models" / "categorizer.pkl"


class TransactionCategorizer:
    """
    TF-IDF + Logistic Regression narrator classifier.

    Usage
    -----
    >>> cat = TransactionCategorizer()
    >>> cat.load_or_train()
    >>> result = cat.categorize("POS PURCHASE SHELL GAS #482")
    """

    def __init__(self, config: Optional[CategorizerConfig] = None):
        self.config = config or CategorizerConfig(vocabulary={})
        self.pipeline: Optional[Pipeline] = None
        self._trained = False

    # ── training ───────────────────────────────────────────────────────────
    def load_or_train(self) -> None:
        """
        Load a pre-trained categorizer if available; otherwise train one
        from seed descriptors in the config vocabulary.
        """
        model_path = self.config.resolved_model_path()
        if model_path.exists():
            try:
                with open(model_path, "rb") as f:
                    self.pipeline = pickle.load(f)
                self._trained = True
                return
            except Exception:
                pass

        # Train from scratch using vocabulary entries
        if not self.config.vocabulary:
            # Build a minimal seed set from KEYWORD_MAP
            vocab = {}
            for cat_str, keywords in KEYWORD_MAP.items():
                for kw in keywords:
                    vocab[normalize_description(kw)] = cat_str
            self.config.vocabulary = vocab

        X, y = [], []
        for text, label in self.config.vocabulary.items():
            X.append(text)
            # Store plain string values: numpy mangles str-Enum labels
            y.append(label.value if isinstance(label, TransactionCategory) else str(label))

        if len(set(y)) < 2:
            raise ValueError("Need at least two distinct categories to train")

        vectorizer = TfidfVectorizer(ngram_range=self.config.ngram_range, max_features=self.config.max_features)
        clf = LogisticRegression(max_iter=1000, C=10.0, solver="lbfgs")
        pipe = Pipeline([("tfidf", vectorizer), ("clf", clf)])
        pipe.fit(X, y)
        self.pipeline = pipe
        self._trained = True

        # Persist best-effort: a read-only filesystem must not crash
        # startup when we already hold a trained in-memory pipeline.
        try:
            model_path.parent.mkdir(parents=True, exist_ok=True)
            with open(model_path, "wb") as f:
                pickle.dump(pipe, f)
        except OSError:
            pass

    # ── inference ──────────────────────────────────────────────────────────
    def categorize(self, raw_description: str, mcc: Optional[int] = None) -> TransactionCategory:
        """
        Classify a single bank descriptor into a normalized category.

        Priority:
          1. If MCC is present and maps to a known category, use it.
          2. Keyword heuristic fallback (fast, explainable).
          3. TF-IDF model prediction.
        """
        # 1. MCC lookup
        if mcc is not None and mcc in MCC_TO_CATEGORY:
            return MCC_TO_CATEGORY[mcc]

        normalized = normalize_description(raw_description)

        # 2. Keyword match on word boundaries (highest priority for
        # gambling risk detection). Boundaries prevent false positives
        # like "BAR" inside "BARBER" or "RENT" inside "CURRENT".
        for cat, keywords in KEYWORD_MAP.items():
            if any(re.search(r"\b" + re.escape(kw) + r"\b", normalized) for kw in keywords):
                return cat

        # 3. ML model
        if self.pipeline is not None:
            pred = self.pipeline.predict([normalized])[0]
            try:
                return TransactionCategory(pred)
            except ValueError:
                return TransactionCategory.OTHER

        return TransactionCategory.OTHER

    def categorize_batch(self, transactions: list[TransactionNormalized]) -> list[TransactionNormalized]:
        """Batch-categorize pre-normalized transactions."""
        for txn in transactions:
            txn.category = self.categorize(txn.description, txn.mcc)
            txn.clean_description = normalize_description(txn.description)
            txn.is_risk_mcc = txn.mcc in RISK_MCC_SET if txn.mcc else False
            if txn.category == TransactionCategory.GAMBLING:
                txn.is_risk_mcc = True
        return transactions


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------
def parse_transaction_date(raw_date: str) -> datetime.date:
    """
    Parse a messily-formatted bank date string.

    Slash dates are tried DD/MM before MM/DD: ``05/06/2026`` is read
    day-first (the INR/AA convention, and this engine's default), while
    ``06/15/2026`` can only be MM/DD and falls through correctly.
    Raises ValueError if no format matches.
    """
    for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y", "%d-%m-%Y", "%Y/%m/%d"):
        try:
            return datetime.strptime(raw_date, fmt).date()
        except ValueError:
            continue
    raise ValueError(f"Unrecognized date format: {raw_date}")


def normalize_transactions(
    raw_transactions: list[dict],
    categorizer: TransactionCategorizer,
) -> list[TransactionNormalized]:
    """
    Convert raw aggregator dicts (or Transaction objects) into
    normalized records with parsed dates and categorized descriptions.
    """
    normalized = []
    for raw in raw_transactions:
        if isinstance(raw, dict):
            txn = raw
        else:
            # Pydantic model — use .model_dump()
            txn = raw.model_dump()

        tx_date = txn.get("transaction_date") or parse_transaction_date(txn["raw_date"])
        clean = normalize_description(txn["description"])
        mcc = txn.get("mcc")

        # Determine category
        category = categorizer.categorize(txn["description"], mcc)
        is_risk = (mcc in RISK_MCC_SET) if mcc else False
        if category == TransactionCategory.GAMBLING:
            is_risk = True

        normalized.append(
            TransactionNormalized(
                transaction_id=txn["transaction_id"],
                account_id=txn["account_id"],
                transaction_date=tx_date,
                description=txn["description"],
                clean_description=clean,
                amount=float(txn["amount"]),
                direction=Direction(txn["direction"]),
                status=TransactionStatus(txn.get("status", "posted")),
                category=category,
                mcc=mcc,
                balance_after=txn.get("balance_after"),
                currency=txn.get("currency", "INR"),
                is_risk_mcc=is_risk,
            )
        )

    # Sort oldest-first (aggregators may return in any order)
    normalized.sort(key=lambda t: t.transaction_date)
    return normalized