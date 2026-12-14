#!/usr/bin/env python3
"""
Generate 6 months of realistic bank transaction logs across 4 borrower personas.

Personas:
  1. Stable Salaried (steady income, regular expenses, low risk)
  2. Irregular Freelancer (variable income, sporadic expenses, moderate risk)
  3. Over-indebted (high expenses relative to income, missed payments, high risk)
  4. Gambling-risk (discretionary spending patterns with gambling merchant categories, high risk)
"""

import json
import random
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).parent.parent
OUTPUT_DIR = BASE_DIR / "data"
OUTPUT_FILE = OUTPUT_DIR / "synthetic_transactions.json"

# ── Merchant category codes (MCC) ──────────────────────────────────────────
SALARY_MCCs = [1711, 1722, 1733]  # Payroll, Government, Corporate payroll
INCOME_MCCs = [5200, 5541, 5811, 8999]  # Retail, Auto, Professional services, Misc
EXPENSE_MCCs = {
    "groceries": [5411, 5499],          # Supermarkets, Other food stores
    "dining": [5812, 5813],              # Restaurants, Bars/Taverns
    "utilities": [1011, 1022, 1031],     # Electric, Gas, Water
    "transport": [4111, 4121, 4131],     # Gas stations, Parking, Public transit
    "health": [8011, 8021, 8049],        # Doctor, Dentist, Other health
    "shopping": [5912, 5942, 5999],      # Clothing, Sporting goods, Misc
    "rent": [7011, 7022],                # Rent, Home mortgage
    "entertainment": [7832, 7841],       # Movie theaters, Sports facilities
    "gambling": [1221, 7995, 7996, 7999],
    "cash_advance": [6514],
}
RISK_MCCs = {                          # High-risk or gambling-related
    "gambling": [1221, 7995, 7996, 7999],   # Casinos, Off-track betting, Other gambling
    "cash_advance": [6514],                # Cash advance
}

# ── Borrower personas ───────────────────────────────────────────────────────
PERSONAS = {
    "stable_salaried": {
        "monthly_net_income": (2500, 8000),
        "fixed_expenses_pct": (0.45, 0.55),
        "discretionary_pct": (0.10, 0.20),
        "expense_consistency": 0.95,          # How consistent expense amounts are
        "transaction_density": 3.5,           # avg txns per day
        "spend_frac": 0.70,
        "risk_factors": [],
    },
    "irregular_freelancer": {
        "monthly_net_income": (1500, 6000),
        "fixed_expenses_pct": (0.30, 0.45),
        "discretionary_pct": (0.20, 0.35),
        "expense_consistency": 0.70,
        "transaction_density": 2.0,
        "spend_frac": 0.95,
        "risk_factors": ["income_variability"],
    },
    "over_indebted": {
        "monthly_net_income": (1200, 3500),
        "fixed_expenses_pct": (0.65, 0.80),
        "discretionary_pct": (0.05, 0.15),
        "expense_consistency": 0.90,
        "transaction_density": 5.0,
        "spend_frac": 1.35,
        "risk_factors": ["high_debt_to_income", "consistent_overdraft"],
    },
    "gambling_risk": {
        "monthly_net_income": (1800, 5000),
        "fixed_expenses_pct": (0.40, 0.55),
        "discretionary_pct": (0.15, 0.30),
        "expense_consistency": 0.60,
        "transaction_density": 4.0,
        "spend_frac": 1.05,
        "risk_factors": ["gambling_merchant_activity"],
    },
}


def _rand_float(lo, hi):
    return random.uniform(lo, hi)


def _generate_monthly_transactions(
    persona_key: str,
    month_offset: int,  # 0 = Jul 2026 (oldest), 5 = Dec 2026 (most recent)
    rng: random.Random,
    borrower_id: str = "",
    account_id: str = "",
) -> list[dict]:
    """
    Generate a realistic mix of transactions for one month for one persona.
    Returns a list of transaction dicts sorted oldest-first within the month.
    """
    persona = PERSONAS[persona_key]
    net_monthly = rng.uniform(*persona["monthly_net_income"])
    # Distribute monthly net into daily amounts
    _m = 7 + month_offset
    _next = datetime(2027, 1, 1) if _m == 12 else datetime(2026, _m + 1, 1)
    days_in_month = (_next - datetime(2026, _m, 1)).days
    # Target: total debits ≈ net + fixed + discretionary spend; we'll model net + typical spend
    total_monthly_spend = net_monthly * rng.uniform(0.8, 1.1)

    # Fixed expenses per month
    fixed_pct = rng.uniform(*persona["fixed_expenses_pct"])
    fixed_expenses_month = net_monthly * fixed_pct
    # Discretionary per month
    disc_pct = rng.uniform(*persona["discretionary_pct"])
    discretionary_month = net_monthly * disc_pct

    # Monthly expense count: realistic account activity (~30-75 debits/mo)
    total_txns = max(30, min(75, int(persona["transaction_density"] * days_in_month * rng.uniform(0.7, 1.1))))

    transactions = []

    # Income events: salaried personas get 2 regular payroll credits/month
    # (~net/2 each); freelancers get 3-7 irregular credits summing to ~net.
    if persona_key == "irregular_freelancer":
        n_income = rng.randint(3, 7)
        income_amounts = [round(net_monthly * rng.uniform(0.08, 0.40), 2) for _ in range(n_income)]
        income_mccs = INCOME_MCCs
    else:
        n_income = 2
        income_amounts = [round((net_monthly / 2) * rng.uniform(0.9, 1.1), 2) for _ in range(n_income)]
        income_mccs = SALARY_MCCs
    for amt in income_amounts:
        iday = rng.randrange(days_in_month)
        idate = datetime(2026, 7 + month_offset, iday + 1)
        mcc = rng.choice(income_mccs)
        transactions.append(
            {
                "id": f"{persona_key}_{idate.strftime('%Y%m%d')}_{rng.randint(1000, 9999)}",
                "date": idate.strftime("%Y-%m-%d"),
                "date_raw": idate.strftime("%m/%d/%Y"),
                "description": _transaction_description(mcc, "income", rng),
                "mcc": mcc,
                "amount": amt,
                "balance_after": None,
                "persona": persona_key,
                "borrower_id": borrower_id,
                "account_id": account_id,
                "is_risk_mcc": False,
            }
        )

    day_offsets = [rng.randrange(days_in_month) for _ in range(total_txns)]

    for _ in range(total_txns):
        day = rng.choice(day_offsets)
        day_offsets.remove(day)
        date = datetime(2026, 7 + month_offset, day + 1)

        # All loop transactions are expenses; income events were added above.
        if True:
            # Expense — pick category weighted by persona
            categories = [k for k in EXPENSE_MCCs if k not in ("gambling", "cash_advance")]
            # Weight toward risk-relevant categories for certain personas
            if persona_key == "gambling_risk" and rng.random() < 0.25:
                cat = "gambling"
            else:
                cat = rng.choice(categories)
            mccs = EXPENSE_MCCs[cat]
            mcc = rng.choice(mccs)

            # Determine amount based on category and persona
            if cat == "rent":
                amount = round(rng.uniform(800, 1800), 2)
            elif cat == "utilities":
                amount = round(rng.uniform(80, 200), 2)
            elif cat == "groceries":
                amount = round(rng.uniform(60, 300), 2)
            elif cat == "dining":
                amount = round(rng.uniform(30, 150), 2)
            elif cat == "transport":
                amount = round(rng.uniform(15, 80), 2)
            elif cat == "health":
                amount = round(rng.uniform(50, 400), 2)
            elif cat == "shopping":
                amount = round(rng.uniform(40, 250), 2)
            else:
                amount = round(rng.uniform(20, 100), 2)
            sign = -1  # Expenses are negative (debits)

        # Add gambling risk MCC flag
        is_risk = any(mcc == rm for rm in RISK_MCCs["gambling"]) or any(
            mcc == rc for rc in RISK_MCCs["cash_advance"]
        )

        # Description string (what you'd see on a bank statement)
        desc = _transaction_description(mcc, cat, rng)

        transactions.append(
            {
                "id": f"{persona_key}_{date.strftime('%Y%m%d')}_{rng.randint(1000, 9999)}",
                "date": date.strftime("%Y-%m-%d"),
                "date_raw": date.strftime("%m/%d/%Y"),  # messy bank format
                "description": desc,
                "mcc": mcc,
                "amount": round(sign * amount, 2),
                "balance_after": None,  # filled in later
                "persona": persona_key,
                "borrower_id": borrower_id,
                "account_id": account_id,
                "is_risk_mcc": is_risk,
            }
        )

    # Rescale the month's expenses so total spend = spend_frac * net income.
    # This ties expense_ratio to the persona (stable ~0.7, over-indebted ~1.35)
    # instead of leaving it saturated near the cap for everyone.
    expense_total = -sum(tx["amount"] for tx in transactions if tx["amount"] < 0)
    if expense_total > 0:
        target = net_monthly * persona.get("spend_frac", 0.9) * rng.uniform(0.9, 1.1)
        factor = target / expense_total
        for tx in transactions:
            if tx["amount"] < 0:
                tx["amount"] = round(tx["amount"] * factor, 2)

    # Sort oldest first
    transactions.sort(key=lambda t: t["date"])
    return transactions


def _transaction_description(mcc, cat, rng):
    """Generate a messy, realistic bank-statement description for a given MCC."""
    # Common bank descriptor mappings
    descriptors = {
        5411: ["GROCERY STORE #123", "SUPERMARKET #45", "FOOD MART #7B"],
        5812: ["RESTAURANT XYZ", "BAR & GRILL #8", "EATERY DINER"],
        5813: ["TAVERN PUB", "NIGHTCLUB ENTRY"],
        1011: ["ELECTRIC COMPANY", "POWER UTILITY"],
        1022: ["GAS COMPANY", "NATURAL GAS"],
        1031: ["WATER DEPT"],
        4111: ["SHELL GAS", "EXXON STATION", "MOBILE"],
        4121: ["PARKING GARAGE #3"],
        4131: ["METRO CARD", "TRANSIT AUTHORITY"],
        8011: ["DR. SMITH MD", "COMMUNITY CLINIC"],
        8021: ["DENTAL OFFICE"],
        8049: ["HEALTH CENTER"],
        5912: ["CLOTHING SHOP #2", "MALL STORE"],
        5942: ["SPORTS AUTHORITY"],
        5999: ["DEPARTMENT STORE"],
        7011: ["APARTMENT RENT", "HOUSING PAYMENT"],
        7022: ["MORTGAGE CO"],
        7832: ["CINEMAplex", "MOVIE THEATER"],
        7841: ["HEALTH & RACQUET CLUB"],
        1221: ["CASINO RESORT"],
        7995: ["OFF-TRACK BETTING"],
        7996: ["GAMING CENTER"],
        1711: ["PAYROLL ACME CORP", "PAYROLL #8821"],
        1722: ["DIRECT DEPOSIT PAYROLL"],
        1733: ["SALARY PAYMENT EMPLOYER"],
        5200: ["GENERAL STORE"],
        5541: ["AUTO PARTS"],
        5811: ["BEVERAGE STORE"],
        8999: ["MISCELLANEOUS"],
    }
    lst = descriptors.get(mcc, ["TRANSACTION"])
    return rng.choice(lst)


def generate_synthetic_dataset(
    output_path: Path = OUTPUT_FILE, n_borrowers: int = 200
) -> dict:
    """
    Generate the full synthetic dataset.

    Returns a summary dict with persona counts and dataset stats.
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    all_transactions = []
    rng_seeds = {
        "stable_salaried": 42,
        "irregular_freelancer": 123,
        "over_indebted": 456,
        "gambling_risk": 789,
    }

    for persona_key in PERSONAS:
        rng = random.Random(rng_seeds[persona_key])
        n_persona = n_borrowers // len(PERSONAS)
        # Distribute remainder
        if persona_key == "stable_salaried":
            n_persona += n_borrowers - (n_borrowers // len(PERSONAS)) * len(PERSONAS)

        for borrower_idx in range(n_persona):
            borrower_id = f"{persona_key}_{borrower_idx + 1:04d}"
            account_id = f"acc_{persona_key}_{borrower_idx + 1:04d}"
            # 6 months: Jul 2026 (offset 0) to Dec 2026 (offset 5)
            for mo in range(6):
                txns = _generate_monthly_transactions(
                    persona_key, mo, rng,
                    borrower_id=borrower_id, account_id=account_id,
                )
                # Assign balance_after running balance
                running_balance = rng.uniform(500, 5000)
                for tx in txns:
                    running_balance += tx["amount"]  # amount is signed; adding gives change
                    tx["balance_after"] = round(running_balance, 2)
                all_transactions.extend(txns)

    # Shuffle all together slightly to mix personas per date
    rng.shuffle(all_transactions)

    # Deduplicate by date+description+amount within same persona (simulates duplicate entries)
    seen = set()
    deduped = []
    for tx in all_transactions:
        key = (tx.get("account_id", tx["persona"]), tx["date"], tx["description"], abs(tx["amount"]))
        if key not in seen:
            seen.add(key)
            deduped.append(tx)

    # Write to JSON
    from datetime import timezone as _tz
    data = {"generated_at": datetime.now(_tz.utc).isoformat(), "transactions": deduped}
    with open(output_path, "w") as f:
        json.dump(data, f, indent=2)

    # Compute summary stats
    summary = {
        "total_transactions": len(deduped),
        "personas": {},
        "date_range": (
            min(t["date"] for t in deduped),
            max(t["date"] for t in deduped),
        ),
        "mcc_distribution": {},
        "risk_mcc_count": sum(1 for t in deduped if t["is_risk_mcc"]),
    }

    for key in PERSONAS:
        pk = key
        ptx = [t for t in deduped if t["persona"] == pk]
        summary["personas"][pk] = {
            "count": len(ptx),
            "monthly_income_mean": round(
                np.mean([t["amount"] for t in ptx if t["amount"] > 0]), 2
            ),
            "monthly_outflow_mean": round(
                np.mean([-t["amount"] for t in ptx if t["amount"] < 0]), 2
            ),
        }

    # MCC distribution
    mcc_counts = {}
    for t in deduped:
        mcc_counts[t["mcc"]] = mcc_counts.get(t["mcc"], 0) + 1
    summary["mcc_distribution"] = {
        str(k): v for k, v in sorted(mcc_counts.items(), key=lambda x: -x[1])[:30]
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_DIR / "synthetic_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"[OK] Generated {summary['total_transactions']} transactions across {len(deduped)} borrowers")
    print(f"   Date range: {summary['date_range'][0]} to {summary['date_range'][1]}")
    print(f"   Risk MCCs: {summary['risk_mcc_count']}")
    return summary


if __name__ == "__main__":
    summary = generate_synthetic_dataset()