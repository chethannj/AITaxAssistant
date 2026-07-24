"""
tax_advisor.py — AI Tax Assistant (Groq edition)
Analyzes Indian salary income, identifies missed deductions,
calculates tax liability, and generates a tax-saving action plan.

Model: llama-3.3-70b-versatile via Groq (free, fast)
Tax Year: FY 2024-25 / AY 2025-26
Regime: Both Old and New Tax Regime supported

NO personal data is processed — only rupee amounts.
No PAN, no name, no employer details ever sent to any API.
"""

from groq import Groq
from dotenv import load_dotenv
import json, os

load_dotenv()

client     = Groq(api_key=os.getenv("GROQ_API_KEY"))
GROQ_MODEL = "llama-3.3-70b-versatile"

# ── Tax slabs FY 2024-25 ───────────────────────────────────────

# Old Regime slabs
OLD_REGIME_SLABS = [
    (250000,  0.00),   # Up to 2.5L — Nil
    (500000,  0.05),   # 2.5L to 5L — 5%
    (1000000, 0.20),   # 5L to 10L — 20%
    (float('inf'), 0.30),  # Above 10L — 30%
]

# New Regime slabs (post Budget 2024)
NEW_REGIME_SLABS = [
    (300000,  0.00),   # Up to 3L — Nil
    (600000,  0.05),   # 3L to 6L — 5%
    (900000,  0.10),   # 6L to 9L — 10%
    (1200000, 0.15),   # 9L to 12L — 15%
    (1500000, 0.20),   # 12L to 15L — 20%
    (float('inf'), 0.30),  # Above 15L — 30%
]

# Standard deduction
STANDARD_DEDUCTION_OLD = 50000
STANDARD_DEDUCTION_NEW = 75000  # Increased in Budget 2024

# Section 80C limit
SECTION_80C_LIMIT = 150000

# NPS additional deduction
SECTION_80CCD_1B_LIMIT = 50000

# HRA exemption cities
METRO_CITIES = ["Mumbai", "Delhi", "Kolkata", "Chennai"]


# ── Instant tax calculations (no API) ─────────────────────────
def calculate_hra_exemption(
    basic_salary: float,
    hra_received: float,
    rent_paid: float,
    city: str,
) -> float:
    """
    Calculate HRA exemption under Section 10(13A).
    Exempt = minimum of:
    1. Actual HRA received
    2. Rent paid - 10% of basic salary
    3. 50% of basic (metro) or 40% of basic (non-metro)
    """
    if rent_paid == 0 or hra_received == 0:
        return 0.0

    city_pct = 0.50 if city in METRO_CITIES else 0.40

    option1 = hra_received
    option2 = rent_paid - (0.10 * basic_salary)
    option3 = city_pct * basic_salary

    exemption = min(option1, max(0, option2), option3)
    return max(0, exemption)


def calculate_80c_deduction(investments: dict) -> dict:
    """
    Calculate total 80C deductions.
    Covers: ELSS, PPF, EPF, LIC, NSC, ULIP, tuition fees, home loan principal.
    """
    components = {
        "epf_contribution":    investments.get("epf_contribution", 0),
        "ppf_contribution":    investments.get("ppf_contribution", 0),
        "elss_investment":     investments.get("elss_investment", 0),
        "lic_premium":         investments.get("lic_premium", 0),
        "nsc_investment":      investments.get("nsc_investment", 0),
        "tuition_fees":        investments.get("tuition_fees", 0),
        "home_loan_principal": investments.get("home_loan_principal", 0),
        "other_80c":           investments.get("other_80c", 0),
    }
    total = sum(components.values())
    allowed = min(total, SECTION_80C_LIMIT)
    unused  = max(0, SECTION_80C_LIMIT - total)

    return {
        "components":   components,
        "total_claimed": round(total),
        "allowed":       round(allowed),
        "unused_limit":  round(unused),
        "maxed_out":     total >= SECTION_80C_LIMIT,
    }


def calculate_tax(
    taxable_income: float,
    regime: str = "old",
    age: int = 30,
) -> dict:
    """
    Calculate income tax under old or new regime.
    Includes surcharge, health & education cess (4%).
    Applies Section 87A rebate where eligible.
    """
    slabs = OLD_REGIME_SLABS if regime == "old" else NEW_REGIME_SLABS
    income = max(0, taxable_income)

    tax = 0.0
    prev_limit = 0

    for limit, rate in slabs:
        if income <= prev_limit:
            break
        taxable_in_slab = min(income, limit) - prev_limit
        tax += taxable_in_slab * rate
        prev_limit = limit

    # Section 87A rebate
    # Old regime: rebate up to ₹12,500 if income ≤ 5L
    # New regime: rebate up to ₹25,000 if income ≤ 7L
    rebate = 0
    if regime == "old" and income <= 500000:
        rebate = min(tax, 12500)
    elif regime == "new" and income <= 700000:
        rebate = min(tax, 25000)

    tax_after_rebate = max(0, tax - rebate)

    # Surcharge
    surcharge = 0
    if income > 5000000:
        surcharge = tax_after_rebate * 0.10
    if income > 10000000:
        surcharge = tax_after_rebate * 0.15
    if income > 20000000:
        surcharge = tax_after_rebate * 0.25
    if income > 50000000:
        surcharge = tax_after_rebate * 0.37

    # Health & Education Cess (4%)
    cess = (tax_after_rebate + surcharge) * 0.04

    total_tax = tax_after_rebate + surcharge + cess

    return {
        "gross_tax":      round(tax),
        "rebate_87a":     round(rebate),
        "tax_after_rebate": round(tax_after_rebate),
        "surcharge":      round(surcharge),
        "cess":           round(cess),
        "total_tax":      round(total_tax),
        "effective_rate": round(total_tax / income * 100, 2) if income > 0 else 0,
        "monthly_tds":    round(total_tax / 12),
    }


def calculate_full_snapshot(profile: dict) -> dict:
    """
    Complete instant tax snapshot — no API.
    Computes tax under both regimes and identifies savings.

    Args:
        profile: Complete user financial profile

    Returns:
        Full tax analysis with both regimes, deductions, and savings
    """
    # Income components
    basic_salary       = profile.get("basic_salary", 0)
    hra_received       = profile.get("hra_received", 0)
    special_allowance  = profile.get("special_allowance", 0)
    lta_received       = profile.get("lta_received", 0)
    other_allowances   = profile.get("other_allowances", 0)
    bonus              = profile.get("bonus", 0)
    other_income       = profile.get("other_income", 0)  # FD interest, freelance, etc.

    gross_salary = (
        basic_salary + hra_received + special_allowance +
        lta_received + other_allowances + bonus
    )
    gross_total_income = gross_salary + other_income

    # Deductions — Old Regime
    city             = profile.get("city", "Other")
    rent_paid        = profile.get("rent_paid_monthly", 0) * 12
    hra_exemption    = calculate_hra_exemption(basic_salary, hra_received, rent_paid, city)

    # LTA exemption (simplified — 2 journeys in 4-year block)
    lta_exemption = min(lta_received, profile.get("lta_claimed", 0))

    # 80C
    investments = profile.get("investments", {})
    deduction_80c = calculate_80c_deduction(investments)

    # 80D — Health insurance
    health_premium_self    = profile.get("health_premium_self", 0)
    health_premium_parents = profile.get("health_premium_parents", 0)
    parents_senior         = profile.get("parents_senior_citizen", False)

    limit_self    = 25000
    limit_parents = 50000 if parents_senior else 25000
    deduction_80d = min(health_premium_self, limit_self) + min(health_premium_parents, limit_parents)

    # 80CCD(1B) — NPS additional
    nps_additional    = profile.get("nps_additional", 0)
    deduction_80ccd   = min(nps_additional, SECTION_80CCD_1B_LIMIT)

    # 80E — Education loan interest
    edu_loan_interest = profile.get("education_loan_interest", 0)

    # 24(b) — Home loan interest
    home_loan_interest = profile.get("home_loan_interest", 0)
    deduction_24b      = min(home_loan_interest, 200000)  # ₹2L limit for self-occupied

    # Total deductions — old regime
    total_deductions_old = (
        STANDARD_DEDUCTION_OLD +
        hra_exemption +
        lta_exemption +
        deduction_80c["allowed"] +
        deduction_80d +
        deduction_80ccd +
        edu_loan_interest +
        deduction_24b
    )

    # Taxable income — old regime
    taxable_old = max(0, gross_total_income - total_deductions_old)

    # New regime — very limited deductions
    total_deductions_new = STANDARD_DEDUCTION_NEW
    taxable_new = max(0, gross_total_income - total_deductions_new)

    # Tax calculations
    age  = profile.get("age", 30)
    tax_old = calculate_tax(taxable_old, "old", age)
    tax_new = calculate_tax(taxable_new, "new", age)

    # TDS already deducted
    tds_deducted = profile.get("tds_deducted", 0)

    # Refund / additional tax
    refund_old = tds_deducted - tax_old["total_tax"]
    refund_new = tds_deducted - tax_new["total_tax"]

    # Regime recommendation
    better_regime = "old" if tax_old["total_tax"] < tax_new["total_tax"] else "new"
    tax_saving_by_regime = abs(tax_old["total_tax"] - tax_new["total_tax"])

    # Unused deduction opportunities
    unused_80c     = deduction_80c["unused_limit"]
    unused_80d     = max(0, limit_self - health_premium_self)
    unused_80ccd   = max(0, SECTION_80CCD_1B_LIMIT - nps_additional)
    potential_savings_if_optimized = calculate_tax(
        max(0, taxable_old - unused_80c - unused_80d - unused_80ccd),
        "old", age
    )["total_tax"]
    max_additional_savings = tax_old["total_tax"] - potential_savings_if_optimized

    return {
        # Income
        "gross_salary":         round(gross_salary),
        "gross_total_income":   round(gross_total_income),

        # Deductions breakdown — old regime
        "deductions": {
            "standard_deduction":  STANDARD_DEDUCTION_OLD,
            "hra_exemption":       round(hra_exemption),
            "lta_exemption":       round(lta_exemption),
            "section_80c":         deduction_80c,
            "section_80d":         round(deduction_80d),
            "section_80ccd_1b":    round(deduction_80ccd),
            "education_loan_80e":  round(edu_loan_interest),
            "home_loan_24b":       round(deduction_24b),
            "total_old_regime":    round(total_deductions_old),
            "total_new_regime":    STANDARD_DEDUCTION_NEW,
        },

        # Taxable income
        "taxable_income_old":   round(taxable_old),
        "taxable_income_new":   round(taxable_new),

        # Tax liability
        "tax_old_regime":       tax_old,
        "tax_new_regime":       tax_new,

        # TDS & refund
        "tds_deducted":         round(tds_deducted),
        "refund_old_regime":    round(refund_old),
        "refund_new_regime":    round(refund_new),

        # Recommendation
        "better_regime":        better_regime,
        "tax_saving_by_regime": round(tax_saving_by_regime),

        # Savings opportunities
        "unused_80c":           round(unused_80c),
        "unused_80d":           round(unused_80d),
        "unused_80ccd":         round(unused_80ccd),
        "max_additional_savings": round(max_additional_savings),
    }


# ── AI Analysis ────────────────────────────────────────────────
TAX_SYSTEM_PROMPT = """You are a senior Chartered Accountant with 20 years of experience
in Indian personal income tax. You specialize in maximizing deductions for salaried
professionals under the Income Tax Act 1961.

You have deep knowledge of:
- All sections relevant to salaried employees (10, 16, 24, 80C through 80U)
- FY 2024-25 / AY 2025-26 rules and Budget 2024 changes
- Old vs New Tax Regime comparison
- HRA exemption calculation and documentation requirements
- NPS, ELSS, PPF, and other tax-saving instruments
- Form 16, Form 26AS, AIS reconciliation

You are direct, specific, and cite exact section numbers.
You never give generic advice — every suggestion is in rupees.

Return ONLY valid JSON — no markdown, no extra text.

JSON structure:
{
  "assessment": "2-3 sentence honest assessment of this person's tax situation",
  "regime_recommendation": {
    "recommended": "old or new",
    "reason": "Specific reason with rupee amounts",
    "saving_if_switched": 0
  },
  "missed_deductions": [
    {
      "section":       "Section number e.g. 80D",
      "name":          "Health Insurance Premium",
      "current_claimed": 0,
      "max_allowed":   25000,
      "gap":           25000,
      "tax_saving":    0,
      "action":        "Exactly what to do — which instrument, where to buy",
      "deadline":      "When to act by",
      "priority":      "high|medium|low"
    }
  ],
  "action_plan": [
    {
      "month":   "April 2025",
      "action":  "Specific action to take",
      "saving":  0,
      "section": "80C"
    }
  ],
  "next_year_plan": {
    "target_tax": 0,
    "vs_current":  0,
    "saving":      0,
    "steps": ["Specific step with rupee amount"]
  },
  "documents_to_collect": [
    "Specific document needed for deduction claim"
  ],
  "common_mistakes_to_avoid": [
    "Specific mistake relevant to this profile"
  ],
  "total_missed_savings": 0
}"""


def generate_tax_analysis(profile: dict, snapshot: dict) -> dict:
    """
    Generate complete AI tax analysis using Groq.
    Only sends rupee amounts — no PII, no personal identifiers.
    """
    d = snapshot["deductions"]
    to = snapshot["tax_old_regime"]
    tn = snapshot["tax_new_regime"]

    prompt = f"""Analyze the tax situation for this Indian salaried professional
and identify every missed deduction opportunity.

NOTE: Only financial figures provided — no personal identifiers.

INCOME (FY 2024-25):
Basic Salary:        ₹{profile.get('basic_salary', 0):,.0f}
HRA Received:        ₹{profile.get('hra_received', 0):,.0f}
Special Allowance:   ₹{profile.get('special_allowance', 0):,.0f}
LTA Received:        ₹{profile.get('lta_received', 0):,.0f}
Bonus:               ₹{profile.get('bonus', 0):,.0f}
Other Income:        ₹{profile.get('other_income', 0):,.0f}
Gross Total Income:  ₹{snapshot['gross_total_income']:,.0f}

CURRENT DEDUCTIONS CLAIMED:
Standard Deduction:  ₹{d['standard_deduction']:,.0f}
HRA Exemption:       ₹{d['hra_exemption']:,.0f}
Section 80C Total:   ₹{d['section_80c']['allowed']:,.0f}
  - EPF:             ₹{d['section_80c']['components'].get('epf_contribution', 0):,.0f}
  - PPF:             ₹{d['section_80c']['components'].get('ppf_contribution', 0):,.0f}
  - ELSS:            ₹{d['section_80c']['components'].get('elss_investment', 0):,.0f}
  - LIC Premium:     ₹{d['section_80c']['components'].get('lic_premium', 0):,.0f}
Section 80D:         ₹{d['section_80d']:,.0f}
Section 80CCD(1B):   ₹{d['section_80ccd_1b']:,.0f}
Education Loan 80E:  ₹{d['education_loan_80e']:,.0f}
Home Loan 24(b):     ₹{d['home_loan_24b']:,.0f}
Total Deductions:    ₹{d['total_old_regime']:,.0f}

TAX CALCULATION:
Old Regime — Taxable: ₹{snapshot['taxable_income_old']:,.0f} | Tax: ₹{to['total_tax']:,.0f}
New Regime — Taxable: ₹{snapshot['taxable_income_new']:,.0f} | Tax: ₹{tn['total_tax']:,.0f}
TDS Deducted:         ₹{snapshot['tds_deducted']:,.0f}
Refund (Old):         ₹{snapshot['refund_old_regime']:,.0f}
Refund (New):         ₹{snapshot['refund_new_regime']:,.0f}

SAVINGS OPPORTUNITIES IDENTIFIED:
Unused 80C limit:    ₹{snapshot['unused_80c']:,.0f}
Unused 80D limit:    ₹{snapshot['unused_80d']:,.0f}
Unused 80CCD(1B):    ₹{snapshot['unused_80ccd']:,.0f}
Max additional savings if fully optimized: ₹{snapshot['max_additional_savings']:,.0f}

PROFILE DETAILS:
Age:                 {profile.get('age', 30)} years
City:                {profile.get('city', 'Bangalore')}
Rent Paid/month:     ₹{profile.get('rent_paid_monthly', 0):,.0f}
Parents Senior Citizen: {profile.get('parents_senior_citizen', False)}
Has Home Loan:       {profile.get('home_loan_interest', 0) > 0}
Has Education Loan:  {profile.get('education_loan_interest', 0) > 0}

Identify every section where deductions are being missed.
Give exact rupee amounts for each saving.
Be specific about instruments — not just "invest in 80C" but "invest ₹X in ELSS via Mirae Asset or Parag Parikh."
Return the complete JSON."""

    response = client.chat.completions.create(
        model=GROQ_MODEL,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": TAX_SYSTEM_PROMPT},
            {"role": "user",   "content": prompt},
        ],
        temperature=0.2,
        max_tokens=3000,
    )
    result = json.loads(response.choices[0].message.content)

    result.setdefault("assessment",               "")
    result.setdefault("regime_recommendation",    {})
    result.setdefault("missed_deductions",        [])
    result.setdefault("action_plan",              [])
    result.setdefault("next_year_plan",           {})
    result.setdefault("documents_to_collect",     [])
    result.setdefault("common_mistakes_to_avoid", [])
    result.setdefault("total_missed_savings",     0)
    return result


def generate_new_financial_year_plan(
    gross_income: float,
    age: int,
    city: str,
    tax_paid_this_year: float,
) -> dict:
    """
    Generate a month-by-month tax saving plan for the next financial year.
    """
    prompt = f"""Create a month-by-month tax saving investment plan
for the next financial year (FY 2025-26) for:

Gross Income:    ₹{gross_income:,.0f}
Age:             {age} years
City:            {city}
Tax Paid FY24-25: ₹{tax_paid_this_year:,.0f}

Goal: Minimize tax liability through systematic investments.

Return ONLY valid JSON:
{{
  "total_tax_target": 0,
  "total_savings_vs_current": 0,
  "monthly_plan": [
    {{
      "month": "April 2025",
      "action": "Specific investment or declaration",
      "amount": 0,
      "section": "80C / 80D etc.",
      "instrument": "Specific fund / product name",
      "cumulative_tax_saved": 0
    }}
  ],
  "year_end_checklist": ["Action to take before March 31"],
  "pro_tip": "One advanced tip most people miss"
}}"""

    response = client.chat.completions.create(
        model=GROQ_MODEL,
        response_format={"type": "json_object"},
        messages=[{"role": "user", "content": prompt}],
        temperature=0.25,
        max_tokens=2000,
    )
    return json.loads(response.choices[0].message.content)
