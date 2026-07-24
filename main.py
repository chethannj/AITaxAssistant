"""
main.py — FastAPI backend for AI Tax Assistant.
Run: python -m uvicorn main:app --reload

Privacy: No PII is collected or processed.
Only salary amounts and investment figures are handled.
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional

from tax_advisor import (
    calculate_full_snapshot,
    generate_tax_analysis,
    generate_new_financial_year_plan,
    GROQ_MODEL,
    SECTION_80C_LIMIT,
    SECTION_80CCD_1B_LIMIT,
    METRO_CITIES,
)

app = FastAPI(
    title="AI Tax Assistant",
    description="Free Indian income tax analyzer — no PII collected",
    version="1.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request models ─────────────────────────────────────────────
class TaxProfile(BaseModel):
    # Personal (no PII — just age and city for calculation)
    age:  int = Field(30, ge=18, le=70)
    city: str = "Bangalore"

    # Salary components (annual)
    basic_salary:      float = Field(0, ge=0)
    hra_received:      float = Field(0, ge=0)
    special_allowance: float = Field(0, ge=0)
    lta_received:      float = Field(0, ge=0)
    other_allowances:  float = Field(0, ge=0)
    bonus:             float = Field(0, ge=0)
    other_income:      float = Field(0, ge=0)

    # HRA
    rent_paid_monthly: float = Field(0, ge=0)

    # LTA
    lta_claimed: float = Field(0, ge=0)

    # Investments — Section 80C
    epf_contribution:    float = Field(0, ge=0)
    ppf_contribution:    float = Field(0, ge=0)
    elss_investment:     float = Field(0, ge=0)
    lic_premium:         float = Field(0, ge=0)
    nsc_investment:      float = Field(0, ge=0)
    tuition_fees:        float = Field(0, ge=0)
    home_loan_principal: float = Field(0, ge=0)
    other_80c:           float = Field(0, ge=0)

    # Section 80D
    health_premium_self:    float = Field(0, ge=0)
    health_premium_parents: float = Field(0, ge=0)
    parents_senior_citizen: bool  = False

    # Section 80CCD(1B) — NPS additional
    nps_additional: float = Field(0, ge=0)

    # Section 80E — Education loan
    education_loan_interest: float = Field(0, ge=0)

    # Section 24(b) — Home loan interest
    home_loan_interest: float = Field(0, ge=0)

    # TDS
    tds_deducted: float = Field(0, ge=0)


class NextYearRequest(BaseModel):
    gross_income:       float
    age:                int   = 30
    city:               str   = "Bangalore"
    tax_paid_this_year: float = 0


# ── Helpers ────────────────────────────────────────────────────
def profile_to_dict(profile: TaxProfile) -> dict:
    """Convert Pydantic model to dict with nested investments."""
    d = profile.model_dump()
    d["investments"] = {
        "epf_contribution":    d.pop("epf_contribution"),
        "ppf_contribution":    d.pop("ppf_contribution"),
        "elss_investment":     d.pop("elss_investment"),
        "lic_premium":         d.pop("lic_premium"),
        "nsc_investment":      d.pop("nsc_investment"),
        "tuition_fees":        d.pop("tuition_fees"),
        "home_loan_principal": d.pop("home_loan_principal"),
        "other_80c":           d.pop("other_80c"),
    }
    return d


# ── Endpoints ──────────────────────────────────────────────────
@app.get("/")
def root():
    return {
        "status":  "ok",
        "model":   GROQ_MODEL,
        "message": "AI Tax Assistant is running — no PII collected",
    }


@app.get("/config")
def config():
    return {
        "tax_year":            "FY 2024-25 / AY 2025-26",
        "model":               GROQ_MODEL,
        "section_80c_limit":   SECTION_80C_LIMIT,
        "section_80ccd_limit": SECTION_80CCD_1B_LIMIT,
        "metro_cities":        METRO_CITIES,
    }


@app.post("/snapshot")
def snapshot(profile: TaxProfile):
    """
    Instant tax snapshot — no AI, runs in milliseconds.
    Returns tax under both regimes, deductions, and refund/due.
    """
    try:
        pd   = profile_to_dict(profile)
        snap = calculate_full_snapshot(pd)
        return {"success": True, "snapshot": snap}
    except Exception as e:
        raise HTTPException(500, f"Snapshot failed: {e}")


@app.post("/full-analysis")
def full_analysis(profile: TaxProfile):
    """
    Complete AI tax analysis — missed deductions, regime recommendation,
    action plan, and next year strategy.
    """
    try:
        pd   = profile_to_dict(profile)
        snap = calculate_full_snapshot(pd)
        analysis = generate_tax_analysis(pd, snap)
        return {
            "success":  True,
            "model":    GROQ_MODEL,
            "snapshot": snap,
            "analysis": analysis,
        }
    except Exception as e:
        raise HTTPException(500, f"Analysis failed: {e}")


@app.post("/next-year-plan")
def next_year_plan(req: NextYearRequest):
    """Generate a month-by-month tax saving plan for FY 2025-26."""
    try:
        result = generate_new_financial_year_plan(
            gross_income       = req.gross_income,
            age                = req.age,
            city               = req.city,
            tax_paid_this_year = req.tax_paid_this_year,
        )
        return {"success": True, **result}
    except Exception as e:
        raise HTTPException(500, f"Plan generation failed: {e}")
