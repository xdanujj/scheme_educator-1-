"""
Calculator Tool.

Pure, deterministic Python implementations of common financial-literacy
calculations: SIP future value, EMI, retirement corpus, and CAGR. No LLM
involved. Returns structured JSON only.

These are EDUCATIONAL calculators (illustrating how formulas work), not
investment advice or guarantees of real-world returns.
"""

from __future__ import annotations

import re
from typing import Any

from utils.exceptions import CalculatorError
from utils.helpers import safe_float


def calculate_sip(
    monthly_investment: float,
    annual_return_rate_percent: float,
    years: float,
) -> dict[str, Any]:
    """
    Future value of a monthly SIP (Systematic Investment Plan) using the
    standard SIP future-value formula:

        FV = P * [((1 + i)^n - 1) / i] * (1 + i)

    where P = monthly investment, i = monthly rate, n = number of months.
    """
    if monthly_investment <= 0:
        raise CalculatorError("monthly_investment must be greater than 0.")
    if years <= 0:
        raise CalculatorError("years must be greater than 0.")
    if annual_return_rate_percent < 0:
        raise CalculatorError("annual_return_rate_percent cannot be negative.")

    monthly_rate = (annual_return_rate_percent / 100) / 12
    num_months = int(round(years * 12))

    if monthly_rate == 0:
        future_value = monthly_investment * num_months
    else:
        future_value = (
            monthly_investment
            * ((((1 + monthly_rate) ** num_months) - 1) / monthly_rate)
            * (1 + monthly_rate)
        )

    total_invested = monthly_investment * num_months
    estimated_gain = future_value - total_invested

    return {
        "calculator": "sip",
        "inputs": {
            "monthly_investment": monthly_investment,
            "annual_return_rate_percent": annual_return_rate_percent,
            "years": years,
        },
        "total_months": num_months,
        "total_invested": round(total_invested, 2),
        "estimated_future_value": round(future_value, 2),
        "estimated_gain": round(estimated_gain, 2),
        "disclaimer": (
            "This is an illustrative, educational calculation based on a constant "
            "assumed rate of return. Actual mutual fund returns are market-linked, "
            "fluctuate over time, and are not guaranteed."
        ),
    }


def calculate_emi(
    principal: float,
    annual_interest_rate_percent: float,
    tenure_years: float,
) -> dict[str, Any]:
    """
    Equated Monthly Installment using the standard amortization formula:

        EMI = P * r * (1 + r)^n / ((1 + r)^n - 1)

    where P = principal, r = monthly interest rate, n = number of months.
    """
    if principal <= 0:
        raise CalculatorError("principal must be greater than 0.")
    if tenure_years <= 0:
        raise CalculatorError("tenure_years must be greater than 0.")
    if annual_interest_rate_percent < 0:
        raise CalculatorError("annual_interest_rate_percent cannot be negative.")

    monthly_rate = (annual_interest_rate_percent / 100) / 12
    num_months = int(round(tenure_years * 12))

    if monthly_rate == 0:
        emi = principal / num_months
    else:
        emi = (
            principal
            * monthly_rate
            * ((1 + monthly_rate) ** num_months)
            / (((1 + monthly_rate) ** num_months) - 1)
        )

    total_payment = emi * num_months
    total_interest = total_payment - principal

    return {
        "calculator": "emi",
        "inputs": {
            "principal": principal,
            "annual_interest_rate_percent": annual_interest_rate_percent,
            "tenure_years": tenure_years,
        },
        "total_months": num_months,
        "monthly_emi": round(emi, 2),
        "total_payment": round(total_payment, 2),
        "total_interest": round(total_interest, 2),
        "disclaimer": (
            "This is an illustrative, educational calculation. Actual loan EMI may "
            "vary based on the lender's terms, processing fees, and rate type "
            "(fixed vs floating)."
        ),
    }


def calculate_retirement_corpus(
    current_age: int,
    retirement_age: int,
    monthly_expense_today: float,
    expected_inflation_percent: float,
    expected_return_percent: float,
    life_expectancy_age: int = 85,
) -> dict[str, Any]:
    """
    Educational estimate of the retirement corpus needed, in two steps:

    1. Inflate today's monthly expense to the retirement year.
    2. Estimate the lump sum needed at retirement to sustain that inflated
       monthly expense for the post-retirement years, treated as a simple
       real-return annuity approximation.
    """
    if current_age <= 0 or retirement_age <= current_age:
        raise CalculatorError("retirement_age must be greater than current_age.")
    if life_expectancy_age <= retirement_age:
        raise CalculatorError("life_expectancy_age must be greater than retirement_age.")
    if monthly_expense_today <= 0:
        raise CalculatorError("monthly_expense_today must be greater than 0.")
    if expected_inflation_percent < 0 or expected_return_percent < 0:
        raise CalculatorError("Rates cannot be negative.")

    years_to_retirement = retirement_age - current_age
    years_in_retirement = life_expectancy_age - retirement_age

    inflation_rate = expected_inflation_percent / 100
    return_rate = expected_return_percent / 100

    # Step 1: Inflate monthly expense to retirement date.
    expense_at_retirement = monthly_expense_today * ((1 + inflation_rate) ** years_to_retirement)
    annual_expense_at_retirement = expense_at_retirement * 12

    # Step 2: Real rate of return during retirement (Fisher approximation).
    if return_rate > inflation_rate:
        real_rate = (1 + return_rate) / (1 + inflation_rate) - 1
    else:
        real_rate = 0.0001  # avoid division by zero / negative real rate edge case

    if real_rate > 0:
        corpus_needed = annual_expense_at_retirement * (
            (1 - (1 + real_rate) ** (-years_in_retirement)) / real_rate
        )
    else:
        corpus_needed = annual_expense_at_retirement * years_in_retirement

    return {
        "calculator": "retirement",
        "inputs": {
            "current_age": current_age,
            "retirement_age": retirement_age,
            "monthly_expense_today": monthly_expense_today,
            "expected_inflation_percent": expected_inflation_percent,
            "expected_return_percent": expected_return_percent,
            "life_expectancy_age": life_expectancy_age,
        },
        "years_to_retirement": years_to_retirement,
        "years_in_retirement": years_in_retirement,
        "monthly_expense_at_retirement": round(expense_at_retirement, 2),
        "estimated_corpus_needed": round(corpus_needed, 2),
        "disclaimer": (
            "This is a simplified, educational estimate using constant assumed "
            "inflation and return rates. It does not account for taxes, healthcare "
            "cost spikes, or changing expenses, and is not a guarantee of future needs."
        ),
    }


def calculate_cagr(start_value: float, end_value: float, years: float) -> dict[str, Any]:
    """Compound Annual Growth Rate between two values over a period of years."""
    if start_value <= 0:
        raise CalculatorError("start_value must be greater than 0.")
    if end_value < 0:
        raise CalculatorError("end_value cannot be negative.")
    if years <= 0:
        raise CalculatorError("years must be greater than 0.")

    cagr_percent = (((end_value / start_value) ** (1 / years)) - 1) * 100

    return {
        "calculator": "cagr",
        "inputs": {"start_value": start_value, "end_value": end_value, "years": years},
        "cagr_percent": round(cagr_percent, 2),
        "disclaimer": (
            "CAGR smooths returns over the period and does not reflect "
            "year-to-year volatility."
        ),
    }


# --- Lightweight free-text parameter extraction for the LangGraph node ---

_NUMBER_PATTERN = re.compile(r"(\d+(?:\.\d+)?)")


def _extract_numbers(text: str) -> list[float]:
    return [safe_float(n) for n in _NUMBER_PATTERN.findall(text)]


async def run_calculator_tool(query: str, calculator_hint: str | None = None) -> dict[str, Any]:
    """
    Entry point used by the LangGraph node.

    Attempts to detect which calculator is being requested and extracts
    numeric parameters from free text. This is intentionally conservative:
    if parameters cannot be confidently extracted, it returns a structured
    "needs_more_info" response rather than guessing financial figures.
    """
    normalized = query.lower()
    numbers = _extract_numbers(query)

    calculator_type = calculator_hint or (
        "sip" if "sip" in normalized else
        "emi" if "emi" in normalized or "loan" in normalized else
        "retirement" if "retire" in normalized or "pension" in normalized else
        "cagr" if "cagr" in normalized or "growth rate" in normalized else
        None
    )

    if calculator_type == "sip" and len(numbers) >= 3:
        return calculate_sip(
            monthly_investment=numbers[0],
            annual_return_rate_percent=numbers[1],
            years=numbers[2],
        )

    if calculator_type == "emi" and len(numbers) >= 3:
        return calculate_emi(
            principal=numbers[0],
            annual_interest_rate_percent=numbers[1],
            tenure_years=numbers[2],
        )

    if calculator_type == "cagr" and len(numbers) >= 3:
        return calculate_cagr(
            start_value=numbers[0],
            end_value=numbers[1],
            years=numbers[2],
        )

    if calculator_type == "retirement" and len(numbers) >= 5:
        return calculate_retirement_corpus(
            current_age=int(numbers[0]),
            retirement_age=int(numbers[1]),
            monthly_expense_today=numbers[2],
            expected_inflation_percent=numbers[3],
            expected_return_percent=numbers[4],
        )

    return {
        "calculator": calculator_type or "unknown",
        "status": "needs_more_info",
        "message": (
            "Could not confidently extract all required numeric parameters from "
            "the message. Please ask the user for the specific figures needed "
            "(amount, rate, time period, etc.) for this calculation."
        ),
        "numbers_found": numbers,
    }
