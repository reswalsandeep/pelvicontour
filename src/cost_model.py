"""
Department-level time & cost impact calculator for PelviContour.

This translates model performance into a rough, adjustable estimate
of workflow capacity gains if AI-assisted contouring were adopted.
This is a planning estimate, not a validated clinical/financial model.
"""

from dataclasses import dataclass


@dataclass
class CostInputs:
    patients_per_week: int = 20
    manual_minutes_per_case: int = 25       # time to manually contour bladder+bowel
    ai_review_minutes_per_case: int = 8     # time to review/edit AI-generated contours
    hourly_rate: float = 800.0              # dosimetrist/RTT loaded hourly cost (INR)
    weeks_per_year: int = 48


@dataclass
class CostResults:
    minutes_saved_per_case: float
    hours_saved_per_week: float
    hours_saved_per_year: float
    cost_saved_per_week: float
    cost_saved_per_year: float
    percent_time_reduction: float


def estimate_impact(inputs: CostInputs) -> CostResults:
    minutes_saved_per_case = max(
        0.0, inputs.manual_minutes_per_case - inputs.ai_review_minutes_per_case
    )
    hours_saved_per_week = (minutes_saved_per_case * inputs.patients_per_week) / 60.0
    hours_saved_per_year = hours_saved_per_week * inputs.weeks_per_year

    cost_saved_per_week = hours_saved_per_week * inputs.hourly_rate
    cost_saved_per_year = hours_saved_per_year * inputs.hourly_rate

    percent_time_reduction = (
        (minutes_saved_per_case / inputs.manual_minutes_per_case) * 100
        if inputs.manual_minutes_per_case > 0 else 0.0
    )

    return CostResults(
        minutes_saved_per_case=minutes_saved_per_case,
        hours_saved_per_week=hours_saved_per_week,
        hours_saved_per_year=hours_saved_per_year,
        cost_saved_per_week=cost_saved_per_week,
        cost_saved_per_year=cost_saved_per_year,
        percent_time_reduction=percent_time_reduction,
    )
