"""
Module M1: Feedstock Characterization
=======================================
Feedstock property lookup, purification path calculation,
and stage estimation for petroleum coke grades.
"""

import numpy as np
from typing import Dict, Optional, Tuple
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import PETRO_COKE_GRADES, PURITY_GRADES, ELEMENTS


def get_feedstock(grade: str = "calcined_coke") -> Dict:
    """
    Get feedstock properties for a given coke grade.

    Parameters
    ----------
    grade : str
        One of 'green_coke', 'calcined_coke', 'needle_coke'

    Returns
    -------
    dict with carbon_pct, impurities_ppm, price, etc.
    """
    if grade not in PETRO_COKE_GRADES:
        raise ValueError(f"Unknown grade: {grade}. Choose from {list(PETRO_COKE_GRADES.keys())}")
    return PETRO_COKE_GRADES[grade].copy()


def total_impurity(grade: str = "calcined_coke") -> float:
    """Total impurity in ppm for a given grade."""
    data = PETRO_COKE_GRADES[grade]
    return sum(data["impurities_ppm"].values())


def impurity_profile(grade: str = "calcined_coke") -> Dict[str, float]:
    """Return impurity profile (element → ppm)."""
    return PETRO_COKE_GRADES[grade]["impurities_ppm"].copy()


def purification_stages_needed(
    C0: float,
    C_target: float,
    removal_fraction: float = 0.90,
) -> int:
    """
    Estimate number of purification stages needed.

    Using geometric decay: C_n = C_0 · (1 − r)^n

    Parameters
    ----------
    C0 : float
        Initial total impurity (ppm)
    C_target : float
        Target total impurity (ppm)
    removal_fraction : float
        Per-stage removal fraction (default 0.90)

    Returns
    -------
    int : minimum number of stages
    """
    if C0 <= C_target:
        return 0
    if removal_fraction <= 0 or removal_fraction >= 1:
        raise ValueError("removal_fraction must be in (0, 1)")

    n = np.ceil(np.log(C_target / C0) / np.log(1 - removal_fraction))
    return max(1, int(n))


def estimate_purification_path(
    grade: str = "calcined_coke",
    target_grade: str = "5N",
    removal_fraction: float = 0.90,
) -> Dict:
    """
    Full purification path estimation.

    Returns
    -------
    dict with:
        - initial_ppm: total starting impurity
        - target_ppm: target impurity
        - stages_needed: number of stages
        - intermediate_levels: list of ppm after each stage
        - reduction_factor: overall reduction
    """
    C0 = total_impurity(grade)
    C_target = PURITY_GRADES[target_grade]
    n_stages = purification_stages_needed(C0, C_target, removal_fraction)

    intermediates = []
    C = C0
    for i in range(n_stages):
        C = C * (1 - removal_fraction)
        intermediates.append(round(C, 2))

    return {
        "grade": grade,
        "target_grade": target_grade,
        "initial_ppm": C0,
        "target_ppm": C_target,
        "stages_needed": n_stages,
        "intermediate_levels_ppm": intermediates,
        "reduction_factor": C0 / C_target if C_target > 0 else float("inf"),
        "removal_fraction": removal_fraction,
    }


def compare_feedstocks() -> Dict[str, Dict]:
    """Compare all feedstock grades side by side."""
    result = {}
    for grade in PETRO_COKE_GRADES:
        data = PETRO_COKE_GRADES[grade]
        result[grade] = {
            "carbon_pct": data["carbon_pct"],
            "total_impurity_ppm": sum(data["impurities_ppm"].values()),
            "sulfur_ppm": data["sulfur_ppm"],
            "price_per_ton": data["price_per_ton"],
            "stages_to_5N": purification_stages_needed(
                sum(data["impurities_ppm"].values()), 10, 0.90
            ),
        }
    return result
