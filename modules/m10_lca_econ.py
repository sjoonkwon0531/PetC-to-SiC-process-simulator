"""
Module M10: LCA and Techno-Economics
=======================================
Energy waterfall, CO₂ emissions, regional cost comparison, NPV/IRR.

CO₂ = E_kWh · EF · f_scenario
NPV = −CAPEX + Σ (R_t − C_t) / (1+r)^t
"""

import numpy as np
from typing import Dict, List, Optional
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import LCA_ECON, ACHESON, ELECTRIFICATION_OPTIONS


# Default energy breakdown per wafer (kWh)
DEFAULT_ENERGY_BREAKDOWN = {
    "feedstock_prep":        5,
    "acid_leaching":        10,
    "halogen_purification": 25,
    "thermal_treatment":    20,
    "acheson_synthesis":   180,
    "sublimation":          50,
    "pvt_growth":           40,
    "wafering_cmp":         13,
    "epitaxy":               7,
}
TOTAL_DEFAULT_ENERGY = sum(DEFAULT_ENERGY_BREAKDOWN.values())  # 350 kWh/wafer


def energy_waterfall(
    breakdown: Dict[str, float] = None,
    electrified_stages: List[str] = None,
) -> Dict:
    """
    Stage-by-stage energy accounting with electrification.

    Returns cumulative waterfall and percentage allocation.
    """
    bd = breakdown or DEFAULT_ENERGY_BREAKDOWN.copy()
    electrified = electrified_stages or []

    stages = []
    cumulative = 0
    total = 0

    for stage, energy in bd.items():
        if stage in electrified and stage in ELECTRIFICATION_OPTIONS:
            ratio = ELECTRIFICATION_OPTIONS[stage]["energy_ratio"]
            energy_adj = energy * ratio
        else:
            energy_adj = energy

        cumulative += energy_adj
        total += energy_adj
        stages.append({
            "stage": stage,
            "energy_kWh": round(energy_adj, 1),
            "original_kWh": energy,
            "cumulative_kWh": round(cumulative, 1),
            "electrified": stage in electrified,
        })

    # Add percentages
    for s in stages:
        s["pct"] = round(s["energy_kWh"] / total * 100, 1)

    return {
        "stages": stages,
        "total_kWh_per_wafer": round(total, 1),
        "electrified_stages": electrified,
        "savings_vs_baseline_pct": round((1 - total / TOTAL_DEFAULT_ENERGY) * 100, 1),
    }


def co2_emissions(
    energy_kWh: float = None,
    region: str = "Saudi_gas",
    scenario: str = "current_grid",
    include_process_co2: bool = True,
) -> Dict:
    """
    CO₂ emissions calculation.
    m_CO₂ = E · EF · f_scenario + CO₂_process
    """
    E = energy_kWh or TOTAL_DEFAULT_ENERGY
    EF = LCA_ECON["emission_factors"][region]
    f = LCA_ECON["scenario_multipliers"][scenario]

    co2_grid = E * EF * f
    co2_process = LCA_ECON["acheson_CO2_kg_per_wafer"] if include_process_co2 else 0
    co2_total = co2_grid + co2_process

    return {
        "energy_kWh": E,
        "region": region,
        "scenario": scenario,
        "emission_factor_kg_kWh": EF,
        "scenario_multiplier": f,
        "co2_grid_kg": round(co2_grid, 1),
        "co2_process_kg": round(co2_process, 1),
        "co2_total_kg": round(co2_total, 1),
    }


def regional_comparison(
    energy_kWh: float = None,
    wafers_per_year: int = None,
) -> Dict:
    """
    Side-by-side regional comparison: CO₂, cost, NPV.
    """
    E = energy_kWh or TOTAL_DEFAULT_ENERGY
    wpy = wafers_per_year or LCA_ECON["npv_params"]["wafers_per_year"]

    regions = {}
    for region, mult in LCA_ECON["regional_multipliers"].items():
        # Energy cost per wafer
        # Use matching electricity cost
        region_key_map = {
            "Saudi_Arabia": "Saudi_gas",
            "USA": "USA",
            "EU": "EU",
            "China": "China",
            "Japan": "Japan",
        }
        elec_key = region_key_map.get(region, "USA")
        elec_cost = LCA_ECON["electricity_costs"].get(elec_key, 0.08)

        energy_cost = E * elec_cost

        # COGS
        cogs = LCA_ECON["cogs_defaults"].copy()
        cogs["energy"] = round(energy_cost, 2)
        cogs["labor"] = round(cogs["labor"] * mult["labor"], 2)
        cogs["equipment"] = round(cogs["equipment"] * mult["capex"], 2)
        total_cogs = sum(cogs.values())

        # CO₂
        ef_key = region_key_map.get(region, "USA")
        co2 = co2_emissions(E, ef_key)

        # Revenue & margin
        wafer_price = LCA_ECON["npv_params"]["wafer_price_usd"]
        gross_margin = (wafer_price - total_cogs) / wafer_price * 100

        regions[region] = {
            "cogs_breakdown": cogs,
            "total_cogs_per_wafer": round(total_cogs, 2),
            "wafer_price_usd": wafer_price,
            "gross_margin_pct": round(gross_margin, 1),
            "co2_per_wafer_kg": co2["co2_total_kg"],
            "annual_revenue_M": round(wpy * wafer_price / 1e6, 1),
            "annual_cogs_M": round(wpy * total_cogs / 1e6, 1),
            "multipliers": mult,
        }

    return regions


def npv_irr(
    region: str = "Saudi_Arabia",
    capex_usd: float = None,
    wafers_per_year: int = None,
    wafer_price: float = None,
    project_years: int = None,
    discount_rate: float = None,
    energy_kWh: float = None,
) -> Dict:
    """
    NPV and IRR analysis.
    NPV = −CAPEX + Σ (Revenue − Cost) / (1+r)^t
    IRR via bisection.
    """
    p = LCA_ECON["npv_params"]
    capex = capex_usd or p["capex_usd"]
    wpy = wafers_per_year or p["wafers_per_year"]
    price = wafer_price or p["wafer_price_usd"]
    years = project_years or p["project_years"]
    r = discount_rate or p["discount_rate"]

    # Get COGS for region
    comparison = regional_comparison(energy_kWh, wpy)
    if region not in comparison:
        region = "Saudi_Arabia"
    cogs_per_wafer = comparison[region]["total_cogs_per_wafer"]

    annual_revenue = wpy * price
    annual_cost = wpy * cogs_per_wafer
    annual_cashflow = annual_revenue - annual_cost

    # NPV
    npv = -capex
    yearly_npv = []
    for t in range(1, years + 1):
        dcf = annual_cashflow / (1 + r)**t
        npv += dcf
        yearly_npv.append({"year": t, "cashflow": round(annual_cashflow, 0),
                          "dcf": round(dcf, 0), "cumulative_npv": round(npv, 0)})

    # IRR via bisection
    def calc_npv(rate):
        val = -capex
        for t in range(1, years + 1):
            val += annual_cashflow / (1 + rate)**t
        return val

    irr = None
    if annual_cashflow > 0:
        lo, hi = -0.5, 2.0
        for _ in range(100):
            mid = (lo + hi) / 2
            if calc_npv(mid) > 0:
                lo = mid
            else:
                hi = mid
        irr = round((lo + hi) / 2 * 100, 2)

    # Payback period
    cumulative = -capex
    payback = None
    for t in range(1, years + 1):
        cumulative += annual_cashflow
        if cumulative >= 0 and payback is None:
            payback = t

    return {
        "region": region,
        "capex_M": round(capex / 1e6, 1),
        "wafers_per_year": wpy,
        "wafer_price_usd": price,
        "cogs_per_wafer": cogs_per_wafer,
        "annual_cashflow_M": round(annual_cashflow / 1e6, 1),
        "npv_M": round(npv / 1e6, 1),
        "irr_pct": irr,
        "payback_years": payback,
        "project_years": years,
        "discount_rate_pct": r * 100,
        "yearly_npv": yearly_npv,
    }


def gwp_scenarios(energy_kWh: float = None) -> Dict:
    """
    GWP across all region × scenario combinations.
    For plotting regional comparison charts.
    """
    E = energy_kWh or TOTAL_DEFAULT_ENERGY
    results = []

    for region in LCA_ECON["emission_factors"]:
        for scenario in LCA_ECON["scenario_multipliers"]:
            co2 = co2_emissions(E, region, scenario)
            results.append({
                "region": region,
                "scenario": scenario,
                "co2_total_kg": co2["co2_total_kg"],
                "co2_grid_kg": co2["co2_grid_kg"],
                "co2_process_kg": co2["co2_process_kg"],
            })

    return {"scenarios": results, "energy_kWh": E}
