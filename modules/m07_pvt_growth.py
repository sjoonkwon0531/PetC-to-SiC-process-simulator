"""
Module M7: PVT Crystal Growth
================================
4H-SiC boule growth via Physical Vapor Transport.

Growth rate: v = v_pf·ΔT + v_P·(P_Ar − 20)
Vapor transport: Stefan–Maxwell / Fickian approximation
Thermal stress: σ = E·α·ΔT / (1−ν)
Defect density: BPD ∝ v^1.5 · σ^2.0
"""

import numpy as np
from typing import Dict, Optional
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import PVT_GROWTH, R_GAS


def growth_rate(
    delta_T_C: float = None,
    P_Ar_mbar: float = None,
    distance_m: float = None,
) -> float:
    """
    Empirical growth rate model.
    v = v_pf · ΔT + v_P · (P_Ar − 20)  [mm/h]
    with distance correction factor (0.03/d)
    """
    dT = delta_T_C if delta_T_C is not None else PVT_GROWTH["default_delta_T_C"]
    P = P_Ar_mbar if P_Ar_mbar is not None else PVT_GROWTH["default_pressure_mbar"]
    d = distance_m if distance_m is not None else PVT_GROWTH["source_seed_distance_m"]

    v = PVT_GROWTH["v_pf_mm_per_h_K"] * dT + PVT_GROWTH["v_P_mm_per_h_mbar"] * (P - 20)
    v *= (0.03 / d)  # distance correction
    return max(0, v)


def binary_diffusivity(species_pair: str, T_C: float, P_mbar: float) -> float:
    """
    Temperature/pressure-scaled binary diffusivity.
    D(T,P) = D_ref · (T/T_ref)^1.75 · (P_ref/P)
    """
    T_ref = 2200 + 273.15
    P_ref = 20  # mbar
    T_K = T_C + 273.15

    D_ref = PVT_GROWTH["diffusivities_m2_s"].get(species_pair, 4e-4)
    return D_ref * (T_K / T_ref)**PVT_GROWTH["D_T_exponent"] * (P_ref / P_mbar)


def thermal_stress(delta_T_C: float) -> float:
    """
    Thermoelastic stress in growing crystal.
    σ = E·α·ΔT / (1−ν)  [MPa]
    """
    sic = PVT_GROWTH["sic_4H"]
    E = sic["E_GPa"] * 1e3  # GPa → MPa
    alpha = sic["alpha_CTE_per_K"]
    nu = sic["nu_poisson"]
    return E * alpha * abs(delta_T_C) / (1 - nu)


def defect_density(v_mm_h: float, sigma_MPa: float) -> Dict:
    """
    Empirical defect density correlations (Kimoto & Cooper).

    BPD = BPD_base · (v/v_ref)^1.5 · (σ/σ_ref)^2.0
    TSD = 0.1 · BPD
    MP = 0.1 cm⁻²
    """
    BPD_base = PVT_GROWTH["BPD_base_per_cm2"]
    v_ref = PVT_GROWTH["v_ref_mm_h"]
    sig_ref = PVT_GROWTH["sigma_ref_MPa"]

    BPD = BPD_base * (v_mm_h / v_ref)**PVT_GROWTH["BPD_v_exponent"] * \
          (sigma_MPa / sig_ref)**PVT_GROWTH["BPD_sigma_exponent"]
    TSD = PVT_GROWTH["TSD_fraction_of_BPD"] * BPD
    MP = PVT_GROWTH["MP_base_per_cm2"]

    return {
        "BPD_per_cm2": round(BPD, 1),
        "TSD_per_cm2": round(TSD, 1),
        "MP_per_cm2": round(MP, 2),
        "total_per_cm2": round(BPD + TSD + MP, 1),
        "quality_grade": _quality_grade(BPD),
    }


def _quality_grade(BPD: float) -> str:
    if BPD < 100:
        return "Prime"
    elif BPD < 500:
        return "Standard"
    elif BPD < 1000:
        return "Test"
    else:
        return "Research"


def simulate_pvt(
    delta_T_C: float = None,
    P_Ar_mbar: float = None,
    campaign_h: float = None,
    wafer_size_mm: int = None,
    boule_target_mm: float = None,
) -> Dict:
    """
    Full PVT growth simulation.

    Returns growth rate, boule dimensions, defect density,
    energy consumption, and wafer yield.
    """
    dT = delta_T_C if delta_T_C is not None else PVT_GROWTH["default_delta_T_C"]
    P = P_Ar_mbar if P_Ar_mbar is not None else PVT_GROWTH["default_pressure_mbar"]
    campaign_h = campaign_h or PVT_GROWTH["default_campaign_h"]
    wafer_size = wafer_size_mm or PVT_GROWTH["default_wafer_size_mm"]
    boule_target = boule_target_mm or PVT_GROWTH["default_boule_length_mm"]

    # Growth rate
    v = growth_rate(dT, P)

    # Boule growth
    boule_length_mm = v * campaign_h
    achieved = min(boule_length_mm, boule_target * 2)  # cap at reasonable

    # Stress & defects
    sigma = thermal_stress(dT)
    defects = defect_density(v, sigma)

    # Wafer yield from boule
    wafer_t = 0.35  # mm
    kerf = 0.15     # mm
    n_wafers = int(achieved / (wafer_t + kerf))

    # Energy
    ws_cfg = PVT_GROWTH["wafer_sizes_mm"][wafer_size]
    power_kW = ws_cfg["power_kW"]
    energy_kWh = power_kW * campaign_h
    energy_per_wafer = energy_kWh / max(1, n_wafers)

    # Vapor transport
    D_SiAr = binary_diffusivity("Si_Ar", PVT_GROWTH["T_source_C"], P)

    return {
        "growth_rate_mm_h": round(v, 3),
        "delta_T_C": dT,
        "P_Ar_mbar": P,
        "campaign_h": campaign_h,
        "boule_length_mm": round(achieved, 1),
        "wafer_size_mm": wafer_size,
        "n_wafers_from_boule": n_wafers,
        "thermal_stress_MPa": round(sigma, 1),
        "defects": defects,
        "power_kW": power_kW,
        "total_energy_kWh": round(energy_kWh, 0),
        "energy_per_wafer_kWh": round(energy_per_wafer, 1),
        "D_Si_Ar_m2s": D_SiAr,
        "T_source_C": PVT_GROWTH["T_source_C"],
        "T_seed_C": PVT_GROWTH["T_seed_C"],
    }


def parametric_sweep(
    param: str = "delta_T",
    values: list = None,
) -> Dict:
    """
    Sweep one parameter and compute growth rate + defect density.
    """
    if values is None:
        if param == "delta_T":
            values = list(range(20, 200, 10))
        elif param == "pressure":
            values = list(range(5, 50, 5))

    results = []
    for val in values:
        if param == "delta_T":
            sim = simulate_pvt(delta_T_C=val)
        elif param == "pressure":
            sim = simulate_pvt(P_Ar_mbar=val)
        else:
            continue
        results.append({
            "value": val,
            "growth_rate": sim["growth_rate_mm_h"],
            "stress_MPa": sim["thermal_stress_MPa"],
            "BPD": sim["defects"]["BPD_per_cm2"],
            "n_wafers": sim["n_wafers_from_boule"],
        })

    return {"parameter": param, "sweep": results}
