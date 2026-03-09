"""
Module M6: Sublimation Purification
======================================
Vacuum sublimation at 2000–2400°C for 5N+ purity.

Hertz–Knudsen: J = α(P_eq − P) / √(2πMRT)
Burton–Prim–Slichter: k_eff = k₀ / [k₀ + (1−k₀)exp(−vδ/D)]
Multi-pass: C_n = C₀ · ∏ k_eff,i
"""

import numpy as np
from typing import Dict, List, Optional
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import SUBLIMATION, R_GAS, ELEMENTS


def vapor_pressure(species: str, T_C: float) -> float:
    """
    Equilibrium vapor pressure: ln(P/Pa) = A − B/T
    """
    sp = SUBLIMATION["vapor_species"][species]
    T_K = T_C + 273.15
    return np.exp(sp["A"] - sp["B"] / T_K)


def hertz_knudsen_flux(species: str, T_C: float, P_actual_Pa: float = 0) -> float:
    """
    Sublimation flux via Hertz–Knudsen equation.
    J = α (P_eq − P) / √(2π M R T)
    Returns flux in kg/(m²·s)
    """
    sp = SUBLIMATION["vapor_species"][species]
    T_K = T_C + 273.15
    P_eq = vapor_pressure(species, T_C)
    alpha = SUBLIMATION["evap_coefficient"]
    M = sp["M_g_mol"] / 1000  # kg/mol

    denom = np.sqrt(2 * np.pi * M * R_GAS * T_K)
    J_mol = alpha * max(0, P_eq - P_actual_Pa) / denom  # mol/(m²·s)
    return J_mol * M  # kg/(m²·s)


def total_sublimation_flux(T_C: float, P_actual_Pa: float = 0) -> Dict:
    """Total sublimation flux from all SiC vapor species."""
    fluxes = {}
    total = 0.0
    for species in SUBLIMATION["vapor_species"]:
        J = hertz_knudsen_flux(species, T_C, P_actual_Pa)
        fluxes[species] = J
        total += J
    return {"species_fluxes_kg_m2s": fluxes, "total_flux_kg_m2s": total}


def bps_partition(element: str, v_mm_h: float = 0.2) -> float:
    """
    Burton–Prim–Slichter effective partition coefficient.
    k_eff = k₀ / [k₀ + (1−k₀)exp(−vδ/D)]
    """
    k0 = SUBLIMATION["partition_coefficients_k0"][element]
    delta = SUBLIMATION["boundary_layer_m"]
    D = SUBLIMATION["diffusivity_m2_s"]
    v = v_mm_h / 1000 / 3600  # mm/h → m/s

    exp_term = np.exp(-v * delta / D)
    k_eff = k0 / (k0 + (1 - k0) * exp_term)
    return k_eff


def multi_pass_purification(
    impurities_ppm: Dict[str, float],
    n_passes: int = None,
    T_C: float = None,
    v_mm_h: float = 0.2,
    time_per_pass_s: float = None,
) -> Dict:
    """
    Multi-pass sublimation purification.

    C_n = C₀ · ∏ k_eff,i
    """
    n_passes = n_passes or SUBLIMATION["default_passes"]
    T_C = T_C or SUBLIMATION["default_temp_C"]
    time_pp = time_per_pass_s or SUBLIMATION["default_time_per_pass_s"]

    results_per_pass = []
    current = impurities_ppm.copy()

    for p in range(n_passes):
        output = {}
        k_effs = {}
        for elem in ELEMENTS:
            C0 = current.get(elem, 0)
            k_eff = bps_partition(elem, v_mm_h)
            output[elem] = round(C0 * k_eff, 6)
            k_effs[elem] = round(k_eff, 6)
        results_per_pass.append({
            "pass": p + 1,
            "input_total_ppm": round(sum(current.values()), 2),
            "output_ppm": output.copy(),
            "output_total_ppm": round(sum(output.values()), 4),
            "k_eff": k_effs,
        })
        current = output

    # Energy: E = E_base · (T/T_ref)^4 · m · t
    T_K = T_C + 273.15
    T_ref = SUBLIMATION["T_ref_K"]
    E_base = SUBLIMATION["E_base_kWh_per_kg_h"]
    t_h = time_pp / 3600
    energy_per_pass = E_base * (T_K / T_ref)**4 * t_h
    total_energy = energy_per_pass * n_passes

    # Mass loss
    mass_loss = 1 - (1 - SUBLIMATION["mass_loss_per_pass_fraction"])**n_passes

    initial_total = sum(impurities_ppm.values())
    final_total = sum(current.values())

    return {
        "n_passes": n_passes,
        "temperature_C": T_C,
        "sublimation_rate_mm_h": v_mm_h,
        "time_per_pass_s": time_pp,
        "passes": results_per_pass,
        "final_impurities_ppm": current,
        "initial_total_ppm": round(initial_total, 2),
        "final_total_ppm": round(final_total, 6),
        "overall_removal_pct": round((1 - final_total / initial_total) * 100, 2) if initial_total > 0 else 0,
        "purity_grade": _classify_purity(final_total),
        "energy_per_pass_kWh_kg": round(energy_per_pass, 2),
        "total_energy_kWh_kg": round(total_energy, 2),
        "mass_loss_fraction": round(mass_loss, 4),
    }


def _classify_purity(total_ppm: float) -> str:
    """Classify purity grade from total impurity."""
    if total_ppm <= 1:
        return "6N"
    elif total_ppm <= 10:
        return "5N"
    elif total_ppm <= 100:
        return "4N"
    elif total_ppm <= 1000:
        return "3N"
    elif total_ppm <= 10000:
        return "2N"
    else:
        return "<2N"


def vapor_pressure_curves(T_range_C: tuple = (1800, 2600), n_points: int = 100) -> Dict:
    """
    Vapor pressure vs temperature for all SiC species.
    For plotting phase diagrams.
    """
    T_arr = np.linspace(T_range_C[0], T_range_C[1], n_points)
    result = {"temperature_C": T_arr.tolist()}
    for species in SUBLIMATION["vapor_species"]:
        P = [vapor_pressure(species, T) for T in T_arr]
        result[species] = P
    return result
