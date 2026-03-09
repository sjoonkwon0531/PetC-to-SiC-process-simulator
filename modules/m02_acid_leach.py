"""
Module M2: Acid Leaching — Shrinking Core Model
==================================================
Removes metallic impurities (Fe, Al, Ca, Ti, V, Ni)
from petroleum coke particles.

Governing equation (diffusion control):
    t/τ = 1 − 3(1−X)^{2/3} + 2(1−X)

where τ = ρ_s R² / (6 D_eff C_acid)
and D_eff(T) = D_0 exp(−E_a / RT)
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import ACID_LEACH, R_GAS, ELEMENTS


def effective_diffusivity(D0: float, Ea: float, T_C: float) -> float:
    """
    Arrhenius effective diffusivity.

    D_eff(T) = D_0 · exp(−E_a / RT)

    Parameters
    ----------
    D0 : float – pre-exponential factor (m²/s)
    Ea : float – activation energy (J/mol)
    T_C : float – temperature (°C)

    Returns
    -------
    float : D_eff in m²/s
    """
    T_K = T_C + 273.15
    return D0 * np.exp(-Ea / (R_GAS * T_K))


def tau_complete(rho_s: float, R: float, D_eff: float, C_acid: float) -> float:
    """
    Time for complete conversion.

    τ = ρ_s R² / (6 D_eff C_acid)
    """
    return rho_s * R**2 / (6 * D_eff * C_acid)


def conversion_vs_time(
    t_array: np.ndarray,
    tau: float,
) -> np.ndarray:
    """
    Solve shrinking core model for conversion X(t).

    t/τ = 1 − 3(1−X)^{2/3} + 2(1−X)

    Solved numerically via bisection at each time point.
    """
    X_array = np.zeros_like(t_array, dtype=float)

    for i, t in enumerate(t_array):
        ratio = t / tau
        if ratio >= 1.0:
            X_array[i] = 1.0
            continue

        # Bisection to find X such that f(X) = ratio
        X_lo, X_hi = 0.0, 0.9999
        for _ in range(60):
            X_mid = 0.5 * (X_lo + X_hi)
            f_mid = 1 - 3 * (1 - X_mid)**(2/3) + 2 * (1 - X_mid)
            if f_mid < ratio:
                X_lo = X_mid
            else:
                X_hi = X_mid
        X_array[i] = 0.5 * (X_lo + X_hi)

    return X_array


def single_stage_leach(
    impurities_ppm: Dict[str, float],
    acid: str = "HCl_HF_mix",
    T_C: float = None,
    time_s: float = None,
    particle_radius_m: float = None,
) -> Dict:
    """
    Simulate single-stage acid leaching.

    Parameters
    ----------
    impurities_ppm : dict – element → ppm
    acid : str – acid system name
    T_C : float – temperature (°C)
    time_s : float – leaching time (s)

    Returns
    -------
    dict with:
        - output_impurities_ppm
        - conversion_per_element
        - total_removal_pct
        - energy_kWh_per_kg
    """
    cfg = ACID_LEACH
    acid_cfg = cfg["acid_systems"][acid]

    T_C = T_C or cfg["default_temperature_C"]
    time_s = time_s or cfg["default_time_s"]
    R = particle_radius_m or cfg["default_particle_radius_m"]
    rho_s = cfg["particle_density_kg_m3"]

    D_eff = effective_diffusivity(acid_cfg["D0_m2_s"], acid_cfg["Ea_J_mol"], T_C)
    tau = tau_complete(rho_s, R, D_eff, acid_cfg["concentration_mol_m3"])

    # Kinetic conversion at given time
    t_arr = np.array([time_s])
    X_kinetic = float(conversion_vs_time(t_arr, tau)[0])

    output = {}
    conversions = {}
    initial_total = sum(impurities_ppm.values())

    for elem in ELEMENTS:
        C0 = impurities_ppm.get(elem, 0)
        if C0 <= 0:
            output[elem] = 0
            conversions[elem] = 0
            continue

        # Effective removal = min(kinetic, thermodynamic)
        thermo_eff = acid_cfg["removal_efficiency"].get(elem, 0)
        X_eff = min(X_kinetic, thermo_eff)
        output[elem] = round(C0 * (1 - X_eff), 2)
        conversions[elem] = round(X_eff, 4)

    output_total = sum(output.values())

    # Energy: heating + losses
    dT = T_C - 25  # assume ambient 25°C
    Cp = cfg["Cp_J_kgK"]
    Q_heat = Cp * dT  # J/kg
    Q_loss = cfg["heat_loss_fraction"] * Q_heat * (time_s / 3600)
    energy_J_per_kg = Q_heat + Q_loss
    energy_kWh_per_kg = energy_J_per_kg / 3.6e6

    return {
        "acid": acid,
        "temperature_C": T_C,
        "time_s": time_s,
        "kinetic_conversion": round(X_kinetic, 4),
        "tau_s": round(tau, 1),
        "D_eff_m2_s": D_eff,
        "input_total_ppm": round(initial_total, 1),
        "output_impurities_ppm": output,
        "output_total_ppm": round(output_total, 1),
        "removal_pct": round((1 - output_total / initial_total) * 100, 1) if initial_total > 0 else 0,
        "conversions": conversions,
        "energy_kWh_per_kg": round(energy_kWh_per_kg, 3),
    }


def multi_stage_leach(
    impurities_ppm: Dict[str, float],
    stages: List[Dict] = None,
) -> Dict:
    """
    Multi-stage sequential leaching.

    Parameters
    ----------
    impurities_ppm : dict – initial element → ppm
    stages : list of dicts with 'acid', 'T_C', 'time_s' (optional)

    Returns
    -------
    dict with stage-by-stage results and final output
    """
    if stages is None:
        stages = [
            {"acid": "HCl_HF_mix"},
            {"acid": "HCl_HF_mix"},
        ]

    current = impurities_ppm.copy()
    stage_results = []
    total_energy = 0

    for i, stage_cfg in enumerate(stages):
        result = single_stage_leach(
            current,
            acid=stage_cfg.get("acid", "HCl_HF_mix"),
            T_C=stage_cfg.get("T_C"),
            time_s=stage_cfg.get("time_s"),
        )
        stage_results.append(result)
        current = result["output_impurities_ppm"]
        total_energy += result["energy_kWh_per_kg"]

    return {
        "n_stages": len(stages),
        "stage_results": stage_results,
        "final_impurities_ppm": current,
        "final_total_ppm": round(sum(current.values()), 1),
        "initial_total_ppm": round(sum(impurities_ppm.values()), 1),
        "overall_removal_pct": round(
            (1 - sum(current.values()) / sum(impurities_ppm.values())) * 100, 1
        ) if sum(impurities_ppm.values()) > 0 else 0,
        "total_energy_kWh_per_kg": round(total_energy, 3),
    }


def electrification_comparison(
    impurities_ppm: Dict[str, float],
    acid: str = "HCl_HF_mix",
) -> Dict:
    """Compare conventional (steam) vs electric heating for acid leach."""
    conventional = single_stage_leach(impurities_ppm, acid=acid)
    electric_ratio = ACID_LEACH["electric_energy_ratio"]

    return {
        "conventional_kWh_per_kg": conventional["energy_kWh_per_kg"],
        "electric_kWh_per_kg": round(conventional["energy_kWh_per_kg"] * electric_ratio, 3),
        "savings_pct": round((1 - electric_ratio) * 100, 1),
        "equipment": {
            "conventional": "steam_heated",
            "electric": "electric_heater",
        },
    }
