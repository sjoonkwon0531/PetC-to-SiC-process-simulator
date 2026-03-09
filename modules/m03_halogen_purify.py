"""
Module M3: Halogen Purification
=================================
High-temperature halogen purification via volatile metal chloride
formation. Achieves deep removal of refractory impurities.

Thermodynamic: ΔG(T) = ΔH − T·ΔS
Kinetic: r_i = A_i exp(−E_a,i/RT) P_Cl2^α (1−X)^β
"""

import numpy as np
from typing import Dict, Optional
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import HALOGEN_PURIFY, R_GAS, ELEMENTS


def gibbs_free_energy(element: str, T_C: float) -> float:
    """
    Gibbs free energy of metal chloride formation.
    ΔG(T) = ΔH − T·ΔS  [J/mol]

    Negative ΔG → spontaneous chloride volatilization.
    """
    thermo = HALOGEN_PURIFY["metal_chloride_thermo"][element]
    T_K = T_C + 273.15
    return thermo["dH"] - T_K * thermo["dS"]


def is_thermodynamically_feasible(element: str, T_C: float) -> bool:
    """Check if chloride formation is spontaneous (ΔG < 0)."""
    return gibbs_free_energy(element, T_C) < 0


def reaction_rate(
    element: str, T_C: float, P_Cl2_bar: float, X: float,
) -> float:
    """
    Kinetic rate for impurity removal.
    r = A · exp(−E_a / RT) · P_Cl2^α · (1−X)^β
    """
    thermo = HALOGEN_PURIFY["metal_chloride_thermo"][element]
    T_K = T_C + 273.15
    A = thermo["A"]
    Ea = thermo["Ea"]
    alpha = thermo["alpha"]
    beta = thermo["beta"]

    k = A * np.exp(-Ea / (R_GAS * T_K))
    return k * P_Cl2_bar**alpha * max(0, (1 - X))**beta


def simulate_halogen(
    impurities_ppm: Dict[str, float],
    gas_type: str = "Cl2",
    T_C: float = None,
    P_bar: float = None,
    time_s: float = None,
    mass_kg: float = 1.0,
    dt: float = 1.0,
) -> Dict:
    """
    Simulate halogen purification with explicit Euler integration.

    Parameters
    ----------
    impurities_ppm : dict – element → ppm
    gas_type : str – 'Cl2' or 'HCl'
    T_C : float – temperature (°C)
    P_bar : float – halogen partial pressure (bar)
    time_s : float – treatment time (s)
    mass_kg : float – batch mass (kg)
    dt : float – time step (s)

    Returns
    -------
    dict with output impurities, conversion history, energy
    """
    gas_cfg = HALOGEN_PURIFY["gas_types"][gas_type]
    T_C = T_C or gas_cfg["default_temp_C"]
    P_bar = P_bar or gas_cfg["default_pressure_bar"]
    time_s = time_s or HALOGEN_PURIFY["default_time_s"]

    n_steps = int(time_s / dt)
    T_K = T_C + 273.15

    # Initialize conversions
    X = {elem: 0.0 for elem in ELEMENTS}
    history = {elem: [0.0] for elem in ELEMENTS}
    time_points = [0.0]

    for step in range(1, n_steps + 1):
        t = step * dt
        for elem in ELEMENTS:
            if impurities_ppm.get(elem, 0) <= 0:
                continue
            if not is_thermodynamically_feasible(elem, T_C):
                history[elem].append(X[elem])
                continue
            r = reaction_rate(elem, T_C, P_bar, X[elem])
            X[elem] = min(1.0, X[elem] + r * dt)
            history[elem].append(X[elem])
        time_points.append(t)

    # Compute output impurities
    output = {}
    for elem in ELEMENTS:
        C0 = impurities_ppm.get(elem, 0)
        output[elem] = round(C0 * (1 - X[elem]), 4)

    # Energy balance
    Cp = 1200  # J/(kg·K)
    h = HALOGEN_PURIFY["h_conv_W_m2K"]
    A_s = HALOGEN_PURIFY["surface_area_coeff"] * mass_kg**(2/3)
    f_ins = HALOGEN_PURIFY["insulation_factor"]
    T_amb = 25 + 273.15

    Q_heat = mass_kg * Cp * (T_K - T_amb)
    Q_loss = h * A_s * (T_K - T_amb) * time_s * f_ins
    energy_J = Q_heat + Q_loss
    energy_kWh = energy_J / 3.6e6

    input_total = sum(impurities_ppm.get(e, 0) for e in ELEMENTS)
    output_total = sum(output.values())

    return {
        "gas_type": gas_type,
        "temperature_C": T_C,
        "pressure_bar": P_bar,
        "time_s": time_s,
        "input_total_ppm": round(input_total, 1),
        "output_impurities_ppm": output,
        "output_total_ppm": round(output_total, 2),
        "removal_pct": round((1 - output_total / input_total) * 100, 1) if input_total > 0 else 0,
        "conversions": {e: round(X[e], 4) for e in ELEMENTS},
        "feasibility": {e: is_thermodynamically_feasible(e, T_C) for e in ELEMENTS},
        "gibbs_kJ_mol": {e: round(gibbs_free_energy(e, T_C) / 1000, 1) for e in ELEMENTS},
        "energy_kWh": round(energy_kWh, 2),
        "energy_kWh_per_kg": round(energy_kWh / mass_kg, 2),
        "time_points": time_points[::max(1, len(time_points)//100)],
        "conversion_history": {
            e: history[e][::max(1, len(history[e])//100)]
            for e in ELEMENTS
        },
    }


def thermodynamic_analysis(T_range_C: tuple = (500, 2500), n_points: int = 100) -> Dict:
    """
    Gibbs free energy vs temperature for all elements.
    Useful for plotting feasibility windows.
    """
    T_arr = np.linspace(T_range_C[0], T_range_C[1], n_points)
    result = {"temperature_C": T_arr.tolist()}
    for elem in ELEMENTS:
        dG = [gibbs_free_energy(elem, T) / 1000 for T in T_arr]
        result[elem] = dG
    return result
