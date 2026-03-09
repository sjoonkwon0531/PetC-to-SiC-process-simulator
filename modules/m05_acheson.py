"""
Module M5: Acheson SiC Synthesis
==================================
Carbothermal reduction: SiO₂ + 3C → SiC + 2CO (ΔH = +618.5 kJ/mol)

Reaction rate: r = k₀ exp(−Ea/RT) a_SiO₂ · x_C^n
1D radial temperature field (cylindrical furnace):
    ρCp ∂T/∂t = (1/r) ∂/∂r (r k ∂T/∂r) + Q_Joule
"""

import numpy as np
from typing import Dict, Optional, Tuple
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import ACHESON, R_GAS


def reaction_rate(T_C: float, x_C: float = 0.4, a_SiO2: float = 1.0) -> float:
    """
    Acheson reaction rate.
    r = k₀ exp(−Ea/RT) · a_SiO₂ · x_C^n
    """
    if T_C < ACHESON["T_min_reaction_C"]:
        return 0.0
    T_K = T_C + 273.15
    k = ACHESON["k0"] * np.exp(-ACHESON["Ea_J_mol"] / (R_GAS * T_K))
    return k * a_SiO2 * x_C**ACHESON["reaction_order_C"]


def gibbs_energy(T_C: float) -> float:
    """
    ΔG°(T) = 598000 − 324·T [J/mol, T in K]
    Negative → spontaneous
    """
    T_K = T_C + 273.15
    return ACHESON["gibbs_a"] - ACHESON["gibbs_b"] * T_K


def equilibrium_temperature() -> float:
    """Temperature where ΔG° = 0 (onset of reaction)."""
    return ACHESON["gibbs_a"] / ACHESON["gibbs_b"] - 273.15


def solve_temperature_field(
    current_A: float = 5000,
    n_nodes: int = None,
    time_s: float = 3600,
    dt: float = 0.5,
) -> Dict:
    """
    1D radial temperature field in cylindrical Acheson furnace.

    ρCp ∂T/∂t = (1/r) ∂/∂r (r k ∂T/∂r) + Q_Joule

    Joule heating concentrated in graphite core (r ≤ R_core).

    Parameters
    ----------
    current_A : float – furnace current (A)
    n_nodes : int – radial discretization
    time_s : float – simulation time (s)
    """
    furn = ACHESON["furnace"]
    core = ACHESON["core"]
    charge = ACHESON["charge"]

    R = furn["radius_m"]
    R_core = furn["core_radius_m"]
    L = furn["length_m"]
    n = n_nodes or furn["n_radial_nodes"]

    rho = charge["rho_kg_m3"]
    Cp = charge["Cp_J_kgK"]
    k_th = charge["k_W_mK"]
    alpha_diff = k_th / (rho * Cp)

    dr = R / n
    dt_stable = 0.4 * dr**2 / alpha_diff
    dt = min(dt, dt_stable)

    r = np.linspace(dr/2, R - dr/2, n)
    T = np.full(n, 25.0 + 273.15)  # ambient start (K)

    n_steps = int(time_s / dt)
    T_history = [T.copy()]
    time_points = [0.0]

    for step in range(1, n_steps + 1):
        T_new = T.copy()

        for i in range(1, n - 1):
            # Diffusion
            d2T = (T[i+1] - 2*T[i] + T[i-1]) / dr**2
            dT = (T[i+1] - T[i-1]) / (2 * dr)
            laplacian = d2T + (1 / r[i]) * dT

            # Joule heating (core only)
            Q_joule = 0.0
            if r[i] <= R_core:
                T_local_C = T[i] - 273.15
                rho_e = core["resistivity_ohm_m"] * (1 + core["alpha_T_per_K"] * (T_local_C - 25))
                R_resist = rho_e * L / (np.pi * R_core**2)
                P_total = current_A**2 * R_resist
                V_core = np.pi * R_core**2 * L
                Q_joule = P_total / V_core  # W/m³

            T_new[i] = T[i] + dt * (alpha_diff * laplacian + Q_joule / (rho * Cp))

        # BCs
        T_new[0] = T_new[1]           # symmetry
        T_new[-1] = 25.0 + 273.15     # surface cooling

        T = T_new

        if step % max(1, n_steps // 100) == 0:
            T_history.append(T.copy())
            time_points.append(step * dt)

    T_C = T - 273.15

    # SiC formation zone
    sic_mask = (T_C >= ACHESON["T_sic_min_C"]) & (T_C <= ACHESON["T_sic_max_C"])
    sic_zone_r = r[sic_mask].tolist() if sic_mask.any() else []

    return {
        "radius_m": r.tolist(),
        "temperature_C": T_C.tolist(),
        "T_max_C": round(float(T_C.max()), 1),
        "T_center_C": round(float(T_C[0]), 1),
        "sic_formation_zone_r": sic_zone_r,
        "sic_zone_fraction": round(float(sic_mask.sum() / n), 3),
        "time_points_s": time_points,
        "T_history_C": [(th - 273.15).tolist() for th in T_history],
        "current_A": current_A,
        "furnace_length_m": L,
        "furnace_radius_m": R,
    }


def simulate_acheson(
    current_A: float = 5000,
    cycle_hours: float = None,
    x_C: float = 0.4,
) -> Dict:
    """
    Full Acheson cycle simulation.

    Returns SiC yield, energy consumption, CO₂ emissions.
    """
    cycle_h = cycle_hours or ACHESON["cycle_hours"]
    cycle_s = cycle_h * 3600

    # Solve temperature field (at ~end of cycle)
    T_field = solve_temperature_field(current_A, time_s=min(cycle_s, 7200))

    # Estimate SiC yield from temperature field
    T_arr = np.array(T_field["temperature_C"])
    r_arr = np.array(T_field["radius_m"])

    # Reaction rate at each radial position
    rates = np.array([reaction_rate(T, x_C) for T in T_arr])

    # SiC formation zone
    sic_zone = (T_arr >= ACHESON["T_sic_min_C"]) & (T_arr <= ACHESON["T_sic_max_C"])
    yield_fraction = ACHESON["yield_fraction"]

    # Energy
    energy_kWh_per_kg = ACHESON["energy_kWh_per_kg_SiC"]
    total_power_kW = current_A**2 * 1e-5 * ACHESON["furnace"]["length_m"] / \
                     (np.pi * ACHESON["furnace"]["core_radius_m"]**2) / 1000

    # Mass balance
    kg_SiC_per_cycle = total_power_kW * cycle_h / energy_kWh_per_kg * yield_fraction
    n_wafers_equivalent = kg_SiC_per_cycle / ACHESON["kg_SiC_per_wafer"]

    # CO₂ from reaction: 2 mol CO per mol SiC → 2×44/40.1 = 2.19 kg CO₂/kg SiC
    co2_per_kg_sic = 2 * 44.01 / 40.10
    co2_process_kg = kg_SiC_per_cycle * co2_per_kg_sic

    # Equilibrium T
    T_eq = equilibrium_temperature()

    return {
        "current_A": current_A,
        "cycle_hours": cycle_h,
        "temperature_field": T_field,
        "T_max_C": T_field["T_max_C"],
        "T_center_C": T_field["T_center_C"],
        "sic_zone_fraction": T_field["sic_zone_fraction"],
        "yield_fraction": yield_fraction,
        "kg_SiC_per_cycle": round(kg_SiC_per_cycle, 1),
        "wafers_equivalent": round(n_wafers_equivalent, 1),
        "energy_kWh_per_kg_SiC": energy_kWh_per_kg,
        "total_power_kW": round(total_power_kW, 1),
        "total_energy_kWh": round(total_power_kW * cycle_h, 0),
        "co2_process_kg": round(co2_process_kg, 1),
        "co2_per_kg_SiC": round(co2_per_kg_sic, 2),
        "equilibrium_T_C": round(T_eq, 0),
        "gibbs_at_2000C_kJ": round(gibbs_energy(2000) / 1000, 1),
    }
