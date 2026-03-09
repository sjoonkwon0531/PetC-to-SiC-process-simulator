"""
Module M4: Thermal Treatment
==============================
Volatile removal (pyrolysis) and carbon structure ordering (graphitization).

Pyrolysis: dα/dt = A exp(−E_a/RT) (1−α)^n
Avrami (JMAK): X = 1 − exp(−k(T)·t^n)
Heat conduction: 1D radial Fourier in spherical coordinates
"""

import numpy as np
from typing import Dict, Optional, List, Tuple
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import THERMAL_TREATMENT, R_GAS


def pyrolysis_rate(alpha: float, T_C: float) -> float:
    """
    Pyrolysis kinetics: dα/dt = A exp(−E_a/RT) (1−α)^n
    """
    cfg = THERMAL_TREATMENT["pyrolysis"]
    T_K = T_C + 273.15
    k = cfg["A"] * np.exp(-cfg["Ea"] / (R_GAS * T_K))
    return k * max(0, (1 - alpha))**cfg["n"]


def avrami_crystallinity(t_s: float, T_C: float) -> float:
    """
    Avrami (JMAK) equation for carbon crystallinity.
    X(t) = 1 − exp(−k(T)·t^n)
    k(T) = k_0 exp(−E_a/RT)
    """
    cfg = THERMAL_TREATMENT["avrami"]
    T_K = T_C + 273.15
    k = cfg["k0"] * np.exp(-cfg["Ea"] / (R_GAS * T_K))
    n = cfg["n"]
    return 1 - np.exp(-k * t_s**n)


def temperature_profile(
    T_target_C: float,
    ramp_rate_C_per_min: float = None,
    hold_time_s: float = None,
    dt: float = 10.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate ramp-and-hold temperature profile.

    Returns (time_array, temperature_array) in seconds and °C.
    """
    ramp_rate = ramp_rate_C_per_min or THERMAL_TREATMENT["default_ramp_rate_C_per_min"]
    hold_time = hold_time_s or THERMAL_TREATMENT["default_hold_time_s"]

    T_start = 25.0  # ambient
    dT = T_target_C - T_start
    ramp_time_s = dT / (ramp_rate / 60)  # convert C/min to C/s

    # Ramp phase
    t_ramp = np.arange(0, ramp_time_s, dt)
    T_ramp = T_start + (ramp_rate / 60) * t_ramp

    # Hold phase
    t_hold = np.arange(ramp_time_s, ramp_time_s + hold_time, dt)
    T_hold = np.full_like(t_hold, T_target_C)

    t_all = np.concatenate([t_ramp, t_hold])
    T_all = np.concatenate([T_ramp, T_hold])

    return t_all, T_all


def simulate_pyrolysis(
    T_C: float = None,
    hold_time_s: float = None,
    dt: float = 1.0,
) -> Dict:
    """
    Simulate pyrolysis conversion over time.

    Returns dict with time array, conversion array, and final conversion.
    """
    T_C = T_C or THERMAL_TREATMENT["default_temp_C"]
    hold_time_s = hold_time_s or THERMAL_TREATMENT["default_hold_time_s"]

    t_arr, T_arr = temperature_profile(T_C, hold_time_s=hold_time_s, dt=dt)

    alpha = 0.0
    alphas = [0.0]

    for i in range(1, len(t_arr)):
        rate = pyrolysis_rate(alpha, T_arr[i])
        alpha = min(1.0, alpha + rate * dt)
        alphas.append(alpha)

    alphas = np.array(alphas)

    return {
        "temperature_C": T_C,
        "hold_time_s": hold_time_s,
        "time_s": t_arr.tolist(),
        "temperature_profile_C": T_arr.tolist(),
        "conversion": alphas.tolist(),
        "final_conversion": round(float(alphas[-1]), 4),
        "volatile_removal_pct": round(float(alphas[-1]) * 100, 1),
    }


def simulate_crystallinity(
    T_C: float = None,
    hold_time_s: float = None,
    n_points: int = 200,
) -> Dict:
    """
    Simulate Avrami crystallinity evolution at constant temperature.
    """
    T_C = T_C or THERMAL_TREATMENT["default_temp_C"]
    hold_time_s = hold_time_s or THERMAL_TREATMENT["default_hold_time_s"]

    t_arr = np.linspace(0, hold_time_s, n_points)
    X_arr = np.array([avrami_crystallinity(t, T_C) for t in t_arr])

    return {
        "temperature_C": T_C,
        "hold_time_s": hold_time_s,
        "time_s": t_arr.tolist(),
        "crystallinity": X_arr.tolist(),
        "final_crystallinity": round(float(X_arr[-1]), 4),
    }


def solve_heat_conduction(
    T_surface_C: float,
    time_s: float = 600,
    n_nodes: int = None,
) -> Dict:
    """
    1D radial Fourier equation in spherical coordinates.

    ρ Cp ∂T/∂t = (1/r²) ∂/∂r (r² k ∂T/∂r)

    Explicit finite differences with adaptive time stepping.
    """
    cfg = THERMAL_TREATMENT["particle"]
    n_nodes = n_nodes or cfg["n_radial_nodes"]

    R = cfg["radius_m"]
    rho = cfg["rho_kg_m3"]
    Cp = cfg["Cp_J_kgK"]
    k = cfg["k_W_mK"]
    alpha_diff = k / (rho * Cp)

    dr = R / n_nodes
    dt_max = 0.4 * dr**2 / alpha_diff
    dt = min(dt_max, 0.5)

    r = np.linspace(dr/2, R - dr/2, n_nodes)
    T = np.full(n_nodes, 25.0 + 273.15)  # initial ambient (K)
    T_surf_K = T_surface_C + 273.15

    n_steps = int(time_s / dt)
    T_history = [T.copy()]
    time_points = [0.0]

    for step in range(1, n_steps + 1):
        T_new = T.copy()
        for i in range(1, n_nodes - 1):
            d2T_dr2 = (T[i+1] - 2*T[i] + T[i-1]) / dr**2
            dT_dr = (T[i+1] - T[i-1]) / (2 * dr)
            laplacian = d2T_dr2 + (2 / r[i]) * dT_dr
            T_new[i] = T[i] + alpha_diff * dt * laplacian

        # Boundary conditions
        T_new[0] = T_new[1]        # symmetry at center
        T_new[-1] = T_surf_K       # surface = furnace T

        T = T_new

        if step % max(1, n_steps // 50) == 0:
            T_history.append(T.copy())
            time_points.append(step * dt)

    return {
        "radius_m": r.tolist(),
        "time_points_s": time_points,
        "temperature_profiles_K": [th.tolist() for th in T_history],
        "center_T_C": round(float(T[0]) - 273.15, 1),
        "surface_T_C": round(float(T[-1]) - 273.15, 1),
        "equilibration_time_s": round(time_s, 1),
    }


def simulate_thermal(
    T_C: float = None,
    hold_time_s: float = None,
    mass_kg: float = 1.0,
) -> Dict:
    """
    Full thermal treatment simulation combining pyrolysis + crystallinity.
    """
    T_C = T_C or THERMAL_TREATMENT["default_temp_C"]
    hold_time_s = hold_time_s or THERMAL_TREATMENT["default_hold_time_s"]

    pyrolysis = simulate_pyrolysis(T_C, hold_time_s)
    crystallinity = simulate_crystallinity(T_C, hold_time_s)

    # Energy estimate
    Cp = THERMAL_TREATMENT["particle"]["Cp_J_kgK"]
    dT = T_C - 25
    energy_J = mass_kg * Cp * dT * 1.3  # 30% losses
    energy_kWh = energy_J / 3.6e6

    return {
        "temperature_C": T_C,
        "hold_time_s": hold_time_s,
        "pyrolysis": pyrolysis,
        "crystallinity": crystallinity,
        "volatile_removal_pct": pyrolysis["volatile_removal_pct"],
        "final_crystallinity": crystallinity["final_crystallinity"],
        "energy_kWh": round(energy_kWh, 2),
        "energy_kWh_per_kg": round(energy_kWh / mass_kg, 2),
        "electric_energy_kWh": round(energy_kWh * THERMAL_TREATMENT["electric_energy_ratio"], 2),
    }
