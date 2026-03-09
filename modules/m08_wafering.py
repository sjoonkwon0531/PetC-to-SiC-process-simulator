"""
Module M8: Wafering and CMP
==============================
Wire sawing yield and Chemical Mechanical Planarization.

Wire saw: n_wafers = ⌊L / (t_wafer + w_kerf)⌋
Preston equation: MRR = k_p · P · V
Roughness: Ra(t) = (Ra₀ − Ra∞) exp(−k·t) + Ra∞
"""

import numpy as np
from typing import Dict, Optional
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import WAFERING


def kerf_width_mm() -> float:
    """Kerf = wire_diameter + 2 × abrasive_size"""
    return WAFERING["wire_diameter_mm"] + 2 * WAFERING["abrasive_size_mm"]


def wire_saw_yield(
    boule_length_mm: float,
    wafer_thickness_mm: float = None,
) -> Dict:
    """
    Wire sawing yield calculation.
    n = ⌊L / (t_wafer + w_kerf)⌋
    """
    t_w = wafer_thickness_mm or WAFERING["wafer_thickness_mm"]
    w_k = kerf_width_mm()
    pitch = t_w + w_k

    n_wafers = int(boule_length_mm / pitch)
    material_used = n_wafers * t_w
    kerf_loss = n_wafers * w_k
    utilization = material_used / boule_length_mm if boule_length_mm > 0 else 0

    return {
        "boule_length_mm": boule_length_mm,
        "wafer_thickness_mm": t_w,
        "kerf_width_mm": round(w_k, 3),
        "pitch_mm": round(pitch, 3),
        "n_wafers": n_wafers,
        "material_used_mm": round(material_used, 2),
        "kerf_loss_mm": round(kerf_loss, 2),
        "utilization_pct": round(utilization * 100, 1),
        "kerf_loss_pct": round((1 - utilization) * 100, 1),
    }


def preston_mrr(
    slurry: str = "SiC_specific",
    pressure_kPa: float = None,
    velocity_m_s: float = None,
) -> float:
    """
    Material Removal Rate (MRR) via Preston equation.
    MRR = k_p · P · V  [m/s]
    """
    P = pressure_kPa or WAFERING["default_pressure_kPa"]
    V = velocity_m_s or WAFERING["default_velocity_m_s"]

    kp = WAFERING["slurry_systems"][slurry]["kp_m2_N"]
    P_Pa = P * 1000  # kPa → Pa

    return kp * P_Pa * V  # m/s


def cmp_roughness_evolution(
    slurry: str = "SiC_specific",
    time_min: float = 120,
    n_points: int = 200,
) -> Dict:
    """
    Surface roughness evolution during CMP.
    Ra(t) = (Ra₀ − Ra∞) exp(−k·t) + Ra∞
    """
    Ra0 = WAFERING["initial_roughness_nm"]
    Ra_inf = WAFERING["target_roughness_nm"]
    k = WAFERING["slurry_systems"][slurry]["roughness_rate_per_min"]

    t_arr = np.linspace(0, time_min, n_points)
    Ra_arr = (Ra0 - Ra_inf) * np.exp(-k * t_arr) + Ra_inf

    # Time to reach target
    if k > 0:
        # Ra(t) ≤ target → t ≥ −ln((target−Ra∞)/(Ra₀−Ra∞)) / k
        ratio = max(1e-10, (WAFERING["target_roughness_nm"] * 1.1 - Ra_inf) / (Ra0 - Ra_inf))
        t_target = -np.log(ratio) / k
    else:
        t_target = float("inf")

    return {
        "slurry": slurry,
        "time_min": t_arr.tolist(),
        "roughness_nm": Ra_arr.tolist(),
        "initial_roughness_nm": Ra0,
        "target_roughness_nm": WAFERING["target_roughness_nm"],
        "final_roughness_nm": round(float(Ra_arr[-1]), 3),
        "time_to_target_min": round(t_target, 1),
        "mrr_m_s": preston_mrr(slurry),
    }


def simulate_wafering(
    boule_length_mm: float = 20,
    slurry: str = "SiC_specific",
    cmp_time_min: float = 120,
    wafer_size_mm: int = 150,
) -> Dict:
    """
    Full wafering simulation: wire saw + CMP.
    """
    saw = wire_saw_yield(boule_length_mm)
    cmp = cmp_roughness_evolution(slurry, cmp_time_min)

    # Energy per wafer
    energy_per_wafer = WAFERING["energy_kWh_per_wafer"]
    total_energy = energy_per_wafer * saw["n_wafers"]

    # Water consumption
    water_per_wafer = WAFERING["water_L_per_wafer"]
    total_water = water_per_wafer * saw["n_wafers"]

    # Wafer area
    diameter_m = wafer_size_mm / 1000
    area_cm2 = np.pi * (diameter_m * 100 / 2)**2

    return {
        "wire_saw": saw,
        "cmp": {
            "slurry": slurry,
            "time_min": cmp_time_min,
            "final_roughness_nm": cmp["final_roughness_nm"],
            "time_to_target_min": cmp["time_to_target_min"],
            "mrr_nm_s": round(cmp["mrr_m_s"] * 1e9, 3),
        },
        "wafer_size_mm": wafer_size_mm,
        "wafer_area_cm2": round(area_cm2, 1),
        "n_wafers": saw["n_wafers"],
        "energy_per_wafer_kWh": energy_per_wafer,
        "total_energy_kWh": round(total_energy, 1),
        "water_per_wafer_L": water_per_wafer,
        "total_water_L": round(total_water, 0),
        "epi_ready": cmp["final_roughness_nm"] <= WAFERING["target_roughness_nm"] * 1.1,
    }


def compare_slurries(time_min: float = 120) -> Dict:
    """Compare CMP performance across all slurry systems."""
    results = {}
    for slurry in WAFERING["slurry_systems"]:
        cmp = cmp_roughness_evolution(slurry, time_min)
        results[slurry] = {
            "mrr_nm_s": round(cmp["mrr_m_s"] * 1e9, 3),
            "time_to_target_min": cmp["time_to_target_min"],
            "final_roughness_nm": cmp["final_roughness_nm"],
        }
    return results
