"""
Module M9: SiC Power Device Performance
==========================================
BFOM, MOSFET losses, AIDC power savings, thermal analysis.

Baliga FOM: BFOM = ε_r ε₀ μ E_c³
Conduction: P_cond = I²·R_on
Switching: P_sw = ½ V·I·(t_on + t_off)·f_sw
"""

import numpy as np
from typing import Dict, Optional
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DEVICE

EPS_0 = 8.854e-12  # F/m


def baliga_fom(material: str = "4H-SiC", use_derated: bool = True) -> Dict:
    """
    Baliga Figure of Merit.
    BFOM = ε_r · ε₀ · μ · E_c³

    Returns BFOM and ratio to Si.
    """
    mat = DEVICE["materials"][material]
    si = DEVICE["materials"]["Si"]

    if use_derated and "E_breakdown_derated_MV_cm" in mat:
        Ec = mat["E_breakdown_derated_MV_cm"]
    else:
        Ec = mat["E_breakdown_MV_cm"]

    Ec_si = si["E_breakdown_MV_cm"]

    # Convert MV/cm → V/m for calculation, but ratio is unit-independent
    bfom = mat["eps_r"] * EPS_0 * mat["mu_cm2_Vs"] * (Ec * 1e6)**3
    bfom_si = si["eps_r"] * EPS_0 * si["mu_cm2_Vs"] * (Ec_si * 1e6)**3

    return {
        "material": material,
        "BFOM": bfom,
        "BFOM_ratio_to_Si": round(bfom / bfom_si, 1),
        "E_c_MV_cm": Ec,
        "mu_cm2_Vs": mat["mu_cm2_Vs"],
        "eps_r": mat["eps_r"],
        "derated": use_derated,
    }


def compare_materials() -> Dict:
    """Compare BFOM across all materials."""
    results = {}
    for mat in DEVICE["materials"]:
        results[mat] = baliga_fom(mat)
    return results


def mosfet_losses(
    device: str = "SiC_MOSFET",
    V_DS: float = 800,
    I_D: float = 20,
    f_sw_kHz: float = 100,
) -> Dict:
    """
    MOSFET power loss decomposition.

    P_cond = I² · R_on
    P_sw = ½ · V · I · (t_on + t_off) · f_sw
    η = P_out / (P_out + P_loss)
    """
    cfg = DEVICE["mosfet"][device]
    R_on = cfg["Ron_mohm"] / 1000  # mΩ → Ω
    t_on = cfg["t_on_ns"] * 1e-9
    t_off = cfg["t_off_ns"] * 1e-9
    f_sw = f_sw_kHz * 1000

    P_cond = I_D**2 * R_on
    P_sw = 0.5 * V_DS * I_D * (t_on + t_off) * f_sw
    P_total = P_cond + P_sw
    P_out = V_DS * I_D  # simplified
    eta = P_out / (P_out + P_total)

    return {
        "device": device,
        "V_DS_V": V_DS,
        "I_D_A": I_D,
        "f_sw_kHz": f_sw_kHz,
        "P_conduction_W": round(P_cond, 2),
        "P_switching_W": round(P_sw, 2),
        "P_total_W": round(P_total, 2),
        "efficiency_pct": round(eta * 100, 2),
        "R_on_mohm": cfg["Ron_mohm"],
        "cost_usd": cfg["cost_usd"],
    }


def compare_devices(V_DS: float = 800, I_D: float = 20, f_sw_kHz: float = 100) -> Dict:
    """Compare losses across all device types."""
    results = {}
    for dev in DEVICE["mosfet"]:
        results[dev] = mosfet_losses(dev, V_DS, I_D, f_sw_kHz)
    return results


def aidc_power_savings() -> Dict:
    """
    AIDC power savings from Si → SiC PSU replacement.

    1000-rack DC, 40 kW/rack
    Si PSU: 94% → SiC PSU: 98%
    """
    cfg = DEVICE["aidc"]
    total_power_kW = cfg["racks"] * cfg["power_per_rack_kW"]

    # Power loss
    loss_Si = total_power_kW * (1 - cfg["psu_efficiency_Si"])
    loss_SiC = total_power_kW * (1 - cfg["psu_efficiency_SiC"])
    savings_kW = loss_Si - loss_SiC

    # Annual energy
    savings_kWh = savings_kW * cfg["hours_per_year"]
    savings_MWh = savings_kWh / 1000
    cost_savings = savings_kWh * cfg["electricity_cost_per_kWh"]

    # CO₂ reduction (assume US grid: 0.39 kg/kWh)
    co2_reduction_tons = savings_kWh * 0.39 / 1000

    return {
        "total_dc_power_MW": total_power_kW / 1000,
        "racks": cfg["racks"],
        "power_per_rack_kW": cfg["power_per_rack_kW"],
        "Si_efficiency_pct": cfg["psu_efficiency_Si"] * 100,
        "SiC_efficiency_pct": cfg["psu_efficiency_SiC"] * 100,
        "power_savings_kW": round(savings_kW, 0),
        "annual_savings_MWh": round(savings_MWh, 0),
        "annual_cost_savings_usd": round(cost_savings, 0),
        "annual_CO2_reduction_tons": round(co2_reduction_tons, 0),
        "equivalent_homes": round(savings_MWh / 10.5, 0),  # avg US home ~10.5 MWh/yr
    }


def thermal_resistance(material: str = "4H-SiC") -> Dict:
    """
    Die thermal resistance.
    R_th = t_die / (k · A)
    """
    mat = DEVICE["materials"][material]
    t_die = DEVICE["die_thickness_um"] * 1e-6  # μm → m
    k = mat["k_thermal_W_mK"]
    A = 1e-4  # 1 cm² die
    R_th = t_die / (k * A)

    return {
        "material": material,
        "die_thickness_um": DEVICE["die_thickness_um"],
        "k_thermal_W_mK": k,
        "R_th_K_W": round(R_th, 4),
        "T_max_C": mat["T_max_C"],
    }
