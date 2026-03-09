"""
SiC Digital Twin — Centralized Configuration
==============================================
All physical constants, material properties, process parameters,
and economic data for the Petrol-C → SiC MOSFET value chain.

Based on: P2 CChemE manuscript (Kwon et al., 2026)
~300 parameters organized by module.
"""

import numpy as np

# ============================================================
# PHYSICAL CONSTANTS
# ============================================================
R_GAS = 8.314          # J/(mol·K)
BOLTZMANN = 1.381e-23  # J/K
AVOGADRO = 6.022e23    # 1/mol
STEFAN_BOLTZMANN = 5.67e-8  # W/(m²·K⁴)

# ============================================================
# M1: FEEDSTOCK CHARACTERIZATION
# ============================================================
# Impurity elements tracked throughout the chain
ELEMENTS = ["Fe", "Al", "Ti", "Ca", "V", "Ni", "B", "N", "Si"]

PETRO_COKE_GRADES = {
    "green_coke": {
        "carbon_pct": 88.0,
        "volatile_pct": 12.0,
        "sulfur_ppm": 40_000,
        "price_per_ton": 80,
        "calorific_value_MJ_kg": 32.0,
        "impurities_ppm": {
            "Fe": 500, "Al": 200, "Ti": 100, "Ca": 300,
            "V": 500, "Ni": 200, "B": 10, "N": 200, "Si": 8_303,
        },
    },
    "calcined_coke": {
        "carbon_pct": 98.5,
        "volatile_pct": 0.5,
        "sulfur_ppm": 10_000,
        "price_per_ton": 350,
        "calorific_value_MJ_kg": 30.0,
        "impurities_ppm": {
            "Fe": 300, "Al": 150, "Ti": 80, "Ca": 200,
            "V": 50, "Ni": 100, "B": 8, "N": 150, "Si": 2_965,
        },
    },
    "needle_coke": {
        "carbon_pct": 99.5,
        "volatile_pct": 0.1,
        "sulfur_ppm": 3_000,
        "price_per_ton": 1_500,
        "calorific_value_MJ_kg": 29.0,
        "impurities_ppm": {
            "Fe": 100, "Al": 80, "Ti": 30, "Ca": 50,
            "V": 20, "Ni": 30, "B": 5, "N": 100, "Si": 906,
        },
    },
}

# Purity grades
PURITY_GRADES = {
    "2N": 10_000,   # metallurgical
    "3N": 1_000,
    "4N": 100,
    "5N": 10,       # semiconductor
    "6N": 1,        # ultra-semiconductor
}

# ============================================================
# M2: ACID LEACHING — Shrinking Core Model
# ============================================================
ACID_LEACH = {
    "particle_density_kg_m3": 1_600,
    "default_particle_radius_m": 1e-4,  # 100 μm
    "acid_systems": {
        "HCl": {
            "D0_m2_s": 1.2e-9,
            "Ea_J_mol": 20_000,
            "concentration_mol_m3": 2_000,  # 2 M
            "removal_efficiency": {
                "Fe": 0.90, "Al": 0.85, "Ti": 0.70, "Ca": 0.95,
                "V": 0.80, "Ni": 0.75, "B": 0.10, "N": 0.05, "Si": 0.30,
            },
        },
        "HF": {
            "D0_m2_s": 1.5e-9,
            "Ea_J_mol": 18_000,
            "concentration_mol_m3": 1_500,
            "removal_efficiency": {
                "Fe": 0.70, "Al": 0.80, "Ti": 0.85, "Ca": 0.60,
                "V": 0.50, "Ni": 0.55, "B": 0.30, "N": 0.05, "Si": 0.95,
            },
        },
        "HNO3": {
            "D0_m2_s": 1.0e-9,
            "Ea_J_mol": 22_000,
            "concentration_mol_m3": 2_500,
            "removal_efficiency": {
                "Fe": 0.95, "Al": 0.70, "Ti": 0.60, "Ca": 0.85,
                "V": 0.90, "Ni": 0.85, "B": 0.05, "N": 0.30, "Si": 0.20,
            },
        },
        "HCl_HF_mix": {
            "D0_m2_s": 1.3e-9,
            "Ea_J_mol": 19_000,
            "concentration_mol_m3": 1_800,
            "removal_efficiency": {
                "Fe": 0.95, "Al": 0.90, "Ti": 0.85, "Ca": 0.90,
                "V": 0.85, "Ni": 0.80, "B": 0.25, "N": 0.05, "Si": 0.70,
            },
        },
    },
    "default_temperature_C": 80,
    "default_time_s": 7_200,  # 2 hours
    "Cp_J_kgK": 1_200,
    "heat_loss_fraction": 0.10,
    "electric_energy_ratio": 0.85,  # 15% savings vs steam
}

# ============================================================
# M3: HALOGEN PURIFICATION
# ============================================================
HALOGEN_PURIFY = {
    "gas_types": {
        "Cl2": {
            "temp_range_C": (1_500, 2_000),
            "default_temp_C": 1_800,
            "energy_kWh_per_kg": 15,
            "default_pressure_bar": 1.0,
        },
        "HCl": {
            "temp_range_C": (1_200, 1_800),
            "default_temp_C": 1_500,
            "energy_kWh_per_kg": 12,
            "default_pressure_bar": 1.0,
        },
    },
    # Gibbs free energy: ΔG = ΔH − T·ΔS
    # Kinetic rate: r = A·exp(−Ea/RT)·P_Cl2^α·(1−X)^β
    "metal_chloride_thermo": {
        "Fe":  {"dH": -247_000, "dS": -80,  "Ea": 120_000, "A": 1e5,  "alpha": 1.0, "beta": 1.0, "bp_C": 316},
        "Al":  {"dH": -571_000, "dS": -120, "Ea": 150_000, "A": 5e5,  "alpha": 1.0, "beta": 1.0, "bp_C": 180},
        "Ti":  {"dH": -674_000, "dS": -150, "Ea": 180_000, "A": 1e6,  "alpha": 1.0, "beta": 1.0, "bp_C": 136},
        "Ca":  {"dH": -400_000, "dS": -100, "Ea": 140_000, "A": 3e5,  "alpha": 1.0, "beta": 1.0, "bp_C": 1935},
        "V":   {"dH": -406_000, "dS": -110, "Ea": 160_000, "A": 8e5,  "alpha": 1.0, "beta": 1.0, "bp_C": 148},
        "Ni":  {"dH": -174_000, "dS": -60,  "Ea": 200_000, "A": 1e7,  "alpha": 1.0, "beta": 1.0, "bp_C": 973},
        "B":   {"dH": -389_000, "dS": -100, "Ea": 280_000, "A": 1e8,  "alpha": 1.5, "beta": 1.0, "bp_C": 12.6},
        "N":   {"dH": -200_000, "dS": -70,  "Ea": 250_000, "A": 5e7,  "alpha": 1.0, "beta": 0.5, "bp_C": -196},
        "Si":  {"dH": -572_000, "dS": -130, "Ea": 130_000, "A": 2e5,  "alpha": 1.0, "beta": 1.0, "bp_C": 57.6},
    },
    "surface_area_coeff": 0.5,
    "h_conv_W_m2K": 10,
    "insulation_factor": 0.3,
    "default_time_s": 3_600,
    "electric_energy_ratio": 1.0,  # already electric
}

# ============================================================
# M4: THERMAL TREATMENT
# ============================================================
THERMAL_TREATMENT = {
    # Pyrolysis kinetics: dα/dt = A·exp(−Ea/RT)·(1−α)^n
    "pyrolysis": {
        "A": 1e12,       # s⁻¹
        "Ea": 180_000,   # J/mol
        "n": 1.5,
    },
    # Avrami (JMAK): X = 1 − exp(−k(T)·t^n)
    "avrami": {
        "k0": 1e6,       # s⁻¹
        "Ea": 300_000,   # J/mol
        "n": 2.5,        # Avrami exponent (nucleation+growth)
    },
    # Heat conduction (spherical, 1D radial Fourier)
    "particle": {
        "rho_kg_m3": 1_600,
        "Cp_J_kgK": 1_200,
        "k_W_mK": 5.0,
        "radius_m": 5e-3,   # 5 mm
        "n_radial_nodes": 20,
    },
    "default_temp_C": 1_400,
    "default_ramp_rate_C_per_min": 5,
    "default_hold_time_s": 3_600,
    "electric_energy_ratio": 0.70,  # microwave: 30% savings
}

# ============================================================
# M5: ACHESON SiC SYNTHESIS
# ============================================================
ACHESON = {
    # SiO₂ + 3C → SiC + 2CO, ΔH = +618.5 kJ/mol
    "delta_H_J_mol": 618_500,
    # ΔG°(T) = 598000 − 324·T [J/mol, T in K]
    "gibbs_a": 598_000,
    "gibbs_b": 324,
    # Reaction rate: r = k0·exp(−Ea/RT)·a_SiO2·x_C^n
    "k0": 1e8,
    "Ea_J_mol": 250_000,
    "reaction_order_C": 3,
    "T_min_reaction_C": 1_500,
    # Furnace geometry (cylindrical)
    "furnace": {
        "length_m": 4.0,
        "radius_m": 0.8,
        "core_radius_m": 0.1,
        "n_radial_nodes": 50,
    },
    # Core (graphite resistor)
    "core": {
        "resistivity_ohm_m": 1e-5,
        "alpha_T_per_K": 5e-4,
    },
    # Charge mix properties
    "charge": {
        "rho_kg_m3": 1_200,
        "Cp_J_kgK": 1_000,
        "k_W_mK": 2.0,
        "porosity": 0.40,
        "SiO2_fraction": 0.60,
        "C_fraction": 0.40,
    },
    # SiC formation zone
    "T_sic_min_C": 1_800,
    "T_sic_max_C": 2_700,
    # Performance
    "yield_fraction": 0.35,
    "energy_kWh_per_kg_SiC": 8.5,
    "cycle_hours": 36,
    "kg_SiC_per_wafer": 3.6,    # powder input per 150mm wafer
    "CO2_per_mol_SiC_kg": 0.088 / 0.0401,  # 2 mol CO₂ / mol SiC
    "electric_energy_ratio": 1.0,  # already electric
}

# ============================================================
# M6: SUBLIMATION PURIFICATION
# ============================================================
SUBLIMATION = {
    "evap_coefficient": 0.5,
    # SiC vapor species: ln(P/Pa) = A − B/T
    "vapor_species": {
        "Si":   {"A": 27.2, "B": 52_800, "M_g_mol": 28.09},
        "Si2C": {"A": 30.1, "B": 63_400, "M_g_mol": 68.18},
        "SiC2": {"A": 29.5, "B": 60_100, "M_g_mol": 64.13},
    },
    # Burton–Prim–Slichter impurity segregation
    "partition_coefficients_k0": {
        "Fe": 1e-4, "Al": 5e-3, "Ti": 1e-3, "Ca": 5e-4,
        "V": 2e-4,  "Ni": 8e-6, "B": 0.8,   "N": 0.5, "Si": 0.1,
    },
    "boundary_layer_m": 1e-4,
    "diffusivity_m2_s": 5e-9,
    # Energy: E = E_base · (T/T_ref)^4 · m · t
    "E_base_kWh_per_kg_h": 25,
    "T_ref_K": 2_473.15,  # 2200°C
    "default_temp_C": 2_200,
    "default_passes": 3,
    "default_time_per_pass_s": 7_200,  # 2 hours
    "default_pressure_mbar": 10,
    "mass_loss_per_pass_fraction": 0.022,  # ~6.7% total for 3 passes
    "electric_energy_ratio": 0.90,  # induction vs resistance
}

# ============================================================
# M7: PVT CRYSTAL GROWTH
# ============================================================
PVT_GROWTH = {
    "T_source_C": 2_200,
    "T_seed_C": 2_100,
    "default_delta_T_C": 100,
    "default_pressure_mbar": 20,
    "default_Ar_flow_sccm": 50,
    "source_seed_distance_m": 0.03,
    # Growth rate: v = v_pf·ΔT + v_P·(P − 20)
    "v_pf_mm_per_h_K": 0.02,
    "v_P_mm_per_h_mbar": -0.005,
    # Stefan–Maxwell binary diffusivities at 2200°C, 20 mbar
    "diffusivities_m2_s": {
        "Si_Ar":   5e-4,
        "Si2C_Ar": 3e-4,
        "SiC2_Ar": 3.5e-4,
    },
    "D_T_exponent": 1.75,  # D ∝ T^1.75
    # 4H-SiC mechanical properties
    "sic_4H": {
        "E_GPa": 448,
        "alpha_CTE_per_K": 4.3e-6,
        "nu_poisson": 0.21,
        "k_thermal_W_mK": 490,
        "density_kg_m3": 3_210,
    },
    # Defect correlations
    "BPD_base_per_cm2": 100,
    "v_ref_mm_h": 0.2,
    "sigma_ref_MPa": 10,
    "BPD_v_exponent": 1.5,
    "BPD_sigma_exponent": 2.0,
    "TSD_fraction_of_BPD": 0.1,
    "MP_base_per_cm2": 0.1,
    # Wafer sizes
    "wafer_sizes_mm": {
        150: {"power_kW": 50, "campaign_h_range": (100, 168)},
        200: {"power_kW": 80, "campaign_h_range": (120, 200)},
    },
    "default_wafer_size_mm": 150,
    "default_boule_length_mm": 20,
    "default_campaign_h": 120,
    "electric_energy_ratio": 0.95,  # induction already, minor gain
}

# ============================================================
# M8: WAFERING AND CMP
# ============================================================
WAFERING = {
    "wafer_thickness_mm": 0.35,
    "wire_diameter_mm": 0.12,
    "abrasive_size_mm": 0.015,
    # kerf = wire + 2×abrasive
    "slurry_systems": {
        "alumina":          {"kp_m2_N": 1e-13,  "roughness_rate_per_min": 0.02},
        "colloidal_silica":  {"kp_m2_N": 3e-14,  "roughness_rate_per_min": 0.05},
        "diamond":           {"kp_m2_N": 5e-13,  "roughness_rate_per_min": 0.01},
        "SiC_specific":      {"kp_m2_N": 2e-14,  "roughness_rate_per_min": 0.03},
    },
    "default_pressure_kPa": 30,
    "default_velocity_m_s": 1.5,
    "initial_roughness_nm": 200,
    "target_roughness_nm": 0.5,
    "water_L_per_wafer": 2_000,
    "energy_kWh_per_wafer": 13,
    "electric_energy_ratio": 1.0,  # already electric
}

# ============================================================
# M9: SiC POWER DEVICE PERFORMANCE
# ============================================================
DEVICE = {
    "materials": {
        "Si": {
            "bandgap_eV": 1.12,
            "E_breakdown_MV_cm": 0.3,
            "k_thermal_W_mK": 150,
            "mu_cm2_Vs": 1_400,
            "v_sat_cm_s": 1e7,
            "T_max_C": 150,
            "eps_r": 11.7,
        },
        "4H-SiC": {
            "bandgap_eV": 3.26,
            "E_breakdown_MV_cm": 2.8,   # theoretical
            "E_breakdown_derated_MV_cm": 2.0,  # practical
            "k_thermal_W_mK": 490,
            "mu_cm2_Vs": 900,
            "v_sat_cm_s": 2e7,
            "T_max_C": 500,
            "eps_r": 9.7,
        },
        "GaN": {
            "bandgap_eV": 3.39,
            "E_breakdown_MV_cm": 3.3,
            "k_thermal_W_mK": 130,
            "mu_cm2_Vs": 2_000,
            "v_sat_cm_s": 2.5e7,
            "T_max_C": 400,
            "eps_r": 9.0,
        },
    },
    # MOSFET parameters
    "mosfet": {
        "Si_IGBT":  {"Ron_mohm": 50,  "t_on_ns": 200, "t_off_ns": 300, "cost_usd": 20},
        "SiC_MOSFET": {"Ron_mohm": 25,  "t_on_ns": 20,  "t_off_ns": 30,  "cost_usd": 130},
        "GaN_HEMT":   {"Ron_mohm": 30,  "t_on_ns": 5,   "t_off_ns": 8,   "cost_usd": 80},
    },
    # AIDC power system
    "aidc": {
        "racks": 1_000,
        "power_per_rack_kW": 40,
        "psu_efficiency_Si": 0.94,
        "psu_efficiency_SiC": 0.98,
        "electricity_cost_per_kWh": 0.08,
        "hours_per_year": 8_760,
    },
    "die_thickness_um": 350,
}

# ============================================================
# M10: LCA AND TECHNO-ECONOMICS
# ============================================================
LCA_ECON = {
    # Grid emission factors (kg CO₂/kWh) — IEA 2023
    "emission_factors": {
        "Saudi_gas":    0.55,
        "Saudi_solar":  0.04,
        "Saudi_hybrid": 0.30,
        "USA":          0.39,
        "EU":           0.23,
        "China":        0.58,
        "Japan":        0.45,
    },
    # Electrification scenario multipliers
    "scenario_multipliers": {
        "current_grid": 1.0,
        "grid_2030":    0.7,
        "direct_solar":  0.05,
    },
    # Regional electricity costs ($/kWh)
    "electricity_costs": {
        "Saudi_solar":  0.015,
        "Saudi_gas":    0.048,
        "USA":          0.08,
        "EU":           0.12,
        "China":        0.065,
        "Japan":        0.15,
        "Singapore":    0.10,
    },
    # COGS defaults ($/wafer) — Saudi baseline
    "cogs_defaults": {
        "raw_materials": 15,
        "energy":        80,
        "equipment":     120,
        "labor":         30,
        "consumables":   25,
        "overhead":      20,
    },
    # Regional multipliers
    "regional_multipliers": {
        "Saudi_Arabia": {"energy": 1.00, "labor": 1.00, "capex": 1.10},
        "USA":          {"energy": 1.56, "labor": 2.50, "capex": 1.30},
        "EU":           {"energy": 2.50, "labor": 3.00, "capex": 1.40},
        "China":        {"energy": 1.21, "labor": 0.40, "capex": 0.80},
        "Japan":        {"energy": 2.00, "labor": 2.80, "capex": 1.50},
    },
    # NPV/IRR analysis
    "npv_params": {
        "capex_usd": 500_000_000,
        "wafers_per_year": 100_000,
        "wafer_price_usd": 800,
        "project_years": 15,
        "discount_rate": 0.10,
    },
    # Process CO₂ from Acheson (irreducible)
    "acheson_CO2_kg_per_wafer": 7.9,
    # Water (desalination cost in arid regions)
    "desal_cost_per_m3": 1.0,
}

# ============================================================
# ELECTRIFICATION OPTIONS (all stages)
# ============================================================
ELECTRIFICATION_OPTIONS = {
    "acid_leaching":       {"conventional": "steam_heated",    "electric": "electric_heater",   "energy_ratio": 0.85},
    "halogen_purification":{"conventional": "resistance",      "electric": "induction",         "energy_ratio": 1.00},
    "thermal_treatment":   {"conventional": "gas_fired",       "electric": "microwave",         "energy_ratio": 0.70},
    "acheson_synthesis":   {"conventional": "resistance",      "electric": "electric_arc",      "energy_ratio": 1.00},
    "sublimation":         {"conventional": "resistance",      "electric": "induction",         "energy_ratio": 0.90},
    "pvt_growth":          {"conventional": "induction_RF",    "electric": "advanced_induction", "energy_ratio": 0.95},
    "wafering":            {"conventional": "mechanical",      "electric": "ultrasonic",        "energy_ratio": 0.95},
    "cmp":                 {"conventional": "standard_CMP",    "electric": "ECMP",              "energy_ratio": 0.90},
    "epitaxy":             {"conventional": "CVD_standard",    "electric": "CVD_optimized",     "energy_ratio": 0.85},
}

# ============================================================
# DISPLAY / UI SETTINGS
# ============================================================
UI = {
    "app_title": "SiC Digital Twin — Petrol-C to MOSFET",
    "app_icon": "⚡",
    "color_scheme": {
        "primary": "#1976D2",
        "success": "#4CAF50",
        "warning": "#FF9800",
        "error":   "#F44336",
        "bg":      "#f5f5f5",
        "panel":   "#ffffff",
    },
    "stage_names": [
        "M1: Feedstock",
        "M2: Acid Leach",
        "M3: Halogen Purify",
        "M4: Thermal Treat",
        "M5: Acheson Synthesis",
        "M6: Sublimation",
        "M7: PVT Growth",
        "M8: Wafer/CMP",
        "M9: Device",
        "M10: Economics",
    ],
    "stage_colors": [
        "#8BC34A", "#4CAF50", "#009688", "#00BCD4",
        "#2196F3", "#3F51B5", "#673AB7", "#9C27B0",
        "#E91E63", "#F44336",
    ],
}
