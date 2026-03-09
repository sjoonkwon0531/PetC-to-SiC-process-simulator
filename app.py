"""
SiC Digital Twin — Streamlit Application
==========================================
Petrol-C → SiC Wafer → SiC MOSFET
Interactive simulation dashboard with 10 modules.

Run: streamlit run app.py --server.port 8501
"""

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import numpy as np
import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    PETRO_COKE_GRADES, PURITY_GRADES, ELEMENTS, UI,
    ACID_LEACH, HALOGEN_PURIFY, THERMAL_TREATMENT,
    ACHESON, SUBLIMATION, PVT_GROWTH, WAFERING, DEVICE, LCA_ECON,
    ELECTRIFICATION_OPTIONS,
)
from ontology import build_default_ontology
from modules.m01_feedstock import (
    compare_feedstocks, estimate_purification_path, impurity_profile, total_impurity,
)
from modules.m02_acid_leach import (
    single_stage_leach, multi_stage_leach, conversion_vs_time,
    effective_diffusivity, tau_complete, electrification_comparison,
)
from modules.m03_halogen_purify import (
    simulate_halogen, thermodynamic_analysis, gibbs_free_energy,
)
from modules.m04_thermal import (
    simulate_thermal, simulate_pyrolysis, simulate_crystallinity,
    solve_heat_conduction, avrami_crystallinity,
)
from modules.m05_acheson import (
    simulate_acheson, solve_temperature_field, reaction_rate as acheson_rate,
    gibbs_energy, equilibrium_temperature,
)
from modules.m06_sublimation import (
    multi_pass_purification, vapor_pressure_curves, hertz_knudsen_flux,
    total_sublimation_flux,
)
from modules.m07_pvt_growth import (
    simulate_pvt, growth_rate, thermal_stress, defect_density, parametric_sweep,
)
from modules.m08_wafering import (
    simulate_wafering, cmp_roughness_evolution, compare_slurries,
)
from modules.m09_device import (
    baliga_fom, compare_materials, compare_devices, aidc_power_savings,
    thermal_resistance, mosfet_losses,
)
from modules.m10_lca_econ import (
    energy_waterfall, co2_emissions, regional_comparison, npv_irr, gwp_scenarios,
)

# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title=UI["app_title"],
    page_icon=UI["app_icon"],
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# CUSTOM CSS
# ============================================================
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #1a237e 0%, #0d47a1 50%, #01579b 100%);
        padding: 1.5rem 2rem;
        border-radius: 12px;
        margin-bottom: 1.5rem;
        color: white;
    }
    .main-header h1 { margin: 0; font-size: 1.8rem; font-weight: 700; }
    .main-header p { margin: 0.3rem 0 0; opacity: 0.85; font-size: 0.95rem; }
    .kpi-card {
        background: white;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
        border-left: 4px solid;
        text-align: center;
    }
    .kpi-card .value { font-size: 1.6rem; font-weight: 700; color: #1a237e; }
    .kpi-card .label { font-size: 0.8rem; color: #666; margin-top: 0.2rem; }
    .stage-badge {
        display: inline-block;
        padding: 0.2rem 0.6rem;
        border-radius: 12px;
        font-size: 0.75rem;
        font-weight: 600;
        color: white;
        margin: 0.1rem;
    }
    .stTabs [data-baseweb="tab-list"] { gap: 4px; }
    .stTabs [data-baseweb="tab"] {
        padding: 8px 16px;
        border-radius: 8px 8px 0 0;
        font-weight: 600;
    }
    div[data-testid="stMetric"] {
        background: white;
        border-radius: 8px;
        padding: 0.8rem;
        box-shadow: 0 1px 4px rgba(0,0,0,0.06);
    }
</style>
""", unsafe_allow_html=True)

# ============================================================
# HEADER
# ============================================================
st.markdown("""
<div class="main-header">
    <h1>⚡ SiC Digital Twin — Petrol-C to MOSFET</h1>
    <p>Interactive simulation of the complete petroleum coke → SiC wafer → power MOSFET manufacturing chain</p>
</div>
""", unsafe_allow_html=True)


# ============================================================
# SIDEBAR — Global Controls
# ============================================================
with st.sidebar:
    st.markdown("## 🎛️ Global Controls")

    st.markdown("### Feedstock")
    grade = st.selectbox(
        "Coke Grade",
        list(PETRO_COKE_GRADES.keys()),
        index=1,
        format_func=lambda x: x.replace("_", " ").title(),
    )

    st.markdown("### Target Purity")
    target_purity = st.select_slider(
        "Purity Grade",
        options=list(PURITY_GRADES.keys()),
        value="5N",
    )

    st.markdown("### Region")
    region = st.selectbox(
        "Manufacturing Region",
        ["Saudi_Arabia", "USA", "EU", "China", "Japan"],
        index=0,
        format_func=lambda x: x.replace("_", " "),
    )

    st.markdown("### Electrification")
    electrify_all = st.checkbox("Electrify all stages", value=False)
    electrified_stages = []
    if electrify_all:
        electrified_stages = list(ELECTRIFICATION_OPTIONS.keys())
    else:
        with st.expander("Select stages to electrify"):
            for stage in ELECTRIFICATION_OPTIONS:
                if st.checkbox(stage.replace("_", " ").title(), key=f"elec_{stage}"):
                    electrified_stages.append(stage)

    st.markdown("---")
    st.markdown("### Wafer Size")
    wafer_size = st.radio("Diameter (mm)", [150, 200], index=0, horizontal=True)

    st.markdown("---")
    st.markdown(
        f"**Feedstock:** {grade.replace('_',' ').title()}  \n"
        f"**Target:** {target_purity}  \n"
        f"**Region:** {region.replace('_',' ')}  \n"
        f"**Electrified:** {len(electrified_stages)} stages"
    )


# ============================================================
# HELPER FUNCTIONS
# ============================================================
def color_for_stage(i: int) -> str:
    return UI["stage_colors"][i % len(UI["stage_colors"])]


def make_kpi(value, label, color="#1976D2"):
    return f"""
    <div class="kpi-card" style="border-left-color: {color};">
        <div class="value">{value}</div>
        <div class="label">{label}</div>
    </div>
    """


# ============================================================
# RUN FULL CHAIN SIMULATION
# ============================================================
@st.cache_data(show_spinner="Running simulation...")
def run_full_chain(grade, target_purity, region, electrified_stages_tuple, wafer_size):
    """Run the complete Petrol-C → MOSFET simulation chain."""
    electrified_stages = list(electrified_stages_tuple)
    results = {}

    # M1: Feedstock
    feedstock = PETRO_COKE_GRADES[grade]
    imp = feedstock["impurities_ppm"].copy()
    results["m1"] = {
        "grade": grade,
        "impurities": imp,
        "total_ppm": sum(imp.values()),
        "carbon_pct": feedstock["carbon_pct"],
        "price": feedstock["price_per_ton"],
    }

    # M2: Acid Leach (2 stages)
    m2 = multi_stage_leach(imp)
    results["m2"] = m2

    # M3: Halogen
    m3 = simulate_halogen(m2["final_impurities_ppm"], dt=10.0)
    results["m3"] = m3

    # M4: Thermal
    m4 = simulate_thermal()
    results["m4"] = m4

    # M5: Acheson
    m5 = simulate_acheson()
    results["m5"] = m5

    # M6: Sublimation
    m6 = multi_pass_purification(m3["output_impurities_ppm"])
    results["m6"] = m6

    # M7: PVT
    m7 = simulate_pvt(wafer_size_mm=wafer_size)
    results["m7"] = m7

    # M8: Wafering
    m8 = simulate_wafering(m7["boule_length_mm"], wafer_size_mm=wafer_size)
    results["m8"] = m8

    # M9: Device
    results["m9"] = {
        "bfom": baliga_fom(),
        "devices": compare_devices(),
        "aidc": aidc_power_savings(),
    }

    # M10: LCA/Econ
    ew = energy_waterfall(electrified_stages=electrified_stages)
    results["m10"] = {
        "energy": ew,
        "regional": regional_comparison(),
        "npv": npv_irr(region),
        "gwp": gwp_scenarios(),
    }

    return results


results = run_full_chain(
    grade, target_purity, region,
    tuple(electrified_stages), wafer_size,
)

# ============================================================
# TOP KPI BAR
# ============================================================
c1, c2, c3, c4, c5, c6 = st.columns(6)
with c1:
    st.metric("Feedstock", f"{results['m1']['total_ppm']:,.0f} ppm",
              delta=f"C={results['m1']['carbon_pct']}%")
with c2:
    st.metric("After Acid", f"{results['m2']['final_total_ppm']:,.0f} ppm",
              delta=f"-{results['m2']['overall_removal_pct']}%")
with c3:
    st.metric("After Halogen", f"{results['m3']['output_total_ppm']:.1f} ppm",
              delta=f"-{results['m3']['removal_pct']}%")
with c4:
    st.metric("Purity Grade", results['m6']['purity_grade'],
              delta=f"{results['m6']['final_total_ppm']:.4f} ppm")
with c5:
    st.metric("Energy/Wafer", f"{results['m10']['energy']['total_kWh_per_wafer']} kWh",
              delta=f"{results['m10']['energy']['savings_vs_baseline_pct']}% saved" if results['m10']['energy']['savings_vs_baseline_pct'] != 0 else None)
with c6:
    st.metric("NPV", f"${results['m10']['npv']['npv_M']}M",
              delta=f"IRR {results['m10']['npv']['irr_pct']}%")


# ============================================================
# TABS
# ============================================================
tabs = st.tabs([
    "🔬 Overview",
    "M1: Feedstock",
    "M2: Acid Leach",
    "M3: Halogen",
    "M4: Thermal",
    "M5: Acheson",
    "M6: Sublimation",
    "M7: PVT Growth",
    "M8: Wafer/CMP",
    "M9: Device",
    "M10: Economics",
    "🧬 Impurity Tracker",
])


# ---- TAB 0: OVERVIEW ----
with tabs[0]:
    st.markdown("### Process Flow — Petrol-C → SiC MOSFET")

    # Process flow Sankey
    onto = build_default_ontology()
    chain = onto.get_process_chain()

    # Build Sankey data
    labels = [n.name for n in onto.nodes.values()]
    node_ids = list(onto.nodes.keys())
    id_to_idx = {nid: i for i, nid in enumerate(node_ids)}

    sources, targets, values, edge_colors = [], [], [], []
    for edge in onto.edges:
        if edge.source_id in id_to_idx and edge.target_id in id_to_idx:
            sources.append(id_to_idx[edge.source_id])
            targets.append(id_to_idx[edge.target_id])
            values.append(10)
            if edge.edge_type.value == "material_flow":
                edge_colors.append("rgba(33, 150, 243, 0.4)")
            else:
                edge_colors.append("rgba(255, 152, 0, 0.3)")

    node_colors = []
    for n in onto.nodes.values():
        color_map = {
            "feedstock": "#8BC34A",
            "process": "#2196F3",
            "intermediate": "#9C27B0",
            "product": "#F44336",
            "utility": "#FF9800",
            "waste": "#607D8B",
        }
        node_colors.append(color_map.get(n.node_type.value, "#999"))

    fig_sankey = go.Figure(go.Sankey(
        arrangement="snap",
        node=dict(
            pad=15, thickness=20,
            line=dict(color="white", width=1),
            label=labels, color=node_colors,
        ),
        link=dict(
            source=sources, target=targets,
            value=values, color=edge_colors,
        ),
    ))
    fig_sankey.update_layout(
        height=500,
        margin=dict(l=20, r=20, t=30, b=20),
        font=dict(size=11),
    )
    st.plotly_chart(fig_sankey, use_container_width=True)

    # Process chain summary table
    st.markdown("### Stage Summary")
    stage_data = [
        {"Stage": "M1: Feedstock", "Input": f"{grade.replace('_',' ').title()}", "Output": f"{results['m1']['total_ppm']:,.0f} ppm", "Key Metric": f"${results['m1']['price']}/ton"},
        {"Stage": "M2: Acid Leach", "Input": f"{results['m2']['initial_total_ppm']:,.0f} ppm", "Output": f"{results['m2']['final_total_ppm']:,.0f} ppm", "Key Metric": f"{results['m2']['overall_removal_pct']}% removal"},
        {"Stage": "M3: Halogen", "Input": f"{results['m3']['input_total_ppm']:.0f} ppm", "Output": f"{results['m3']['output_total_ppm']:.1f} ppm", "Key Metric": f"{results['m3']['removal_pct']}% removal"},
        {"Stage": "M4: Thermal", "Input": "Purified C", "Output": f"X={results['m4']['final_crystallinity']:.2f}", "Key Metric": f"{results['m4']['energy_kWh']} kWh"},
        {"Stage": "M5: Acheson", "Input": "C + SiO₂", "Output": "SiC powder", "Key Metric": f"T_max={results['m5']['T_max_C']}°C"},
        {"Stage": "M6: Sublimation", "Input": f"{results['m6']['initial_total_ppm']:.1f} ppm", "Output": f"{results['m6']['final_total_ppm']:.4f} ppm", "Key Metric": results['m6']['purity_grade']},
        {"Stage": "M7: PVT", "Input": "5N SiC", "Output": f"{results['m7']['boule_length_mm']}mm boule", "Key Metric": f"{results['m7']['growth_rate_mm_h']} mm/h"},
        {"Stage": "M8: Wafering", "Input": "Boule", "Output": f"{results['m8']['n_wafers']} wafers", "Key Metric": f"Ra={results['m8']['cmp']['final_roughness_nm']:.1f}nm"},
    ]
    st.dataframe(stage_data, use_container_width=True, hide_index=True)


# ---- TAB 1: FEEDSTOCK ----
with tabs[1]:
    st.markdown("### M1: Feedstock Characterization")

    col1, col2 = st.columns([1, 2])
    with col1:
        st.markdown("#### Coke Grade Properties")
        ff = compare_feedstocks()
        for g, d in ff.items():
            is_selected = "✅ " if g == grade else ""
            st.markdown(f"**{is_selected}{g.replace('_',' ').title()}**")
            st.markdown(f"- Carbon: {d['carbon_pct']}%")
            st.markdown(f"- Impurity: {d['total_impurity_ppm']:,} ppm")
            st.markdown(f"- Price: ${d['price_per_ton']}/ton")
            st.markdown(f"- Stages to 5N: {d['stages_to_5N']}")
            st.markdown("---")

    with col2:
        # Impurity profile bar chart
        imp = results["m1"]["impurities"]
        fig = go.Figure(go.Bar(
            x=list(imp.keys()),
            y=list(imp.values()),
            marker_color=[color_for_stage(i) for i in range(len(imp))],
            text=[f"{v:,.0f}" for v in imp.values()],
            textposition="outside",
        ))
        fig.update_layout(
            title=f"Impurity Profile — {grade.replace('_',' ').title()}",
            xaxis_title="Element", yaxis_title="Concentration (ppm)",
            yaxis_type="log", height=400,
            margin=dict(t=50, b=50),
        )
        st.plotly_chart(fig, use_container_width=True)

        # Purification path
        path = estimate_purification_path(grade, target_purity)
        levels = [path["initial_ppm"]] + path["intermediate_levels_ppm"]
        fig2 = go.Figure(go.Scatter(
            x=list(range(len(levels))),
            y=levels,
            mode="lines+markers",
            marker=dict(size=10, color="#1976D2"),
            line=dict(width=2),
        ))
        fig2.add_hline(y=PURITY_GRADES[target_purity], line_dash="dash", line_color="red",
                       annotation_text=f"Target: {target_purity} ({PURITY_GRADES[target_purity]} ppm)")
        fig2.update_layout(
            title="Purification Path (Geometric Decay Model)",
            xaxis_title="Stage", yaxis_title="Total Impurity (ppm)",
            yaxis_type="log", height=350,
        )
        st.plotly_chart(fig2, use_container_width=True)


# ---- TAB 2: ACID LEACH ----
with tabs[2]:
    st.markdown("### M2: Acid Leaching — Shrinking Core Model")

    col1, col2 = st.columns([1, 2])
    with col1:
        st.markdown("#### Parameters")
        acid = st.selectbox("Acid System", list(ACID_LEACH["acid_systems"].keys()),
                           index=3, format_func=lambda x: x.replace("_", "/"))
        acid_T = st.slider("Temperature (°C)", 40, 120, 80, key="acid_T")
        acid_time = st.slider("Time (hours)", 0.5, 8.0, 2.0, step=0.5, key="acid_time")
        n_acid_stages = st.number_input("Number of stages", 1, 5, 2)

        stages_cfg = [{"acid": acid, "T_C": acid_T, "time_s": acid_time * 3600}] * n_acid_stages
        m2_custom = multi_stage_leach(results["m1"]["impurities"], stages_cfg)

        st.markdown("#### Results")
        st.metric("Input", f"{m2_custom['initial_total_ppm']:,.0f} ppm")
        st.metric("Output", f"{m2_custom['final_total_ppm']:,.0f} ppm")
        st.metric("Removal", f"{m2_custom['overall_removal_pct']}%")

    with col2:
        # Shrinking core conversion curve
        acid_cfg = ACID_LEACH["acid_systems"][acid]
        D = effective_diffusivity(acid_cfg["D0_m2_s"], acid_cfg["Ea_J_mol"], acid_T)
        tau = tau_complete(ACID_LEACH["particle_density_kg_m3"],
                         ACID_LEACH["default_particle_radius_m"],
                         D, acid_cfg["concentration_mol_m3"])
        t_arr = np.linspace(0, acid_time * 3600, 500)
        X_arr = conversion_vs_time(t_arr, tau)

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=t_arr/3600, y=X_arr, mode="lines",
                                name="Conversion X(t)", line=dict(width=3, color="#2196F3")))
        fig.add_hline(y=0.9, line_dash="dash", line_color="red", annotation_text="90% conversion")
        fig.update_layout(
            title=f"Shrinking Core Model — {acid.replace('_','/')} at {acid_T}°C",
            xaxis_title="Time (hours)", yaxis_title="Conversion X",
            height=350,
        )
        st.plotly_chart(fig, use_container_width=True)

        # Element-by-element removal
        if m2_custom["stage_results"]:
            last = m2_custom["stage_results"][-1]
            input_imp = results["m1"]["impurities"]
            output_imp = m2_custom["final_impurities_ppm"]

            fig2 = go.Figure()
            elems = [e for e in ELEMENTS if input_imp.get(e, 0) > 0]
            fig2.add_trace(go.Bar(x=elems, y=[input_imp[e] for e in elems],
                                 name="Before", marker_color="#FF9800"))
            fig2.add_trace(go.Bar(x=elems, y=[output_imp.get(e, 0) for e in elems],
                                 name="After", marker_color="#4CAF50"))
            fig2.update_layout(
                title="Element-by-Element Removal",
                xaxis_title="Element", yaxis_title="Concentration (ppm)",
                yaxis_type="log", barmode="group", height=350,
            )
            st.plotly_chart(fig2, use_container_width=True)


# ---- TAB 3: HALOGEN ----
with tabs[3]:
    st.markdown("### M3: Halogen Purification")

    col1, col2 = st.columns([1, 2])
    with col1:
        gas = st.selectbox("Halogen Gas", ["Cl2", "HCl"], key="hal_gas")
        hal_T = st.slider("Temperature (°C)", 1200, 2200,
                          HALOGEN_PURIFY["gas_types"][gas]["default_temp_C"], key="hal_T")
        hal_time = st.slider("Time (hours)", 0.5, 4.0, 1.0, step=0.5, key="hal_time")

        m3_custom = simulate_halogen(
            results["m2"]["final_impurities_ppm"],
            gas_type=gas, T_C=hal_T, time_s=hal_time*3600, dt=10.0,
        )
        st.metric("Input", f"{m3_custom['input_total_ppm']:.0f} ppm")
        st.metric("Output", f"{m3_custom['output_total_ppm']:.2f} ppm")
        st.metric("Removal", f"{m3_custom['removal_pct']}%")

    with col2:
        # Gibbs free energy chart
        thermo = thermodynamic_analysis((500, 2500))
        fig = go.Figure()
        for elem in ELEMENTS:
            fig.add_trace(go.Scatter(
                x=thermo["temperature_C"], y=thermo[elem],
                mode="lines", name=elem,
            ))
        fig.add_hline(y=0, line_dash="dash", line_color="black")
        fig.update_layout(
            title="Gibbs Free Energy of Chloride Formation",
            xaxis_title="Temperature (°C)", yaxis_title="ΔG (kJ/mol)",
            height=400,
        )
        st.plotly_chart(fig, use_container_width=True)

        # Conversion history
        if m3_custom.get("conversion_history"):
            fig2 = go.Figure()
            t_pts = m3_custom["time_points"]
            for elem in ELEMENTS:
                hist = m3_custom["conversion_history"].get(elem, [])
                if hist and max(hist) > 0.01:
                    t_plot = [t/3600 for t in t_pts[:len(hist)]]
                    fig2.add_trace(go.Scatter(
                        x=t_plot, y=hist, mode="lines", name=elem,
                    ))
            fig2.update_layout(
                title=f"Conversion History — {gas} at {hal_T}°C",
                xaxis_title="Time (hours)", yaxis_title="Conversion",
                height=350,
            )
            st.plotly_chart(fig2, use_container_width=True)


# ---- TAB 4: THERMAL ----
with tabs[4]:
    st.markdown("### M4: Thermal Treatment — Pyrolysis & Crystallization")

    col1, col2 = st.columns([1, 2])
    with col1:
        th_T = st.slider("Temperature (°C)", 800, 2000, 1400, key="th_T")
        th_time = st.slider("Hold Time (hours)", 0.5, 4.0, 1.0, step=0.5, key="th_time")
        m4_custom = simulate_thermal(th_T, th_time * 3600)
        st.metric("Volatile Removal", f"{m4_custom['volatile_removal_pct']}%")
        st.metric("Crystallinity", f"{m4_custom['final_crystallinity']:.3f}")
        st.metric("Energy", f"{m4_custom['energy_kWh']} kWh")
        if "thermal_treatment" in electrified_stages:
            st.metric("Electric Energy", f"{m4_custom['electric_energy_kWh']} kWh",
                      delta=f"-{round((1-THERMAL_TREATMENT['electric_energy_ratio'])*100)}%")

    with col2:
        # Avrami crystallinity at different temperatures
        fig = go.Figure()
        for T in [800, 1000, 1200, 1400, 1600]:
            t_arr = np.linspace(0, 7200, 200)
            X_arr = [avrami_crystallinity(t, T) for t in t_arr]
            fig.add_trace(go.Scatter(
                x=t_arr/3600, y=X_arr, mode="lines",
                name=f"{T}°C",
                line=dict(width=2 if T == th_T else 1),
            ))
        fig.update_layout(
            title="Avrami Crystallinity Evolution",
            xaxis_title="Time (hours)", yaxis_title="Crystallinity X",
            height=380,
        )
        st.plotly_chart(fig, use_container_width=True)

        # Heat conduction
        hc = solve_heat_conduction(th_T, time_s=300)
        fig2 = go.Figure()
        r_mm = [r*1000 for r in hc["radius_m"]]
        for i, (t, T_prof) in enumerate(zip(hc["time_points_s"], hc["temperature_profiles_K"])):
            if i % max(1, len(hc["time_points_s"]) // 8) == 0 or i == len(hc["time_points_s"])-1:
                T_C = [t_k - 273.15 for t_k in T_prof]
                fig2.add_trace(go.Scatter(
                    x=r_mm, y=T_C, mode="lines",
                    name=f"t={t:.0f}s",
                ))
        fig2.update_layout(
            title="Particle Temperature Profile (1D Radial)",
            xaxis_title="Radius (mm)", yaxis_title="Temperature (°C)",
            height=350,
        )
        st.plotly_chart(fig2, use_container_width=True)


# ---- TAB 5: ACHESON ----
with tabs[5]:
    st.markdown("### M5: Acheson SiC Synthesis")
    st.latex(r"\text{SiO}_2 + 3\text{C} \rightarrow \text{SiC} + 2\text{CO} \quad \Delta H = +618.5 \text{ kJ/mol}")

    col1, col2 = st.columns([1, 2])
    with col1:
        ach_current = st.slider("Furnace Current (A)", 2000, 10000, 5000, step=500, key="ach_I")
        ach_cycle = st.slider("Cycle (hours)", 12, 72, 36, key="ach_cycle")

        m5_custom = simulate_acheson(ach_current, ach_cycle)
        st.metric("T_max (core)", f"{m5_custom['T_max_C']}°C")
        st.metric("SiC Zone", f"{m5_custom['sic_zone_fraction']*100:.1f}%")
        st.metric("Yield", f"{m5_custom['kg_SiC_per_cycle']:.0f} kg/cycle")
        st.metric("Process CO₂", f"{m5_custom['co2_per_kg_SiC']:.1f} kg/kg SiC")
        st.info(f"Equilibrium T: {m5_custom['equilibrium_T_C']}°C | ΔG(2000°C): {m5_custom['gibbs_at_2000C_kJ']:.0f} kJ/mol")

    with col2:
        # Temperature field
        tf = m5_custom["temperature_field"]
        fig = go.Figure()
        # Plot last temperature profile
        fig.add_trace(go.Scatter(
            x=[r*100 for r in tf["radius_m"]], y=tf["temperature_C"],
            mode="lines", name="T(r)",
            line=dict(width=3, color="#F44336"),
            fill="tozeroy", fillcolor="rgba(244,67,54,0.1)",
        ))
        # SiC zone
        fig.add_hrect(y0=ACHESON["T_sic_min_C"], y1=ACHESON["T_sic_max_C"],
                      fillcolor="rgba(76,175,80,0.15)", line_width=0,
                      annotation_text="SiC Formation Zone")
        fig.update_layout(
            title=f"Radial Temperature Profile — I={ach_current}A",
            xaxis_title="Radius (cm)", yaxis_title="Temperature (°C)",
            height=400,
        )
        st.plotly_chart(fig, use_container_width=True)

        # Reaction rate vs temperature
        T_range = np.linspace(1000, 3000, 200)
        rates = [acheson_rate(T) for T in T_range]
        fig2 = go.Figure(go.Scatter(
            x=T_range, y=rates, mode="lines",
            line=dict(width=2, color="#2196F3"),
        ))
        fig2.update_layout(
            title="Acheson Reaction Rate vs Temperature",
            xaxis_title="Temperature (°C)", yaxis_title="Rate (s⁻¹)",
            yaxis_type="log", height=350,
        )
        st.plotly_chart(fig2, use_container_width=True)


# ---- TAB 6: SUBLIMATION ----
with tabs[6]:
    st.markdown("### M6: Sublimation Purification")

    col1, col2 = st.columns([1, 2])
    with col1:
        sub_T = st.slider("Temperature (°C)", 1800, 2600, 2200, key="sub_T")
        sub_passes = st.slider("Number of Passes", 1, 5, 3, key="sub_n")
        sub_v = st.slider("Growth Rate (mm/h)", 0.05, 0.5, 0.2, step=0.05, key="sub_v")

        m6_custom = multi_pass_purification(
            results["m3"]["output_impurities_ppm"],
            n_passes=sub_passes, T_C=sub_T, v_mm_h=sub_v,
        )
        st.metric("Input", f"{m6_custom['initial_total_ppm']:.2f} ppm")
        st.metric("Output", f"{m6_custom['final_total_ppm']:.6f} ppm")
        st.metric("Grade", m6_custom["purity_grade"])
        st.metric("Energy", f"{m6_custom['total_energy_kWh_kg']} kWh/kg")

    with col2:
        # Vapor pressure curves
        vpc = vapor_pressure_curves((1800, 2600))
        fig = go.Figure()
        for sp in ["Si", "Si2C", "SiC2"]:
            fig.add_trace(go.Scatter(
                x=vpc["temperature_C"], y=vpc[sp],
                mode="lines", name=sp,
                line=dict(width=2),
            ))
        fig.update_layout(
            title="SiC Vapor Species — Equilibrium Pressure",
            xaxis_title="Temperature (°C)", yaxis_title="Pressure (Pa)",
            yaxis_type="log", height=380,
        )
        st.plotly_chart(fig, use_container_width=True)

        # Multi-pass purification progression
        if m6_custom["passes"]:
            pass_nums = [0] + [p["pass"] for p in m6_custom["passes"]]
            pass_totals = [m6_custom["initial_total_ppm"]] + [p["output_total_ppm"] for p in m6_custom["passes"]]

            fig2 = go.Figure(go.Scatter(
                x=pass_nums, y=pass_totals,
                mode="lines+markers",
                marker=dict(size=12, color="#9C27B0"),
                line=dict(width=3),
            ))
            fig2.update_layout(
                title="Multi-Pass Purification Progress",
                xaxis_title="Pass Number", yaxis_title="Total Impurity (ppm)",
                yaxis_type="log", height=350,
            )
            st.plotly_chart(fig2, use_container_width=True)


# ---- TAB 7: PVT GROWTH ----
with tabs[7]:
    st.markdown("### M7: PVT Crystal Growth — 4H-SiC")

    col1, col2 = st.columns([1, 2])
    with col1:
        pvt_dT = st.slider("ΔT source−seed (°C)", 20, 200, 100, key="pvt_dT")
        pvt_P = st.slider("Ar Pressure (mbar)", 5, 50, 20, key="pvt_P")
        pvt_h = st.slider("Campaign (hours)", 48, 200, 120, key="pvt_h")

        m7_custom = simulate_pvt(pvt_dT, pvt_P, pvt_h, wafer_size)
        st.metric("Growth Rate", f"{m7_custom['growth_rate_mm_h']:.2f} mm/h")
        st.metric("Boule Length", f"{m7_custom['boule_length_mm']:.1f} mm")
        st.metric("Wafers", str(m7_custom['n_wafers_from_boule']))
        st.metric("Stress", f"{m7_custom['thermal_stress_MPa']:.0f} MPa")
        st.metric("BPD", f"{m7_custom['defects']['BPD_per_cm2']:.0f} /cm²")
        st.markdown(f"**Quality:** {m7_custom['defects']['quality_grade']}")

    with col2:
        # Parametric sweep: ΔT
        sweep_dT = parametric_sweep("delta_T", list(range(20, 200, 5)))
        fig = make_subplots(rows=1, cols=2, subplot_titles=["Growth Rate", "Defect Density (BPD)"])
        fig.add_trace(go.Scatter(
            x=[s["value"] for s in sweep_dT["sweep"]],
            y=[s["growth_rate"] for s in sweep_dT["sweep"]],
            mode="lines", name="Growth Rate",
            line=dict(color="#2196F3", width=2),
        ), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=[s["value"] for s in sweep_dT["sweep"]],
            y=[s["BPD"] for s in sweep_dT["sweep"]],
            mode="lines", name="BPD",
            line=dict(color="#F44336", width=2),
        ), row=1, col=2)
        fig.update_xaxes(title_text="ΔT (°C)", row=1, col=1)
        fig.update_xaxes(title_text="ΔT (°C)", row=1, col=2)
        fig.update_yaxes(title_text="mm/h", row=1, col=1)
        fig.update_yaxes(title_text="BPD /cm²", type="log", row=1, col=2)
        fig.update_layout(height=380, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

        # Growth rate vs defect trade-off
        fig2 = go.Figure(go.Scatter(
            x=[s["growth_rate"] for s in sweep_dT["sweep"]],
            y=[s["BPD"] for s in sweep_dT["sweep"]],
            mode="lines+markers",
            marker=dict(size=6, color=[s["value"] for s in sweep_dT["sweep"]],
                       colorscale="Viridis", showscale=True, colorbar=dict(title="ΔT (°C)")),
        ))
        fig2.update_layout(
            title="Growth Rate — Defect Trade-off",
            xaxis_title="Growth Rate (mm/h)", yaxis_title="BPD (/cm²)",
            yaxis_type="log", height=350,
        )
        st.plotly_chart(fig2, use_container_width=True)


# ---- TAB 8: WAFERING ----
with tabs[8]:
    st.markdown("### M8: Wafering & CMP")

    col1, col2 = st.columns([1, 2])
    with col1:
        slurry = st.selectbox("CMP Slurry", list(WAFERING["slurry_systems"].keys()),
                             index=3, key="slurry")
        cmp_time = st.slider("CMP Time (min)", 30, 300, 120, key="cmp_time")

        m8_custom = simulate_wafering(
            results["m7"]["boule_length_mm"],
            slurry=slurry, cmp_time_min=cmp_time,
            wafer_size_mm=wafer_size,
        )
        st.metric("Wafers from Boule", str(m8_custom["n_wafers"]))
        st.metric("Kerf Loss", f"{m8_custom['wire_saw']['kerf_loss_pct']}%")
        st.metric("Final Roughness", f"{m8_custom['cmp']['final_roughness_nm']:.2f} nm")
        st.metric("Epi-Ready", "✅ Yes" if m8_custom["epi_ready"] else "❌ No")
        st.metric("Water/Wafer", f"{m8_custom['water_per_wafer_L']:,} L")

    with col2:
        # CMP roughness evolution
        cmp_data = cmp_roughness_evolution(slurry, time_min=300)
        fig = go.Figure(go.Scatter(
            x=cmp_data["time_min"], y=cmp_data["roughness_nm"],
            mode="lines", line=dict(width=3, color="#9C27B0"),
        ))
        fig.add_hline(y=WAFERING["target_roughness_nm"],
                      line_dash="dash", line_color="green",
                      annotation_text="Target: 0.5 nm")
        fig.update_layout(
            title=f"CMP Surface Roughness Evolution — {slurry.replace('_',' ')}",
            xaxis_title="Time (min)", yaxis_title="Ra (nm)",
            yaxis_type="log", height=380,
        )
        st.plotly_chart(fig, use_container_width=True)

        # Slurry comparison
        sc = compare_slurries()
        fig2 = go.Figure()
        for s_name, s_data in sc.items():
            cmp_d = cmp_roughness_evolution(s_name, 300)
            fig2.add_trace(go.Scatter(
                x=cmp_d["time_min"], y=cmp_d["roughness_nm"],
                mode="lines", name=s_name.replace("_", " "),
            ))
        fig2.add_hline(y=0.5, line_dash="dash", line_color="green")
        fig2.update_layout(
            title="Slurry Comparison",
            xaxis_title="Time (min)", yaxis_title="Ra (nm)",
            yaxis_type="log", height=350,
        )
        st.plotly_chart(fig2, use_container_width=True)


# ---- TAB 9: DEVICE ----
with tabs[9]:
    st.markdown("### M9: SiC Power Device Performance")

    col1, col2 = st.columns(2)
    with col1:
        # BFOM comparison
        mats = compare_materials()
        fig = go.Figure(go.Bar(
            x=list(mats.keys()),
            y=[m["BFOM_ratio_to_Si"] for m in mats.values()],
            text=[f"{m['BFOM_ratio_to_Si']}x" for m in mats.values()],
            textposition="outside",
            marker_color=["#607D8B", "#2196F3", "#4CAF50"],
        ))
        fig.update_layout(
            title="Baliga Figure of Merit (ratio to Si)",
            yaxis_title="BFOM / BFOM_Si",
            height=400,
        )
        st.plotly_chart(fig, use_container_width=True)

        # AIDC savings
        aidc = results["m9"]["aidc"]
        st.markdown("#### AIDC Power Savings (1000-rack DC)")
        ac1, ac2, ac3 = st.columns(3)
        ac1.metric("Power Saved", f"{aidc['power_savings_kW']:.0f} kW")
        ac2.metric("Annual MWh", f"{aidc['annual_savings_MWh']:,.0f}")
        ac3.metric("Cost Saved", f"${aidc['annual_cost_savings_usd']:,.0f}")

    with col2:
        # Device comparison
        V_DS = st.slider("V_DS (V)", 200, 1200, 800, key="dev_V")
        I_D = st.slider("I_D (A)", 5, 50, 20, key="dev_I")
        f_sw = st.slider("f_sw (kHz)", 10, 500, 100, key="dev_f")

        devs = compare_devices(V_DS, I_D, f_sw)
        fig2 = go.Figure()
        dev_names = list(devs.keys())
        fig2.add_trace(go.Bar(x=dev_names,
                             y=[d["P_conduction_W"] for d in devs.values()],
                             name="Conduction Loss", marker_color="#FF9800"))
        fig2.add_trace(go.Bar(x=dev_names,
                             y=[d["P_switching_W"] for d in devs.values()],
                             name="Switching Loss", marker_color="#F44336"))
        fig2.update_layout(
            title="Power Loss Decomposition",
            yaxis_title="Power Loss (W)",
            barmode="stack", height=400,
        )
        st.plotly_chart(fig2, use_container_width=True)

        # Efficiency comparison
        eff_data = {n: d["efficiency_pct"] for n, d in devs.items()}
        fig3 = go.Figure(go.Bar(
            x=list(eff_data.keys()), y=list(eff_data.values()),
            text=[f"{v:.2f}%" for v in eff_data.values()],
            textposition="outside",
            marker_color=["#607D8B", "#2196F3", "#4CAF50"],
        ))
        fig3.update_layout(
            title="Device Efficiency",
            yaxis_title="Efficiency (%)", yaxis_range=[90, 100],
            height=350,
        )
        st.plotly_chart(fig3, use_container_width=True)


# ---- TAB 10: ECONOMICS ----
with tabs[10]:
    st.markdown("### M10: LCA & Techno-Economics")

    tab_e1, tab_e2, tab_e3, tab_e4 = st.tabs([
        "Energy Waterfall", "CO₂ Emissions", "Regional Cost", "NPV/IRR"
    ])

    with tab_e1:
        ew = results["m10"]["energy"]
        stages = ew["stages"]
        fig = go.Figure(go.Waterfall(
            x=[s["stage"].replace("_", " ").title() for s in stages],
            y=[s["energy_kWh"] for s in stages],
            text=[f"{s['energy_kWh']} kWh\n({s['pct']}%)" for s in stages],
            connector=dict(line=dict(color="rgba(0,0,0,0.3)")),
            increasing=dict(marker_color="#2196F3"),
            totals=dict(marker_color="#1a237e"),
        ))
        fig.update_layout(
            title=f"Energy Waterfall — {ew['total_kWh_per_wafer']} kWh/wafer",
            yaxis_title="Energy (kWh)", height=500,
        )
        st.plotly_chart(fig, use_container_width=True)

    with tab_e2:
        gwp = results["m10"]["gwp"]["scenarios"]
        # Group by region
        regions_gwp = {}
        for s in gwp:
            r = s["region"]
            if r not in regions_gwp:
                regions_gwp[r] = {}
            regions_gwp[r][s["scenario"]] = s["co2_total_kg"]

        fig = go.Figure()
        scenarios = ["current_grid", "grid_2030", "direct_solar"]
        colors = ["#F44336", "#FF9800", "#4CAF50"]
        for i, sc in enumerate(scenarios):
            fig.add_trace(go.Bar(
                x=list(regions_gwp.keys()),
                y=[regions_gwp[r].get(sc, 0) for r in regions_gwp],
                name=sc.replace("_", " ").title(),
                marker_color=colors[i],
            ))
        fig.update_layout(
            title="GWP by Region × Scenario (kg CO₂/wafer)",
            yaxis_title="kg CO₂/wafer", barmode="group", height=500,
        )
        st.plotly_chart(fig, use_container_width=True)

    with tab_e3:
        rc = results["m10"]["regional"]
        fig = go.Figure()
        cogs_categories = list(LCA_ECON["cogs_defaults"].keys())
        colors_cogs = px.colors.qualitative.Set2

        for i, cat in enumerate(cogs_categories):
            fig.add_trace(go.Bar(
                x=list(rc.keys()),
                y=[rc[r]["cogs_breakdown"].get(cat, 0) for r in rc],
                name=cat.replace("_", " ").title(),
                marker_color=colors_cogs[i % len(colors_cogs)],
            ))
        fig.update_layout(
            title="COGS Breakdown by Region ($/wafer)",
            yaxis_title="Cost ($/wafer)", barmode="stack", height=500,
        )
        st.plotly_chart(fig, use_container_width=True)

        # Margin comparison
        fig2 = go.Figure(go.Bar(
            x=list(rc.keys()),
            y=[rc[r]["gross_margin_pct"] for r in rc],
            text=[f"{rc[r]['gross_margin_pct']}%" for r in rc],
            textposition="outside",
            marker_color=[
                "#4CAF50" if rc[r]["gross_margin_pct"] > 60 else
                "#FF9800" if rc[r]["gross_margin_pct"] > 40 else "#F44336"
                for r in rc
            ],
        ))
        fig2.update_layout(
            title="Gross Margin by Region", yaxis_title="Margin (%)",
            height=350,
        )
        st.plotly_chart(fig2, use_container_width=True)

    with tab_e4:
        npv_data = results["m10"]["npv"]
        st.markdown(f"#### {region.replace('_',' ')} — $500M Fab, 100K wafers/yr")

        nc1, nc2, nc3, nc4 = st.columns(4)
        nc1.metric("NPV", f"${npv_data['npv_M']}M")
        nc2.metric("IRR", f"{npv_data['irr_pct']}%")
        nc3.metric("Payback", f"{npv_data['payback_years']} years" if npv_data["payback_years"] else "N/A")
        nc4.metric("Annual CF", f"${npv_data['annual_cashflow_M']}M")

        # Cumulative NPV chart
        yearly = npv_data["yearly_npv"]
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=[y["year"] for y in yearly],
            y=[y["cumulative_npv"] / 1e6 for y in yearly],
            mode="lines+markers",
            line=dict(width=3, color="#1976D2"),
            fill="tozeroy",
            fillcolor="rgba(25,118,210,0.1)",
        ))
        fig.add_hline(y=0, line_dash="dash", line_color="black")
        fig.update_layout(
            title="Cumulative NPV Over Project Lifetime",
            xaxis_title="Year", yaxis_title="Cumulative NPV ($M)",
            height=400,
        )
        st.plotly_chart(fig, use_container_width=True)


# ---- TAB 11: IMPURITY TRACKER ----
with tabs[11]:
    st.markdown("### 🧬 Impurity Genealogy Tracker")
    st.markdown("*Track impurity concentrations through every processing stage*")

    # Collect impurity data through the chain
    chain_data = {
        "Feedstock": results["m1"]["impurities"],
        "After Acid": results["m2"]["final_impurities_ppm"],
        "After Halogen": results["m3"]["output_impurities_ppm"],
        "After Sublimation": results["m6"]["final_impurities_ppm"],
    }

    # Total impurity progression
    totals = {stage: sum(imp.values()) for stage, imp in chain_data.items()}
    fig = go.Figure(go.Scatter(
        x=list(totals.keys()),
        y=list(totals.values()),
        mode="lines+markers+text",
        marker=dict(size=15, color=["#F44336", "#FF9800", "#4CAF50", "#9C27B0"]),
        text=[f"{v:,.2f}" if v < 100 else f"{v:,.0f}" for v in totals.values()],
        textposition="top center",
        line=dict(width=3, color="#1976D2"),
    ))
    fig.update_layout(
        title="Total Impurity Reduction Through Processing Chain",
        yaxis_title="Total Impurity (ppm)",
        yaxis_type="log",
        height=400,
    )
    st.plotly_chart(fig, use_container_width=True)

    # Element-by-element tracking
    st.markdown("#### Element-by-Element Tracking")
    selected_elements = st.multiselect(
        "Select elements to track",
        ELEMENTS,
        default=["Fe", "Al", "Ti", "B", "N"],
    )

    if selected_elements:
        fig2 = go.Figure()
        stages = list(chain_data.keys())
        for elem in selected_elements:
            vals = [chain_data[s].get(elem, 0) for s in stages]
            fig2.add_trace(go.Scatter(
                x=stages, y=vals,
                mode="lines+markers",
                name=elem,
                line=dict(width=2),
                marker=dict(size=8),
            ))
        fig2.update_layout(
            title="Element Concentrations Through Processing Chain",
            yaxis_title="Concentration (ppm)",
            yaxis_type="log",
            height=450,
        )
        st.plotly_chart(fig2, use_container_width=True)

    # Sankey: impurity flow
    st.markdown("#### Impurity Flow (Sankey)")
    # Build simplified Sankey for impurity removal
    sankey_labels = ["Feedstock", "Acid\nRemoval", "Halogen\nRemoval",
                     "Sublimation\nRemoval", "Final\nProduct", "Waste"]

    feed_total = totals["Feedstock"]
    acid_removed = feed_total - totals["After Acid"]
    halogen_removed = totals["After Acid"] - totals["After Halogen"]
    sub_removed = totals["After Halogen"] - totals["After Sublimation"]
    final = totals["After Sublimation"]

    fig3 = go.Figure(go.Sankey(
        node=dict(
            pad=15, thickness=20,
            label=sankey_labels,
            color=["#F44336", "#FF9800", "#4CAF50", "#9C27B0", "#2196F3", "#607D8B"],
        ),
        link=dict(
            source=[0, 0, 1, 1, 2, 2, 3, 3],
            target=[1, 5, 2, 5, 3, 5, 4, 5],
            value=[
                totals["After Acid"],    # to acid stage
                acid_removed,            # acid waste
                totals["After Halogen"], # to halogen
                halogen_removed,         # halogen waste
                totals["After Sublimation"],  # to sublimation
                sub_removed,             # sub waste
                max(0.001, final),       # to product
                max(0.001, sub_removed), # sub waste (dup for visual)
            ],
            color=[
                "rgba(244,67,54,0.3)",
                "rgba(96,125,139,0.3)",
                "rgba(255,152,0,0.3)",
                "rgba(96,125,139,0.3)",
                "rgba(76,175,80,0.3)",
                "rgba(96,125,139,0.3)",
                "rgba(33,150,243,0.3)",
                "rgba(96,125,139,0.3)",
            ],
        ),
    ))
    fig3.update_layout(
        title="Impurity Mass Flow Through Processing Chain",
        height=400,
    )
    st.plotly_chart(fig3, use_container_width=True)


# ============================================================
# FOOTER
# ============================================================
st.markdown("---")
st.markdown(
    "<div style='text-align:center; color:#999; font-size:0.8rem;'>"
    "SiC Digital Twin v1.0 | SPMDL, Sungkyunkwan University | "
    "Based on Kwon et al., CChemE (2026)"
    "</div>",
    unsafe_allow_html=True,
)
