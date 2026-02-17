# Save as: app_dsge_circular_platform.py
# DSGE Circular Plastics + Workforce + Subscription Platform (Public + Login) with shock simulation
# Place optional hero image in repo root: hero_infographic.png (lowercase)
# Run: python -m streamlit run app_dsge_circular_platform.py

from __future__ import annotations
import base64
import math
from datetime import date

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

def money(x: float) -> str:
    try:
        return "${:,.0f}".format(float(x))
    except Exception:
        return str(x)

def money2(x: float) -> str:
    try:
        return "${:,.2f}".format(float(x))
    except Exception:
        return str(x)

def pct(x: float) -> str:
    try:
        return "{:.2%}".format(float(x))
    except Exception:
        return str(x)

def clamp(x: float, lo: float, hi: float) -> float:
    return min(max(float(x), lo), hi)

def traffic_light(value: float, target: float, warn_band: float = 0.03) -> str:
    if value >= target:
        return "🟢"
    if value >= target - warn_band:
        return "🟡"
    return "🔴"

def load_image_as_base64(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")

def ar1_shock(x_prev: float, x_bar: float, rho: float, eps: float) -> float:
    return float(x_bar + rho * (x_prev - x_bar) + eps)

def simulate_dsge(
    months: int,
    N0: float,
    W_site0: float,
    R0: float, S0: float, Y0: float, D0: float,
    P0: float, V0: float, alpha0: float,
    theta0: float,
    Op_site0: float,
    M0: float, sub_price: float, churn0: float, acq0: float,
    gamma: float, eta: float, delta: float, phi: float, rho_place: float,
    kR: float, kY: float, kS: float, kD: float,
    site_growth_m: float,
    throughput_gain_m: float,
    value_gain_m: float,
    cost_infl_m: float,
    enable_shocks: bool,
    shock_sigma_price: float, shock_sigma_scrap: float, shock_sigma_down: float, shock_sigma_churn: float,
    shock_rho: float,
    seed: int = 7,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    N = float(N0)
    W_site = float(W_site0)

    R = float(R0); S = float(S0); Y = float(Y0); D = float(D0)
    P = float(P0); V = float(V0); alpha = float(alpha0)
    theta = float(theta0)

    Op_site = float(Op_site0)

    M = float(M0)
    churn = float(churn0)
    acq = float(acq0)

    H = 0.0
    records = []

    P_bar, S_bar, D_bar, churn_bar = P0, S0, D0, churn0

    for t in range(months):
        if t > 0:
            N *= (1.0 + site_growth_m)
            W_site *= (1.0 + throughput_gain_m)
            P *= (1.0 + value_gain_m)
            V *= (1.0 + value_gain_m)
            alpha *= (1.0 + value_gain_m)
            Op_site *= (1.0 + cost_infl_m)

        if enable_shocks:
            epsP = float(rng.normal(0.0, shock_sigma_price))
            epsS = float(rng.normal(0.0, shock_sigma_scrap))
            epsD = float(rng.normal(0.0, shock_sigma_down))
            epsC = float(rng.normal(0.0, shock_sigma_churn))

            P = ar1_shock(P, P_bar, shock_rho, epsP)
            S = ar1_shock(S, S_bar, shock_rho, epsS)
            D = ar1_shock(D, D_bar, shock_rho, epsD)
            churn = ar1_shock(churn, churn_bar, shock_rho, epsC)

        R = clamp(R, 0.0, 0.999)
        Y = clamp(Y, 0.0, 0.999)
        S = clamp(S, 0.0, 0.60)
        D = clamp(D, 0.0, 0.60)
        theta = clamp(theta, 0.0, 1.0)
        churn = clamp(churn, 0.0, 0.60)

        W = N * W_site
        recovered = W * R
        usable = recovered * (1.0 - S)
        finished = usable * Y * (1.0 - D)

        sold_lbs = finished * theta
        internal_lbs = finished * (1.0 - theta)

        rev_material = sold_lbs * P + internal_lbs * V
        rev_proxy = recovered * alpha
        rev_sub = M * sub_price
        gross_value = rev_material + rev_proxy + rev_sub

        op_cost = N * Op_site
        pi = gross_value - op_cost

        I = gamma * max(pi, 0.0)
        T = eta * I
        J = rho_place * T
        H_next = (1.0 - delta) * H + phi * T

        R = clamp(R + kR * math.log(1.0 + H_next), 0.0, 0.999)
        Y = clamp(Y + kY * math.log(1.0 + H_next), 0.0, 0.999)
        S = clamp(S * math.exp(-kS * H_next), 0.0, 0.60)
        D = clamp(D * math.exp(-kD * H_next), 0.0, 0.60)

        new_subs = max(acq, 0.0)
        M = max(M * (1.0 - churn) + new_subs, 0.0)

        H = H_next

        records.append({
            "Month": t + 1,
            "Sites (N)": N,
            "Waste available lbs/mo": W,
            "Recovered lbs/mo": recovered,
            "Finished output lbs/mo": finished,
            "Sell price ($/lb)": P,
            "Internal value ($/lb)": V,
            "Proxy value ($/lb recovered)": alpha,
            "Material revenue ($/mo)": rev_material,
            "Subscription revenue ($/mo)": rev_sub,
            "Proxy value ($/mo)": rev_proxy,
            "Gross value ($/mo)": gross_value,
            "Operating cost ($/mo)": op_cost,
            "Net proceeds π ($/mo)": pi,
            "Reinvest I ($/mo)": I,
            "Trainees T (per mo)": T,
            "Jobs placed J (per mo)": J,
            "Human capital H": H,
            "Recovery rate R": R,
            "Yield Y": Y,
            "Scrap S": S,
            "Downtime D": D,
            "Subscribers M": M,
            "Churn ω": churn,
        })

    return pd.DataFrame(records)

st.set_page_config(page_title="DSGE Circular Command Platform", page_icon="♻️", layout="wide")

hero_b64 = ""
try:
    hero_b64 = load_image_as_base64("hero_infographic.png")
except Exception:
    hero_b64 = ""

st.markdown(f"""
<style>
.stApp {{
  background:
    linear-gradient(rgba(6,10,18,0.97), rgba(6,10,18,0.98)),
    url('data:image/png;base64,{hero_b64}') no-repeat top center fixed;
  background-size: cover;
}}
html, body, [class*="css"] {{
  color: #FFFFFF !important;
  font-size: 18px !important;
}}
h1 {{ font-size: 42px !important; font-weight: 900 !important; }}
h2 {{ font-size: 30px !important; font-weight: 850 !important; }}
h3 {{ font-size: 22px !important; font-weight: 800 !important; }}
.hero-card {{
  padding: 20px;
  border-radius: 18px;
  border: 1px solid rgba(255,255,255,0.22);
  background: rgba(0,0,0,0.55);
  backdrop-filter: blur(12px);
  box-shadow: 0 10px 30px rgba(0,0,0,0.40);
}}
.pill {{
  display:inline-block; padding: 7px 12px; border-radius: 999px;
  background: rgba(255,255,255,0.10);
  border: 1px solid rgba(255,255,255,0.22);
  font-weight: 900; font-size: 13px;
}}
[data-testid="stMetricValue"] {{
  font-size: 34px !important;
  font-weight: 900 !important;
}}
[data-testid="stMetricLabel"] {{
  font-size: 17px !important;
  font-weight: 850 !important;
}}
section[data-testid="stSidebar"] {{
  background-color: rgba(10,16,30,0.98) !important;
  border-right: 1px solid rgba(255,255,255,0.10);
}}
section[data-testid="stSidebar"] * {{
  font-size: 16px !important;
  color: #FFFFFF !important;
}}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero-card">
  <div class="pill">Public Transparency + Secure Operations • DSGE Model + Subscription • AWS-ready</div>
  <h1 style="margin:10px 0 6px 0;">Circular Economic Command Platform</h1>
  <div style="opacity:0.92;">
    Waste → Collection → Processing → Products → Subscription Revenue → Reinvestment → Training → Jobs → Community Stability
  </div>
</div>
""", unsafe_allow_html=True)

st.sidebar.markdown("## Mode")
mode = st.sidebar.radio("Select view", ["Public Portal", "Organization Login"], index=0)

role = "PUBLIC"
if mode == "Organization Login":
    st.sidebar.markdown("### Login (MVP)")
    st.sidebar.text_input("Organization", value="DSGE 501(c)(3)")
    st.sidebar.text_input("User", value="admin")
    pin = st.sidebar.text_input("Access PIN (demo)", value="1234", type="password")
    if pin != "1234":
        st.sidebar.error("Invalid PIN (demo pin is 1234).")
        st.stop()
    role = st.sidebar.selectbox("Role", ["Admin", "Industrial Partner", "Corporate Sponsor", "Workforce Team"], index=0)

st.sidebar.markdown("---")
st.sidebar.markdown("## Core Scale + Pipeline")
N0 = st.sidebar.number_input("Sites (N0)", min_value=1.0, max_value=5000.0, value=1.0, step=1.0)
W_site0 = st.sidebar.number_input("Waste available per site (lbs/mo)", min_value=0.0, max_value=100_000_000.0, value=80_000.0, step=1000.0)

st.sidebar.markdown("## Process Rates (0–1)")
R0 = st.sidebar.number_input("Recovery R0", 0.0, 1.0, 0.90, 0.01)
S0 = st.sidebar.number_input("Scrap S0", 0.0, 1.0, 0.06, 0.01)
Y0 = st.sidebar.number_input("Yield Y0", 0.0, 1.0, 0.92, 0.01)
D0 = st.sidebar.number_input("Downtime D0", 0.0, 1.0, 0.08, 0.01)

st.sidebar.markdown("## Value + Mix")
P0 = st.sidebar.number_input("Sell price P0 ($/lb)", 0.0, 1000.0, 10.0, 0.5)
V0 = st.sidebar.number_input("Internal value V0 ($/lb)", 0.0, 1000.0, 12.0, 0.5)
alpha0 = st.sidebar.number_input("Proxy value α ($/lb recovered)", 0.0, 100.0, 0.21, 0.01)
theta0 = st.sidebar.number_input("Sold share θ", 0.0, 1.0, 0.50, 0.05)

st.sidebar.markdown("## Costs")
Op_site0 = st.sidebar.number_input("Operating cost per site ($/mo)", 0.0, 10_000_000.0, 18_000.0, 500.0)
capex_per_site = st.sidebar.number_input("CapEx per site (one-time $)", 0.0, 500_000_000.0, 250_000.0, 1000.0)

st.sidebar.markdown("## Subscription Engine")
M0 = st.sidebar.number_input("Subscribers M0", 0.0, 10_000_000.0, 250.0, 10.0)
sub_price = st.sidebar.number_input("Subscription price ($/mo)", 0.0, 10_000.0, 49.0, 1.0)
churn0 = st.sidebar.number_input("Churn ω (0–1)", 0.0, 1.0, 0.04, 0.01)
acq0 = st.sidebar.number_input("New subs/month (ν)", 0.0, 1_000_000.0, 60.0, 5.0)

st.sidebar.markdown("## Workforce Policy")
gamma = st.sidebar.number_input("Reinvest rate γ", 0.0, 1.0, 0.30, 0.05)
eta = st.sidebar.number_input("η trainees per $ reinvested", 0.0, 1.0, 0.00003, 0.00001)
delta = st.sidebar.number_input("Human capital decay δ", 0.0, 1.0, 0.02, 0.01)
phi = st.sidebar.number_input("Human capital gain φ", 0.0, 10.0, 0.02, 0.01)
rho_place = st.sidebar.number_input("Placement rate ρ", 0.0, 1.0, 0.70, 0.05)

st.sidebar.markdown("## Feedback Gains (skills → ops)")
kR = st.sidebar.number_input("kR", 0.0, 1.0, 0.0008, 0.0001)
kY = st.sidebar.number_input("kY", 0.0, 1.0, 0.0006, 0.0001)
kS = st.sidebar.number_input("kS", 0.0, 1.0, 0.0005, 0.0001)
kD = st.sidebar.number_input("kD", 0.0, 1.0, 0.0005, 0.0001)

st.sidebar.markdown("## Growth Assumptions (monthly)")
site_growth_m = st.sidebar.number_input("Sites growth / month", 0.0, 1.0, 0.01, 0.005)
throughput_gain_m = st.sidebar.number_input("Throughput gain / month", 0.0, 1.0, 0.002, 0.001)
value_gain_m = st.sidebar.number_input("Value gain / month", -1.0, 1.0, 0.001, 0.001)
cost_infl_m = st.sidebar.number_input("Cost inflation / month", -1.0, 1.0, 0.0015, 0.001)

st.sidebar.markdown("## Simulation")
months = int(st.sidebar.slider("Months to simulate", 12, 120, 60, 6))
enable_shocks = st.sidebar.checkbox("Enable shocks", value=True)
shock_rho = st.sidebar.number_input("Shock persistence ρ", 0.0, 0.99, 0.65, 0.05)
shock_sigma_price = st.sidebar.number_input("Price shock σP", 0.0, 100.0, 0.40, 0.05)
shock_sigma_scrap = st.sidebar.number_input("Scrap shock σS", 0.0, 1.0, 0.008, 0.001)
shock_sigma_down = st.sidebar.number_input("Downtime shock σD", 0.0, 1.0, 0.010, 0.001)
shock_sigma_churn = st.sidebar.number_input("Churn shock σω", 0.0, 1.0, 0.010, 0.001)

df = simulate_dsge(
    months=months,
    N0=N0, W_site0=W_site0,
    R0=R0, S0=S0, Y0=Y0, D0=D0,
    P0=P0, V0=V0, alpha0=alpha0,
    theta0=theta0,
    Op_site0=Op_site0,
    M0=M0, sub_price=sub_price, churn0=churn0, acq0=acq0,
    gamma=gamma, eta=eta, delta=delta, phi=phi, rho_place=rho_place,
    kR=kR, kY=kY, kS=kS, kD=kD,
    site_growth_m=site_growth_m,
    throughput_gain_m=throughput_gain_m,
    value_gain_m=value_gain_m,
    cost_infl_m=cost_infl_m,
    enable_shocks=enable_shocks,
    shock_sigma_price=shock_sigma_price,
    shock_sigma_scrap=shock_sigma_scrap,
    shock_sigma_down=shock_sigma_down,
    shock_sigma_churn=shock_sigma_churn,
    shock_rho=shock_rho,
    seed=7,
)

last = df.iloc[-1].to_dict()

target_recovery = 0.90
target_yield = 0.92
target_downtime_max = 0.08
target_scrap_max = 0.07

def kpi_row():
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Recovered (lbs/mo)", f"{last['Recovered lbs/mo']:,.0f}")
    c2.metric("Finished output (lbs/mo)", f"{last['Finished output lbs/mo']:,.0f}")
    c3.metric("Net proceeds π ($/mo)", money(last["Net proceeds π ($/mo)"]))
    c4.metric("Subscribers (M)", f"{last['Subscribers M']:,.0f}")

def process_health():
    a, b, c, d = st.columns(4)
    a.metric(f"{traffic_light(last['Recovery rate R'], target_recovery, 0.05)} Recovery R", pct(last["Recovery rate R"]))
    b.metric(f"{traffic_light(last['Yield Y'], target_yield, 0.05)} Yield Y", pct(last["Yield Y"]))
    c.metric(f"{traffic_light(1-last['Downtime D'], 1-target_downtime_max, 0.05)} Downtime D", pct(last["Downtime D"]))
    d.metric(f"{traffic_light(1-last['Scrap S'], 1-target_scrap_max, 0.05)} Scrap S", pct(last["Scrap S"]))

if role == "PUBLIC":
    st.subheader("Public Transparency Portal")
    kpi_row()
    st.markdown("### Full-circle narrative")
    st.write("We convert plastic waste into products and subscription value, reinvest net proceeds into training, and track measurable job outcomes over time.")
    st.markdown("### Process health (latest month)")
    process_health()
    st.caption("Detailed financials and contract terms are available only in the secure organization portal.")

else:
    st.subheader(f"Organization Dashboard — Role: {role}")
    kpi_row()
    process_health()

    tabs = st.tabs(["Commander View", "DSGE Model", "Pipeline", "Subscription", "Pro Forma (Admin)", "Exports"])

    with tabs[0]:
        st.markdown("## Commander View (CCIR)")
        cc1, cc2, cc3, cc4 = st.columns(4)
        cc1.metric("Throughput lbs/mo", f"{last['Waste available lbs/mo']:,.0f}")
        cc2.metric("Gross value ($/mo)", money(last["Gross value ($/mo)"]))
        cc3.metric("Trainees / mo", f"{last['Trainees T (per mo)']:.2f}")
        cc4.metric("Jobs placed / mo", f"{last['Jobs placed J (per mo)']:.2f}")
        if last["Net proceeds π ($/mo)"] > 0:
            st.success("System is net-positive in the current simulated state.")
        else:
            st.warning("Not net-positive under current assumptions. Adjust levers: increase value per lb, reduce scrap/downtime, grow subscribers, or reduce costs.")

    with tabs[1]:
        st.markdown("## DSGE Model (Definitions + Equations)")
        with st.expander("Variables (plain language)", expanded=True):
            st.markdown(r"""
- \(N_t\): participating sites  
- \(W_t\): waste available (lbs/month)  
- \(R_t\): recovery rate  
- \(S_t\): scrap rate (contamination loss)  
- \(Y_t\): yield rate  
- \(D_t\): downtime rate  
- \(F_t\): finished output (lbs/month)  
- \(P_t\): sell price ($/lb)  
- \(V_t\): internal reuse value ($/lb)  
- \(lpha_t\): proxy value ($/lb recovered)  
- \(M_t\): subscribers  
- \(\pi_t\): net proceeds ($/month)  
- \(I_t\): reinvestment ($/month)  
- \(T_t\): trainees per month (proxy)  
- \(H_t\): human capital/skills index  
""")
        with st.expander("Core equations", expanded=True):
            st.latex(r"W_t = N_t \cdot W^{site}_t")
            st.latex(r"W^r_t = W_t \cdot R_t")
            st.latex(r"F_t = W^r_t \cdot (1-S_t)\cdot Y_t \cdot (1-D_t)")
            st.latex(r"Rev^{mat}_t = (\theta F_t)P_t + ((1-\theta)F_t)V_t")
            st.latex(r"Rev^{sub}_t = M_t \cdot s_p")
            st.latex(r"\pi_t = Rev^{mat}_t + Rev^{sub}_t + \alpha_t W^r_t - Cost_t")
            st.latex(r"I_t = \gamma \cdot \max(\pi_t,0)")
            st.latex(r"H_{t+1}=(1-\delta)H_t + \phi T_t")
            st.latex(r"M_{t+1}=M_t(1-\omega_t)+\nu_t")
        st.markdown("### Time-series outputs")
        st.dataframe(df.tail(12), use_container_width=True)

        fig = plt.figure()
        plt.plot(df["Month"], df["Net proceeds π ($/mo)"])
        plt.xlabel("Month"); plt.ylabel("Net proceeds ($/mo)")
        st.pyplot(fig)

        fig2 = plt.figure()
        plt.plot(df["Month"], df["Subscribers M"])
        plt.xlabel("Month"); plt.ylabel("Subscribers")
        st.pyplot(fig2)

        fig3 = plt.figure()
        plt.plot(df["Month"], df["Recovery rate R"])
        plt.plot(df["Month"], df["Scrap S"])
        plt.plot(df["Month"], df["Downtime D"])
        plt.xlabel("Month"); plt.ylabel("Rate")
        st.pyplot(fig3)

    with tabs[2]:
        st.markdown("## Physical Pipeline (Collection → Products → Subscription)")
        st.markdown("""
**Collection** → bins + SOP + QR pickup logs  
**Transport** → backhaul/dedicated + consolidation hub  
**Pre-process** → sort + shred + wash + dry + metal removal  
**Process** → pellets/filament/injection mold  
**Package** → labeling + ESG certificate + batch traceability  
**Ship** → subscription fulfillment + e-commerce orders  
""")
        flow = pd.DataFrame([
            ("Waste available", last["Waste available lbs/mo"]),
            ("Recovered", last["Recovered lbs/mo"]),
            ("Finished output", last["Finished output lbs/mo"]),
        ], columns=["Stage", "lbs/mo"])
        st.dataframe(flow, use_container_width=True)

    with tabs[3]:
        st.markdown("## Subscription Engine")
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Subscribers (latest)", f"{last['Subscribers M']:,.0f}")
        s2.metric("Subscription revenue ($/mo)", money(last["Subscription revenue ($/mo)"]))
        s3.metric("Churn ω", pct(last["Churn ω"]))
        s4.metric("Acquisition ν (fixed)", f"{acq0:,.0f}/mo")

        fig4 = plt.figure()
        plt.plot(df["Month"], df["Subscription revenue ($/mo)"])
        plt.xlabel("Month"); plt.ylabel("Subscription revenue ($/mo)")
        st.pyplot(fig4)

    with tabs[4]:
        if role != "Admin":
            st.info("Pro Forma is visible to Admin only in this MVP.")
        else:
            st.markdown("## 5-Year Pro Forma (Admin)")
            years = 5
            df_ann = df.copy()
            df_ann["Year"] = ((df_ann["Month"] - 1) // 12) + 1
            ann = df_ann.groupby("Year").tail(1).copy()
            ann = ann[ann["Year"] <= years]
            ann["Annual gross value"] = ann["Gross value ($/mo)"] * 12.0
            ann["Annual operating cost"] = ann["Operating cost ($/mo)"] * 12.0
            ann["Annual net proceeds"] = ann["Net proceeds π ($/mo)"] * 12.0
            ann["Annual workforce reinvest"] = ann["Reinvest I ($/mo)"] * 12.0
            ann["Sites start"] = ann["Sites (N)"].shift(1).fillna(N0)
            ann["New sites"] = (ann["Sites (N)"] - ann["Sites start"]).clip(lower=0.0)
            ann["CapEx (new sites)"] = ann["New sites"] * capex_per_site
            ann["CapEx (initial)"] = 0.0
            if len(ann) > 0:
                ann.loc[ann["Year"] == 1, "CapEx (initial)"] = N0 * capex_per_site
            ann["CapEx total"] = ann["CapEx (new sites)"] + ann["CapEx (initial)"]
            ann["Cumulative net proceeds"] = ann["Annual net proceeds"].cumsum()
            ann["Cumulative reinvest"] = ann["Annual workforce reinvest"].cumsum()
            view_cols = ["Year","Sites (N)","Annual gross value","Annual operating cost","Annual net proceeds","CapEx total","Cumulative net proceeds","Annual workforce reinvest","Cumulative reinvest"]
            st.dataframe(ann[view_cols], use_container_width=True)
            fig5 = plt.figure()
            plt.plot(ann["Year"], ann["Annual net proceeds"])
            plt.xlabel("Year"); plt.ylabel("Annual net proceeds")
            st.pyplot(fig5)
            st.download_button("Download Pro Forma CSV", ann[view_cols].to_csv(index=False), "pro_forma_5yr.csv", "text/csv")

    with tabs[5]:
        snapshot = pd.DataFrame([{
            "date": str(date.today()),
            "role": role,
            "sites": float(last["Sites (N)"]),
            "waste_available_lbs_mo": float(last["Waste available lbs/mo"]),
            "recovered_lbs_mo": float(last["Recovered lbs/mo"]),
            "finished_output_lbs_mo": float(last["Finished output lbs/mo"]),
            "gross_value_mo": float(last["Gross value ($/mo)"]),
            "op_cost_mo": float(last["Operating cost ($/mo)"]),
            "net_proceeds_mo": float(last["Net proceeds π ($/mo)"]),
            "subscribers": float(last["Subscribers M"]),
            "subscription_revenue_mo": float(last["Subscription revenue ($/mo)"]),
            "reinvest_mo": float(last["Reinvest I ($/mo)"]),
            "trainees_mo": float(last["Trainees T (per mo)"]),
            "jobs_placed_mo": float(last["Jobs placed J (per mo)"]),
        }])
        st.download_button("Download Snapshot CSV", snapshot.to_csv(index=False), "snapshot.csv", "text/csv")
        st.download_button("Download Full Simulation CSV", df.to_csv(index=False), "simulation.csv", "text/csv")
