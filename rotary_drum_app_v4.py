import streamlit as st
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

st.set_page_config(layout="wide")
st.title("Rotary Drum Filter – Continuous Rotation Model (Polymath → Python) — v4")

st.markdown("""
This web app reproduces the **Appendix B: Continuous Rotation Model for Rotary Drum Filters**
from Nancy Greencorn’s thesis, implemented in Python with Streamlit.  
Version v4 runs the simulation in segments so that backwash events truly reset the water level
and partially recover porosity (cleaning).""")

st.sidebar.header("🔧 Model Parameters (inputs)")

# Flowrate input in m3/h -> convert to m3/s
Qi_m3h = st.sidebar.number_input("Inlet Flowrate Qᵢ (m³/h)", min_value=0.0, value=216.0, step=1.0, format="%.2f")
Qi = float(Qi_m3h) / 3600.0

# Other inputs
Cs = st.sidebar.number_input("Solids Concentration Cₛ (g/m³)", min_value=0.0, value=4.99, step=0.01, format="%.4f")
rpm = st.sidebar.number_input("Drum Speed (rev/min)", 0.0, value=2.72, step=0.01, format="%.3f")
B = st.sidebar.number_input("Particle Surface Coefficient B (m²/g)", 0.0, value=0.09, step=0.01, format="%.4f")

# Geometry (diameter input)
D = st.sidebar.number_input("Drum Diameter D (m)", min_value=0.0, value=1.194, step=0.01, format="%.4f")
R = D / 2.0
L = st.sidebar.number_input("Drum Length L (m)", min_value=0.0, value=1.22, step=0.01, format="%.4f")

alphas = st.sidebar.slider("Screen Ratio ψₛ", 0.01, 1.0, 0.582, step=0.01)
e0 = st.sidebar.slider("Initial Porosity ε₀", 0.01, 1.0, 0.55, step=0.01)
a0 = 0.28
a1 = 0.65
st.sidebar.markdown(f"- Using equation 3.12 constants: **a0 = {a0}**, **a1 = {a1}**")

n_elements = st.sidebar.slider("Number of Elements", 10, 200, 52)
t_final = st.sidebar.number_input("Simulation Time (s)", min_value=1, value=240, step=1)

# Backwash settings
st.sidebar.header("🧼 Backwash settings")
backwash_interval = st.sidebar.number_input("Backwash interval (s) — time between start of backwashes", min_value=0.0, value=180.0, step=1.0)
backwash_duration = st.sidebar.number_input("Backwash duration (s)", min_value=0.0, value=5.0, step=0.1)
fs = st.sidebar.number_input("Fraction of drum submerged fs", min_value=0.0, max_value=1.0, value=0.471, step=0.01)

# Porosity cleaning/recovery factor (new)
cleaning_recovery = st.sidebar.slider("Porosity Recovery Factor ε_clean (0=no recovery,1=full clean)", 0.0, 1.0, 0.5, step=0.05)

# --- Head loss estimate (Eq.3.12) shown in sidebar ---
eps = max(1e-6, e0)
area_submerged = max(1e-9, alphas * 2 * np.pi * R * fs * L)
U_est = Qi / area_submerged if area_submerged>0 else 0.0
g = 9.81
head_loss_m = a0 * (U_est / eps) + a1 * (U_est / eps) ** 2 - (U_est ** 2) / (2 * g)
head_loss_mm = head_loss_m * 1000.0
st.sidebar.header("📐 Calculated (instant) values")
st.sidebar.write(f"Estimated superficial velocity U (m/s): **{U_est:.5f}**")
st.sidebar.write(f"Estimated head loss (Eq.3.12) (mm): **{head_loss_mm:.3f}**")
st.sidebar.caption("Head loss computed from estimated mean U = Qi / (α·circ_submerged·L). This is an approximation for initial h0.")

# Derived parameters
A = 2 * R * L + 1.295
pi = np.pi
w = 2 * pi * rpm / 60 if rpm != 0 else 0.0
dtheta = 2 * pi / n_elements if n_elements != 0 else 2 * pi / 52
tstop = pi / w if w != 0 else 0.0

def U_func(h_local, a0_local=a0, a1_local=a1):
    denom = (a0_local + np.sqrt(a0_local ** 2 + 4.0 * h_local * a1_local))
    denom = np.where(denom == 0, 1e-9, denom)
    return 2.0 * h_local / denom

def model_ode(t, y):
    h = y[0]
    e = y[1:]
    n = len(e)
    U = np.zeros(n)
    for i in range(n):
        if w == 0 or t < (tstop - dtheta * i / w):
            U[i] = 0.0
        else:
            U_local = U_func(h)
            U[i] = U_local * e[i] / 2.0
    Qo = alphas * R * L * dtheta * np.sum(U)
    deltaQ = 0.0 if t < tstop else (Qi - Qo)
    dhdt = deltaQ / A
    dedt = np.zeros(n)
    for i in range(n):
        if t < 0.1:
            dedt[i] = (e0 - e[i]) / 0.01
        else:
            dedt[i] = -B * Cs * U[i]
    return np.concatenate(([dhdt], dedt))

# Initial start level from head loss
h0 = max(0.0, head_loss_m)
# initial porosity vector
e_init = np.ones(n_elements) * e0

# Prepare times for segments based on backwash schedule
if backwash_interval <= 0:
    # no backwash: single segment for whole simulation
    segments = [(0.0, float(t_final))]
else:
    segments = []
    t = 0.0
    # schedule: backwash occurs at times: backwash_interval, backwash_interval + cycle_time, ...
    cycle = backwash_interval + backwash_duration
    # We'll create segments between backwash start and next backwash start (excluding backwash durations)
    next_bw_start = backwash_interval
    while t < t_final:
        seg_end = min(next_bw_start, t_final)
        if seg_end > t:
            segments.append((t, seg_end))
        # jump over backwash duration
        t = min(next_bw_start + backwash_duration, t_final)
        next_bw_start += cycle
    # if final time not reached, add tail
    if t < t_final:
        segments.append((t, t_final))

# Run segmented simulation
t_all = np.array([])
y_all = np.empty((1 + n_elements, 0))
y0 = np.concatenate(([h0], e_init))
current_time = 0.0
for seg_idx, (t_start, t_end) in enumerate(segments):
    if t_end <= t_start:
        continue
    # integrate from t_start to t_end
    t_eval_seg = np.linspace(t_start, t_end, max(2, int( (t_end - t_start) * 50 )))
    try:
        sol = solve_ivp(model_ode, (t_start, t_end), y0, t_eval=t_eval_seg, rtol=1e-6, atol=1e-8)
        t_seg = sol.t
        y_seg = sol.y
    except Exception as ex:
        st.error(f"Solver error in segment {seg_idx}: {ex}")
        break

    # append results (avoid duplicating time point at segment boundary)
    if t_all.size == 0:
        t_all = t_seg
        y_all = y_seg
    else:
        # drop first point of segment to avoid overlap
        t_all = np.concatenate((t_all, t_seg[1:]))
        y_all = np.concatenate((y_all, y_seg[:,1:]), axis=1)

    # After segment ends, if next event is a backwash (i.e., segment end equals a bw start), perform backwash reset
    # Determine if this segment ended because of a backwash start
    # A backwash start occurs at times: k * cycle + backwash_interval
    if backwash_interval > 0:
        # check if t_end is within tolerance of any backwash start < t_final
        cycle = backwash_interval + backwash_duration
        # compute k = round((t_end - backwash_interval)/cycle) and check proximity
        if abs(t_end - backwash_interval) < 1e-6 or (t_end > backwash_interval and abs((t_end - backwash_interval) % cycle) < 1e-6):
            # perform reset: set h to h0, and apply porosity recovery
            last_y = y_seg[:, -1].copy()
            # apply porosity recovery: move porosity toward e0 by cleaning_recovery fraction
            e_last = last_y[1:]
            e_recovered = e_last + cleaning_recovery * (e_init - e_last)
            # new initial condition after backwash (at end of backwash duration)
            # we assume water level resets to h0 at the end of backwash
            y0 = np.concatenate(([h0], e_recovered))
            # advance current_time to end of backwash to set next segment start properly
            # (but segments were already constructed to skip backwash durations)
        else:
            # no backwash here, continue with last state
            y0 = y_seg[:, -1].copy()
    else:
        y0 = y_seg[:, -1].copy()

# If no results, initialize empty arrays
if t_all.size == 0:
    st.error("No simulation results (check inputs).")
else:
    # Plot results
    col1, col2 = st.columns([1,2])
    with col1:
        st.subheader("Input summary")
        st.write(f"Qi = {Qi_m3h:.3f} m³/h  (={Qi:.6f} m³/s)")
        st.write(f"Cs = {Cs:.4f} g/m³")
        st.write(f"Drum D = {D:.4f} m  (R = {R:.4f} m), L = {L:.4f} m")
        st.write(f"Backwash interval = {backwash_interval:.1f} s, duration = {backwash_duration:.1f} s")
        st.write(f"Porosity recovery factor = {cleaning_recovery:.2f}")
        st.write(f"Start water level (from Eq3.12) = {h0:.6f} m ({h0*1000:.2f} mm)")
    with col2:
        st.subheader("Results plots")
        fig, ax = plt.subplots(1,2, figsize=(12,4))
        ax[0].plot(t_all, y_all[0,:], color='tab:blue', label='h(t)')
        # Mark backwash intervals visually (start lines)
        if backwash_interval > 0:
            cycle = backwash_interval + backwash_duration
            bw_starts = np.arange(backwash_interval, t_final, cycle)
            for bw in bw_starts:
                ax[0].axvline(bw, color='red', linestyle='--', alpha=0.6)
                ax[0].text(bw, np.max(y_all[0,:])*0.9, "Backwash", rotation=90, color='red', fontsize=8, va='top')
        ax[0].set_xlabel("Time (s)")
        ax[0].set_ylabel("Water level h (m)")
        ax[0].set_title("Water Level vs Time (with Backwash)")
        ax[0].grid(True)

        mean_e = np.mean(y_all[1:,:], axis=0)
        ax[1].plot(t_all, mean_e, color='tab:green', label='mean ε(t)')
        ax[1].set_xlabel("Time (s)")
        ax[1].set_ylabel("Average porosity ε")
        ax[1].set_title("Porosity vs Time (with Cleaning)")
        ax[1].grid(True)

        st.pyplot(fig)

st.caption("Notes: Simulation is segmented between backwashes. At each backwash porosity moves toward ε0 by the cleaning_recovery fraction and water level resets to h0.")