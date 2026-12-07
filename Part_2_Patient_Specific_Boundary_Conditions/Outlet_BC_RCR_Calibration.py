import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize

DEFAULT_WEIGHTS = {"shape": 1.0, "max": 1.0, "min": 1.0, "rev": 1.0}
MIN_WINDOW_FRAMES = 2      # the model minimum is searched within this many frames of the reference minimum
TERM_NAMES = {"shape": "Shape (RMSE/range)", "max": "Peak flow", "min": "Minimum flow (at its time)",
              "rev": "Reverse-flow fraction"}
MAX_ITERATIONS = 2000
X_TOL = 1e-6
F_TOL = 1e-10


# ============================================================
# 1. INPUT HELPERS
# ============================================================

def read_waveform(prompt):
    print("\n" + prompt)
    print("Paste the values on one line (spaces, tabs or commas) and press Enter,")
    print("or paste them as a column (one per line) and press Enter on an empty line,")
    print("or type the path of a .txt/.csv file with one column of values.")
    lines = []
    while True:
        line = input("> " if not lines else "")
        if not line.strip():
            if lines:
                break
            continue
        lines.append(line.strip())
        if len(lines) == 1:
            path = lines[0].strip('"\'')
            if os.path.isfile(path):                 # file path: done
                with open(path) as f:
                    lines = [f.read()]
                break
            if len(lines[0].replace(",", " ").replace(";", " ").split()) > 1:
                break                                # several values on one line: done
    tokens = " ".join(lines).replace(",", " ").replace(";", " ").split()
    values, skipped = [], 0
    for tok in tokens:
        try:
            values.append(float(tok))
        except ValueError:
            skipped += 1
    values = np.array(values)
    if skipped:
        print(f"  (ignored {skipped} non-numeric entries, e.g. a header)")
    if len(values) < 3 or not np.all(np.isfinite(values)):
        raise ValueError("The waveform needs at least 3 valid numbers.")
    print(f"  read {len(values)} values (min {values.min():.6g}, max {values.max():.6g})")
    return values


def ask_float(prompt, default=None, positive=True):
    while True:
        suffix = f" [Enter = {default:g}]" if default is not None else ""
        raw = input(f"{prompt}{suffix}: ").strip()
        if not raw and default is not None:
            return float(default)
        try:
            value = float(raw)
        except ValueError:
            print("  Enter a number.")
            continue
        if not np.isfinite(value) or (positive and value <= 0):
            print("  Enter a positive number.")
            continue
        return value


def ask_yes_no(prompt, default=False):
    hint = "[Y/n]" if default else "[y/N]"
    raw = input(f"{prompt} {hint}: ").strip().lower()
    return default if not raw else raw.startswith("y")


# ============================================================
# 2. WINDKESSEL MODEL
# ============================================================

def solve_windkessel(pressure, Q0, Rp, Rd, C, dt):
    """Backward Euler, pressure -> flow.  beta = Rd*C/dt
    Q[n+1] = ((1+beta)*P[n+1] + Rp*beta*Q[n] - beta*P[n]) / (Rd + Rp*(1+beta))"""
    beta = Rd * C / dt
    den = Rd + Rp * (1.0 + beta)
    Q = np.empty(len(pressure))
    Q[0] = Q0
    for n in range(len(pressure) - 1):
        Q[n + 1] = ((1.0 + beta) * pressure[n + 1] + Rp * beta * Q[n] - beta * pressure[n]) / den
    return Q


def periodic_windkessel(p_cycle, Rp, Rd, C, dt):
    """Exact periodic steady state over one endpoint-inclusive pressure cycle.
    The model is linear, so Pc_end = a*Pc_start + b; solve the fixed point."""
    def run(pc0):
        q = solve_windkessel(p_cycle, (p_cycle[0] - pc0) / Rp, Rp, Rd, C, dt)
        return q, p_cycle[-1] - Rp * q[-1]
    _, e0 = run(0.0)
    _, e1 = run(1.0)
    q, _ = run(e0 / (1.0 - (e1 - e0)))
    return q


def to_mri_times(q_cycle, dt, mri_times):
    q = q_cycle.copy()
    q[-1] = q[0]
    return CubicSpline(np.arange(len(q)) * dt, q, bc_type="periodic")(mri_times)


# ============================================================
# 3. ERROR TERMS AND PHYSIOLOGICAL METRICS
# ============================================================

def reverse_fraction(q):
    fwd = np.sum(np.maximum(q, 0.0))
    return np.sum(np.maximum(-q, 0.0)) / fwd if fwd > 0 else 0.0


def minimum_window(q_ref, k=MIN_WINDOW_FRAMES):
    """Index of the reference minimum (the peak backflow, or the lowest flow) and the frames
    within +-k of it, wrapping around the cycle ends (the waveform is periodic), where the
    model minimum is compared."""
    n = len(q_ref)
    i_min = int(np.argmin(q_ref))
    return i_min, np.unique((i_min + np.arange(-k, k + 1)) % n)


def error_terms(q_wk, q_ref, min_window=None):
    rng = np.ptp(q_ref)
    rmse = np.sqrt(np.mean((q_wk - q_ref) ** 2))
    if min_window is None:
        min_window = minimum_window(q_ref)
    i_min, win = min_window
    return {
        "shape": rmse / rng,
        "max": abs(q_wk.max() - q_ref.max()) / rng,
        "min": abs(q_wk[win].min() - q_ref[i_min]) / rng,
        "rev": abs(reverse_fraction(q_wk) - reverse_fraction(q_ref)),
    }, rmse


def objective_from_terms(terms, weights):
    return sum(weights[k] * terms[k] ** 2 for k in terms)


def trapezoid(y, t):
    y, t = np.asarray(y, float), np.asarray(t, float)
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(t)))


def physiological_metrics(q, times, T):
    """q: samples at the frame times, first frame at t = 0 and last at t = T."""
    return {
        "peak": q.max(), "peak_time": times[np.argmax(q)],
        "min": q.min(), "min_time": times[np.argmin(q)],
        "reverse_volume": trapezoid(np.maximum(-q, 0.0), times),
        "net_volume": trapezoid(q, times),
        "reverse_duration": trapezoid((q < 0.0).astype(float), times),
        "reverse_fraction": reverse_fraction(q),
    }


# ============================================================
# 4. MAIN
# ============================================================

def main():
    print("=" * 70)
    print("       THREE-ELEMENT WINDKESSEL (RCR) CALIBRATION - VERSION 2")
    print("            Nelder-Mead, mean-flow constrained, CGS units")
    print("=" * 70)

    # ---------------- 4.1 inputs ----------------
    ref_flow = read_waveform("ENTER REFERENCE FLOW WAVEFORM, ONE CARDIAC CYCLE [cm^3/s]:")
    pressure = read_waveform("ENTER REFERENCE PRESSURE WAVEFORM [dyne/cm^2]:")
    T = ask_float("\nCardiac cycle duration T [s]")
    dt = ask_float("Pressure sampling time step dt [s] (also used as the Windkessel step)")

    spc = int(round(T / dt))
    if spc < 2 or not np.isclose(spc * dt, T, rtol=0, atol=max(1e-10, dt * 1e-6)):
        raise ValueError(f"T = {T} s must be an integer multiple of dt = {dt} s.")
    if (len(pressure) - 1) % spc != 0:
        k = (len(pressure) - 1) / spc
        raise ValueError(
            f"{len(pressure)} pressure values do not form whole cycles of {spc} steps "
            f"({k:.3f} cycles). N cycles need N*{spc}+1 values (endpoint-inclusive).")
    n_cycles = (len(pressure) - 1) // spc

    # Frame times as in the rest of the workflow (Parts 2-3): first frame at t = 0, last at t = T
    n_mri = len(ref_flow)
    mri_times = np.linspace(0.0, T, n_mri)
    dt_flow = T / (n_mri - 1)
    min_window = minimum_window(ref_flow)
    i_min, win = min_window

    print(f"\n  detected: {n_mri} flow frames, spacing T/(N-1) = {dt_flow:.6f} s "
          f"(t = 0 ... {mri_times[-1]:.6f} s)")
    print(f"  detected: {n_cycles} pressure cycle(s) of {spc} steps; the last cycle is used for calibration")
    print(f"  reference minimum: {ref_flow[i_min]:.4g} cm^3/s at t = {mri_times[i_min]:.4f} s; the model minimum "
          f"is compared at the frames t = {', '.join(f'{x:.3f}' for x in mri_times[win])} s")

    print("\nINITIAL RCR PARAMETERS (CGS):")
    Rp0 = ask_float("Proximal resistance Rp [dyne*s/cm^5]")
    Rd0 = ask_float("Distal resistance Rd [dyne*s/cm^5]")
    C0 = ask_float("Compliance C [cm^5/dyne]")

    weights = dict(DEFAULT_WEIGHTS)
    print("\nError weights (shape, peak, minimum, reverse fraction):", weights)
    if not ask_yes_no("Use these default weights?", True):
        for k in weights:
            weights[k] = ask_float(f"  weight for {TERM_NAMES[k]}", DEFAULT_WEIGHTS[k], positive=False)

    out_dir = input("\nOutput folder [Enter = current folder]: ").strip().strip('"\'') or "."
    os.makedirs(out_dir, exist_ok=True)
    out = lambda name: os.path.join(out_dir, name)

    # ---------------- 4.2 checks and fixed total resistance ----------------
    p_cycle = pressure[-spc - 1:]
    jump = abs(p_cycle[-1] - p_cycle[0]) / np.ptp(p_cycle)
    if jump > 0.02:
        print(f"\nWARNING: the last pressure cycle is not periodic (end - start = {100 * jump:.1f}% "
              "of its range). Consider exporting a later, converged cycle.")
    if trapezoid(ref_flow, mri_times) <= 0:
        raise ValueError("Mean reference flow must be positive (outflow) to fix Rp + Rd.")
    q_mean = trapezoid(ref_flow, mri_times) / T          # time average over the cycle
    Rtot = np.mean(p_cycle[:-1]) / q_mean

    print("\n" + "=" * 70)
    print("INPUT DATA SUMMARY")
    print("=" * 70)
    print(f"Flow frames              : {n_mri}  (dt_flow = T/(N-1) = {dt_flow:.6f} s)")
    print(f"Pressure samples         : {len(pressure)}  ({n_cycles} cycle(s), dt = {dt} s)")
    print(f"Cardiac cycle duration   : {T} s")
    print(f"Mean reference flow      : {q_mean:.6g} cm^3/s")
    print(f"Mean pressure (last cyc.): {np.mean(p_cycle[:-1]):.6g} dyne/cm^2")
    print(f"Fixed Rp + Rd            : {Rtot:.6g} dyne*s/cm^5")

    # ---------------- 4.3 evaluation ----------------
    def evaluate(Rp, Rd, C):
        q_cycle = periodic_windkessel(p_cycle, Rp, Rd, C, dt)
        q_mri = to_mri_times(q_cycle, dt, mri_times)
        terms, rmse = error_terms(q_mri, ref_flow, min_window)
        return q_cycle, q_mri, terms, rmse, objective_from_terms(terms, weights)

    def unpack(y):
        alpha = 1.0 / (1.0 + np.exp(-y[0]))
        return alpha * Rtot, (1.0 - alpha) * Rtot, np.exp(y[1])

    history = []

    def objective(y):
        if not np.all(np.isfinite(y)) or abs(y[1]) > 700 or abs(y[0]) > 700:
            return 1e100
        Rp, Rd, C = unpack(y)
        try:
            _, _, terms, rmse, J = evaluate(Rp, Rd, C)
        except (ValueError, FloatingPointError, ZeroDivisionError):
            return 1e100
        if not np.isfinite(J):
            return 1e100
        n = len(history) + 1
        history.append([n, Rp, Rd, C, rmse, 100 * terms["shape"],
                        terms["shape"], terms["max"], terms["min"], terms["rev"], J])
        print(f"eval {n:4d} | Rp {Rp:10.5g} Rd {Rd:10.5g} C {C:10.4g} | "
              f"shape {terms['shape']:.4f} peak {terms['max']:.4f} min {terms['min']:.4f} "
              f"rev {terms['rev']:.4f} | J {J:.6g}")
        return J

    # Initial guess evaluated exactly as entered (its Rp + Rd may differ from the fixed total)
    init_cycle, init_mri, init_terms, init_rmse, init_J = evaluate(Rp0, Rd0, C0)
    print("\nINITIAL GUESS:")
    print(f"  global RMSE = {init_rmse:.6g} cm^3/s, NRMSE = {100 * init_terms['shape']:.3f}% of range, J = {init_J:.6g}")

    # ---------------- 4.4 optimization ----------------
    print("\n" + "=" * 70)
    print("NELDER-MEAD OPTIMIZATION")
    print("=" * 70)
    y0 = np.array([np.log(Rp0 / Rd0), np.log(C0)])     # split of the initial guess, its C
    result = minimize(objective, y0, method="Nelder-Mead",
                      options={"maxiter": MAX_ITERATIONS, "xatol": X_TOL, "fatol": F_TOL, "disp": True})
    Rp, Rd, C = unpack(result.x)
    final_cycle, final_mri, final_terms, final_rmse, final_J = evaluate(Rp, Rd, C)

    # Full supplied pressure, started from the periodic state
    full_flow = solve_windkessel(pressure, final_cycle[0], Rp, Rd, C, dt)
    full_times = np.arange(len(pressure)) * dt
    cycle_times = np.arange(spc + 1) * dt

    m_ref = physiological_metrics(ref_flow, mri_times, T)
    m_init = physiological_metrics(init_mri, mri_times, T)
    m_fin = physiological_metrics(final_mri, mri_times, T)

    # ---------------- 4.5 console results ----------------
    print("\n" + "=" * 70)
    print("                  CALIBRATION RESULTS")
    print("=" * 70)
    print(f"\nINITIAL   : Rp = {Rp0:.8g}  Rd = {Rd0:.8g}  C = {C0:.8g}")
    print(f"OPTIMIZED : Rp = {Rp:.8g}  Rd = {Rd:.8g}  C = {C:.8g}   (Rp + Rd = {Rp + Rd:.8g})")
    print(f"\n{'Error term':<24}{'Initial':>12}{'Final':>12}{'Weight':>9}")
    print("-" * 57)
    for k in DEFAULT_WEIGHTS:
        print(f"{TERM_NAMES[k]:<24}{init_terms[k]:>12.5f}{final_terms[k]:>12.5f}{weights[k]:>9g}")
    print(f"{'Objective J':<24}{init_J:>12.6g}{final_J:>12.6g}")
    print(f"\nGlobal RMSE : initial {init_rmse:.6g}  final {final_rmse:.6g} cm^3/s")
    print(f"Global NRMSE (RMSE / range of the reference): initial {100 * init_terms['shape']:.2f} %  ->  "
          f"final {100 * final_terms['shape']:.2f} %")
    print(f"\n{'Metric':<26}{'Reference':>12}{'Initial RCR':>13}{'Optimized':>12}")
    print("-" * 63)
    for key, label in [("peak", "Peak flow [cm3/s]"), ("peak_time", "Peak time [s]"),
                       ("min", "Minimum flow [cm3/s]"), ("min_time", "Minimum time [s]"),
                       ("reverse_volume", "Reverse volume [cm3]"), ("net_volume", "Net volume [cm3]"),
                       ("reverse_fraction", "Reverse fraction [-]")]:
        print(f"{label:<26}{m_ref[key]:>12.5g}{m_init[key]:>13.5g}{m_fin[key]:>12.5g}")
    print(f"\nEvaluations: {len(history)}   success: {result.success}   message: {result.message}")

    # ---------------- 4.6 files ----------------
    np.savetxt(out("Calibrated_Waveforms.txt"), np.column_stack((mri_times, ref_flow, init_mri, final_mri)),
               delimiter="\t", comments="", fmt="%.10g",
               header="Time_s\tMRI_Flow_cm3_s\tInitial_RCR_Windkessel_Flow_cm3_s\tOptimized_RCR_Windkessel_Flow_cm3_s")
    np.savetxt(out("Windkessel_Full_Pressure_and_Flow.txt"), np.column_stack((full_times, pressure, full_flow)),
               delimiter="\t", comments="", fmt="%.10g",
               header="Time_s\tPressure_dyne_cm2\tWindkessel_Flow_cm3_s")
    np.savetxt(out("Windkessel_Final_Cardiac_Cycle.txt"), np.column_stack((cycle_times, p_cycle, final_cycle)),
               delimiter="\t", comments="", fmt="%.10g",
               header="Time_s\tPressure_dyne_cm2\tWindkessel_Flow_cm3_s")
    hist = np.array(history)
    np.savetxt(out("RCR_Optimization_History.txt"), hist, delimiter="\t", comments="", fmt="%.10g",
               header="Evaluation\tRp_dyne_s_cm5\tRd_dyne_s_cm5\tC_cm5_dyne\tGlobal_RMSE_cm3_s\t"
                      "Global_NRMSE_percent\tE_shape\tE_peak\tE_min\tE_reverse_fraction\tObjective")

    with open(out("RCR_Calibration_Results.txt"), "w") as f:
        f.write("THREE-ELEMENT WINDKESSEL RCR CALIBRATION (VERSION 2)\n" + "=" * 60 + "\n\n")
        f.write("METHOD\nNelder-Mead on split Rp/(Rp+Rd) and C; Rp+Rd fixed by mean pressure / mean flow;\n"
                "periodic steady state of the last pressure cycle;\n"
                "J = sum w_k * E_k^2 over shape, peak, minimum and reverse-fraction errors\n\n")
        f.write("INPUT INFORMATION\n")
        f.write(f"Cardiac cycle duration = {T:.10g} s\nPressure time step = {dt:.10g} s\n")
        f.write(f"Pressure cycles supplied = {n_cycles} (last one used)\n")
        f.write(f"Flow frames = {n_mri}, spacing = T/(N-1) = {dt_flow:.10g} s (first at 0, last at T)\n")
        f.write(f"Pressure periodicity (end-start)/range = {100 * jump:.3f} %\n")
        f.write(f"Fixed Rp+Rd = {Rtot:.10g} dyne*s/cm^5\n")
        f.write(f"Reference minimum = {ref_flow[i_min]:.10g} cm^3/s at t = {mri_times[i_min]:.6g} s; model minimum "
                f"compared at the frames t = {', '.join(f'{x:.4g}' for x in mri_times[win])} s\n\n")
        f.write("WEIGHTS\n" + "".join(f"{TERM_NAMES[k]} = {weights[k]:.10g}\n" for k in weights) + "\n")
        f.write(f"INITIAL PARAMETERS\nRp = {Rp0:.10g} dyne*s/cm^5\nRd = {Rd0:.10g} dyne*s/cm^5\nC = {C0:.10g} cm^5/dyne\n\n")
        f.write(f"OPTIMIZED PARAMETERS\nRp = {Rp:.10g} dyne*s/cm^5\nRd = {Rd:.10g} dyne*s/cm^5\nC = {C:.10g} cm^5/dyne\n\n")
        f.write("ERROR TERMS (initial / final)\n")
        for k in DEFAULT_WEIGHTS:
            f.write(f"{TERM_NAMES[k]} = {init_terms[k]:.10g} / {final_terms[k]:.10g}\n")
        f.write(f"Objective = {init_J:.10g} / {final_J:.10g}\n")
        f.write(f"Global RMSE = {init_rmse:.10g} / {final_rmse:.10g} cm^3/s\n")
        f.write(f"Global NRMSE (RMSE / range of the reference) = {100 * init_terms['shape']:.4g} % / "
                f"{100 * final_terms['shape']:.4g} %\n\n")
        f.write("PHYSIOLOGICAL METRICS (reference / initial / optimized)\n")
        for key in m_ref:
            f.write(f"{key} = {m_ref[key]:.10g} / {m_init[key]:.10g} / {m_fin[key]:.10g}\n")
        f.write(f"\nOPTIMIZER\nEvaluations = {len(history)}\nSuccess = {result.success}\nMessage = {result.message}\n")

    # ---------------- 4.7 plots ----------------
    plt.figure(figsize=(11, 6))
    plt.plot(mri_times, ref_flow, "o-", lw=2, label="Reference flow (MRI)")
    plt.plot(mri_times, init_mri, "--", lw=2, label="Initial RCR Windkessel")
    plt.plot(mri_times, final_mri, "^-", lw=2, label="Optimized RCR Windkessel")
    plt.axhline(0, color="black", lw=0.8)
    plt.xlabel("Time [s]"); plt.ylabel("Flow rate [cm³/s]"); plt.xlim(0, T)
    plt.title("Reference vs initial and optimized Windkessel flow"); plt.legend(); plt.grid(True)
    plt.tight_layout(); plt.savefig(out("Calibrated_Waveform_Comparison.png"), dpi=300)

    plt.figure(figsize=(11, 6))
    plt.plot(full_times, full_flow, lw=1.8, label="Optimized Windkessel flow")
    for c in range(1, n_cycles):
        plt.axvline(c * T, color="gray", ls=":", lw=0.8)
    plt.axvspan((n_cycles - 1) * T, n_cycles * T, color="tab:orange", alpha=0.08, label="Calibrated (last) cycle")
    plt.xlabel("Time [s]"); plt.ylabel("Flow rate [cm³/s]")
    plt.title("Optimized Windkessel flow over the supplied pressure"); plt.legend(); plt.grid(True)
    plt.tight_layout(); plt.savefig(out("Windkessel_Full_Cycle_History.png"), dpi=300)

    plt.figure(figsize=(10, 6))
    plt.semilogy(hist[:, 0], hist[:, 10], ".", ms=4, alpha=0.5, label="Each evaluation")
    plt.semilogy(hist[:, 0], np.minimum.accumulate(hist[:, 10]), lw=2, label="Best so far")
    plt.xlabel("Objective function evaluation"); plt.ylabel("Objective J (log scale)")
    plt.title("Nelder-Mead optimization history"); plt.legend(); plt.grid(True, which="both", alpha=0.4)
    plt.tight_layout(); plt.savefig(out("RCR_Optimization_Convergence.png"), dpi=300)

    plt.figure(figsize=(10, 6))
    best = np.minimum.accumulate(hist[:, 10])
    is_best = np.r_[True, hist[1:, 10] <= best[:-1]]
    for col, k in zip((6, 7, 8, 9), DEFAULT_WEIGHTS):
        vals = hist[:, col].copy()
        last = vals[0]
        for i in range(len(vals)):             # error terms of the best point so far
            last = vals[i] if is_best[i] else last
            vals[i] = last
        plt.semilogy(hist[:, 0], np.maximum(vals, 1e-8), lw=1.8, label=TERM_NAMES[k])
    plt.xlabel("Objective function evaluation"); plt.ylabel("Error term of best point (log scale)")
    plt.title("Evolution of the error terms"); plt.legend(); plt.grid(True, which="both", alpha=0.4)
    plt.tight_layout(); plt.savefig(out("RCR_Phase_Error_Convergence.png"), dpi=300)

    print("\nGenerated files in", os.path.abspath(out_dir))
    for name in ["RCR_Calibration_Results.txt", "Calibrated_Waveforms.txt",
                 "Windkessel_Full_Pressure_and_Flow.txt", "Windkessel_Final_Cardiac_Cycle.txt",
                 "RCR_Optimization_History.txt", "Calibrated_Waveform_Comparison.png",
                 "Windkessel_Full_Cycle_History.png", "RCR_Optimization_Convergence.png",
                 "RCR_Phase_Error_Convergence.png"]:
        print("  " + name)
    plt.show()


if __name__ == "__main__":
    main()