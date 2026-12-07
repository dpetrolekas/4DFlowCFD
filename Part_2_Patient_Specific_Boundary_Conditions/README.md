# Part 2: Patient-Specific Boundary Conditions

| Step | Script | Purpose |
|---|---|---|
| Patient-specific velocity profile and flow rate application | `Patient_Specific_BC_Velocity_Application.py` | inlet velocity profile (bct) and flow-rate waveform of any cap |
| Outflow RCR values calibration | `Outlet_BC_RCR_Calibration.py` | RCR Windkessel (Rp, Rd, C) of an outlet from its MRI flow waveform |

Typical order: run the velocity profile and flow rate application on the inlet cap (velocity profile) and on each
outlet cap (flow waveform), then the RCR calibration for each outlet, with that outlet's reference flow waveform and a
pressure waveform for it (e.g. from a 1D model of the same patient).

---

## Patient-specific velocity profile and flow rate application
`Patient_Specific_BC_Velocity_Application.py`

### Input
* the 4D flow file from Part 1 (`.h5`, or `.npz`) with u, v, w as `[t, k, j, i]` in m/s
* one cap of the CFD model (`.vtp` from SimVascular: inlet or outlet)
* the image geometry: from the 4D file if it holds `image_matrix` and `image_origin`, otherwise from the
  SimVascular image files `<image>.vti` and `<image>.vti.hdr` (the script then offers to store it in the `.h5`)

Asked at run time: the cardiac period and the number of temporal interpolation points.

### Settings (top of the script)
`data_file`, `cap_file`, `simvascular_vti` (and `simvascular_hdr`, default `<vti>.hdr`), `period_s`,
`n_interp_points` (default 201, 0 = none), `output_dir`.
The data conventions (`array_axes`, `velocity_axes`, units) match the Part 1 files and normally stay unchanged.

### What it does
* **A. Velocity profile on the cap:** cap nodes → voxel coordinates with the exact image geometry
  (`ijk = T⁻¹(P − origin)`); u, v, w interpolated trilinearly at every node and frame; rotated into the CFD
  frame and converted to cm/s; cubic-spline interpolation in time.
* **B. Flow rate:** for every triangle, the area × (mean velocity of its 3 nodes · outward normal), summed over the cap.
  Positive = out of the model (as SimVascular), so inflow through an inlet is negative.
* Time axis: the N MRI frames are spread from 0 to T, `t_k = k·T/(N−1)`.
* **C. Inlet boundary condition** (applied to the bct files only; the flow-rate results stay the raw MRI):
  * the cap edge nodes are set to 0, since they are also wall nodes (no-slip), and the flow rate is restored at every
    time point by a small uniform through-plane velocity on the interior nodes (`bc_zero_wall_edge`);
  * the last 0.1 s of the cycle (diastole) is blended smoothly into t = 0, so the profile repeats without a jump
    (`bc_cycle_blend_s`). If this changes the flow noticeably, the script warns: the end of the cycle is then not quiet,
    which usually means the period or the frame times need checking.
  * The uncorrected MRI velocities are kept as `*_raw_MRI.txt`; the numbers are in `inlet_bc_corrections.txt`.

### Output (one folder per run, with a README.txt)
```text
01_Cap_geometry/            cap_info.txt, 1_cap_coor.txt, cap_connectivity.txt
02_Spatial_interpolation/   Cap_interpolated_timesteps.txt, bc_interpolated_cm_corrected.txt (inlet BC),
                            bc_interpolated_cm_raw_MRI.txt, inlet_bc_corrections.txt
03_Temporal_interpolation/  bc_complete_interpolation_correction.txt (inlet BC, use this one),
                            bc_complete_interpolation_raw_MRI.txt
04_Flow_rate/               Triangles/, total_flowrate_waveform(.txt, _interpolated.txt),
                            <cap>.flow, <cap>_interpolated.flow, timing_summary.txt, cap_area_summary.txt
05_Figures/                 cap_on_mri.png, flow_waveform.png, cap_velocity_peak.png
06_ParaView/                cap_velocity.pvd + one .vtp per MRI frame
run_settings.json, README.txt
```
The bct files use the format `np nl` / `x y z nl id` / `u v w t`.

---

## Outflow RCR values calibration
`Outlet_BC_RCR_Calibration.py`

Calibrates Rp, Rd and C of one outlet so that the RCR flow, driven by a reference pressure waveform, matches a
reference (4D flow MRI) flow waveform. All units CGS.

The procedure follows in part the flow-based calibration of three-element Windkessel parameters from 4D Flow MRI of
Black et al. (2023), *Calibration of patient-specific boundary conditions for coupled CFD models of the aorta derived
from 4D Flow-MRI*, Front. Bioeng. Biotechnol. 11:1178483, [doi:10.3389/fbioe.2023.1178483](https://doi.org/10.3389/fbioe.2023.1178483).

### Input (asked at run time)
1. reference flow waveform [cm³/s]: one cardiac cycle, one value per MRI frame
2. reference pressure [dyne/cm²]: one or more cycles, sampled every dt, endpoint-inclusive
3. cardiac cycle duration T [s]
4. pressure time step dt [s]
5. initial Rp, Rd, C
6. error weights (optional, Enter keeps the defaults)
7. output folder (optional, Enter = current folder)

Waveforms can be pasted or given as the path of a one-column `.txt` / `.csv` file.
The flow frames are placed from t = 0 to t = T (`t_k = k·T/(N−1)`), as in the rest of the workflow.

### Method
* Rp + Rd = mean(P) / mean(Q_ref), exact for a periodic RCR, so the net cycle volume is matched;
  Nelder–Mead optimises the split Rp/(Rp + Rd) and C.
* Periodic steady state over the last pressure cycle, solved exactly (no initial flow Q0 needed).
* Objective `J = w_shape·E_shape² + w_max·E_max² + w_min·E_min² + w_rev·E_rev²`
  (waveform shape, systolic peak, minimum flow / peak backflow, reverse-flow fraction). Works with or without backflow.
  The minimum is compared **at its time**: the model minimum within ±2 frames of the reference minimum, so the
  backflow has to appear when the MRI shows it. Raise the minimum-flow weight (e.g. 5) to enforce it more strongly.
* The results report the global NRMSE (RMSE / range of the reference) before and after calibration.

### Output
`RCR_Calibration_Results.txt`, `Calibrated_Waveforms.txt`, `Windkessel_Full_Pressure_and_Flow.txt`,
`Windkessel_Final_Cardiac_Cycle.txt`, `RCR_Optimization_History.txt`, `Calibrated_Waveform_Comparison.png`,
`Windkessel_Full_Cycle_History.png`, `RCR_Optimization_Convergence.png`, `RCR_Phase_Error_Convergence.png`.
