# Part 3: CFD Results to 4D Flow MRI Comparison

| Step | Script | Purpose |
|---|---|---|
| 4D arrays of the CFD and artificial (mock) MRI creation | `4D_Array_CFD_and_Artificial_(Mock)_MRI_Creation.py` | CFD results → two files in exactly the patient's MRI format: the CFD on the MRI grid, and a mock MRI (the CFD with the scan's noise) |
| CFD vs 4D Flow MRI comparison | `Final_Comparison.py` | the complete comparison with the patient: flow along the vessel, velocity, cross-sections, slices, voxel statistics, caps and checks; writes `SUMMARY.md` |

Run the mock MRI creation once per simulation, then the comparison with the patient file and its two output files.

---

## 4D arrays of the CFD and artificial (mock) MRI creation
`4D_Array_CFD_and_Artificial_(Mock)_MRI_Creation.py`

### Input
* the **original** patient 4D flow file from Part 1 (`.h5`; `.npz` also accepted). It is only read: it gives
  the grid, the number of frames, the VENC and the patient's noise level.
* the image geometry: from the 4D file (`image_matrix`, `image_origin`), otherwise from the DICOM files or the
  SimVascular image files (`<image>.vti` + `.vti.hdr`)
* the folder with the CFD results of the last cardiac cycle (`all_results_XXXXX.vtu`)

### Main settings
`mri_file`, `geometry_source` (`"dicom"` / `"simvascular"`), `dicom_folder` or `simvascular_vti`, `cfd_folder`,
`cfd_pattern`, `cfd_first` / `cfd_last`, `period_s`, `cfd_dt_s` (None = T/(files − 1)), `window_ms`
(time span of one MRI frame: 0 = an instant, the default; None = T/(N − 1); a number = that span in ms), `venc_m_s` (None = from the file), `make_mri_like`,
`acquired_matrix` (`"auto"` = from the DICOM), `noise_mode` (`"patient"`, `"sigma"` or `"snr_db"`), `output_dir`.

### What it does
1. **Voxelisation** (once): every MRI voxel is sampled at s × s × s points (`supersampling`, default 2);
   each point is located in its tetrahedron of the CFD mesh → fluid fraction of every voxel (partial volume),
   mask (fluid fraction ≥ 0.5) and interpolation weights reused for every time step.
2. **Velocity components:** CFD frame (cm/s) → image axes → u, v, w with the patient's signs → m/s
   (the exact inverse of Part 2).
3. **Time:** every MRI frame `t_k = k·T/(N−1)` is the CFD velocity at that time (`window_ms` = 0), or averaged over the
   frame's acquisition window if one is set.
4. **Two output files in the patient format:**
   * `CFD_on_MRI_grid.h5`: clean partial-volume velocity;
   * `CFD_MRI_like.h5`: mock MRI. Velocity → phase with the patient's VENC (aliases above it), complex
     signal of blood and static tissue, loss of resolution (k-space cropped to the acquired matrix and
     zero-filled back), complex Gaussian noise with a fixed seed (reproducible).

### Output (one folder, with a README.txt)
```text
CFD_on_MRI_grid.h5, CFD_MRI_like.h5
01_Voxelisation/    voxelisation_report.txt
02_Time/            time_report.txt
03_MRI_imitation/   imitation_report.txt
04_Figures/         slice_check_peak.png, mean_speed_in_vessel.png
run_settings.json, README.txt
```

---

## CFD vs 4D Flow MRI comparison
`Final_Comparison.py`

One independent file; runs as a `.py` file or pasted into a Jupyter cell.

### Method
- **Each data set on its own ROI**, on every plane, found by the same rule: the connected region of high systolic
  speed (above 30 % of the plane's 95th-percentile speed, frames around peak systole) overlapping the CFD lumen,
  widened by 1 mm for the slow layer at the wall, kept within the CFD wall + 3 mm. Checked on the mock MRI against the
  exact CFD: it recovers the CFD flow within about 1 %.
- **Every plane is measured and counted; the quality of each ROI is marked** (`07_Checks/roi_quality.csv`):
  - *ok*;
  - *limited*: the flow region is joined to flow outside the vessel (a neighbouring vessel, e.g. the pulmonary artery
    next to the ascending aorta): the ROI is cut back to the CFD wall + 1 mm;
  - *unreliable*: no own ROI could be found reliably (no flow signal; flow that does not run along the vessel,
    coherence < 0.5: noise; ROI much smaller or larger than the CFD lumen or mostly outside it; ROI outside the
    image). The plane is measured on the CFD lumen + 1 mm, included in every number, and marked (red × in the flow
    chart, dashed patient line, red note). Inside an aneurysm sac a jet through part of the lumen is normal.
  - a branch is marked "unreliable" when fewer than half of its measuring planes have an own ROI; its numbers are
    still given.
- **Branches placed where their flow leaves the main vessel**: where the CFD's net volume through the main vessel's
  planes steps down by that branch's own CFD volume (`01_Flow/branches.csv`: `takeoff_mm`, `flow_leaves_from_mm`,
  `flow_leaves_to_mm`). A branch centreline starts where the skeletons meet, inside the main vessel, and can run along
  it for 10-20 mm before it leaves, so that point (`takeoff_where_centrelines_meet_mm`) lies downstream of the
  opening. The segments are cut where the flow leaves: the first ends where the first branch's flow starts to leave,
  the last starts where the last branch's flow has left. Where no clear step is found, the meeting point is used and
  a note says so.
- **Planes cut by the model's inlet / outlet caps** (CFD flow incomplete there) are included and marked.
- **Each of the two CFD files is used where it is the fair comparison:**
  - **CFD** (`CFD_on_MRI_grid.h5`): the simulation on the patient's grid (same voxels, frames, layout, units and
    partial volume at the wall), nothing random added. Compared with the patient for every **flow** and **signed
    velocity**: flow rates, waveforms, net volumes, branches, caps, pulse wave, u / v / w, axial velocity,
    through-plane profiles, and the voxel-by-voxel agreement of the velocity vectors (r, direction angle). Random
    noise would only add a ± error to these.
  - **Mock MRI** (`CFD_MRI_like.h5`): the CFD plus the scan's noise (measured from the patient) and phase wrapping at
    VENC. Used for four things: (1) **speed** (velocity magnitude, mean speed voxel by voxel, speed images): speed is
    always ≥ 0, so noise raises it, in the patient too; also the **best possible** voxel-by-voxel score (mock MRI vs
    CFD), what a CFD equal to the truth would score against data with this noise; (2) **checking the method**: the ROIs found
    on the noisy mock MRI must give back the CFD's flow; (3) **the noise band**: how much one noisy measurement
    scatters (mock MRI vs CFD on the same ROI), shaded in the flow figures and given per segment, branch and cap;
    patient-CFD differences inside it cannot be told from noise; (4) **scanner effects**: VENC (aliasing) and blur,
    compared with the patient.
- **Questions**: the vessel name, the branch names (no default) and the segment names.
- **Frames for the cross-section and slice figures** are asked (peak systole, all frames, or chosen frames); each
  frame gets its own figure and colour scale.

### Inputs (asked at run time; every answer can also be set in `SETTINGS`)
| Question | Example |
|---|---|
| Original patient 4D flow file | `mri_data.h5` |
| CFD on the MRI grid | `CFD_on_MRI_grid.h5` |
| Mock MRI | `CFD_MRI_like.h5` |
| Cardiac period T (s) | `0.98` |
| Name of the main vessel | `aorta` |
| Branch names, in the order they leave it (`none` = numbered) | `BCT LCCA LSA` |
| Names of 3 segments: before the first branch, between, after the last | `ascending arch descending` |
| Slices (optional): orientations, then index(es) per orientation | `axial` / `coronal` / `sagittal` / `none`; numbers or `auto` |
| Cap / plane `.vtp` files (optional), one per question | path / `none` to stop |
| Frames for the cross-section and slice figures | `peak` / `all` / frame numbers |
| Output folder | default `CFD_vs_MRI_comparison` next to the script |

### Outputs
```
SUMMARY.md                     every key number, with how to read it (also printed at the end)
run_settings.json              every setting of this run
01_Flow/                       flow_vs_distance.png/.csv (peak flow and net volume vs distance, limited ROIs and left-out
                               planes marked), flow_space_time.png, flow_waveforms_at_stations.png (aorta stations and
                               branches), pulse_wave.png/.csv, errors_flow.csv (per segment), branches.csv
02_Velocity/                   centreline_velocity_peak.png (u, v, w, velocity magnitude, axial velocity along each data
                               set's own centreline), axial_velocity_space_time.png, centreline_velocity.csv,
                               errors_centreline_velocity.csv
03_Cross_sections/             cross_sections_frameXX.png (one per chosen frame): speed maps with each data set's ROI,
                               patient maximum over the cycle, velocity profile across the vessel
04_Slices/                     (if asked) one figure per slice and chosen frame: maps with each ROI, mean velocity magnitude
                               (patient vs mock MRI, CFD as a thin line) and flow, or through-slice velocity where the
                               slice runs along the vessel (patient vs CFD, mock MRI as a thin line); slices.csv
05_Voxel_statistics/           voxel_stats.csv, speed_difference.png, per segment and branch: mean speed patient vs mock
                               MRI; r of u, v, w, direction angle and spread of the speed differences patient vs CFD,
                               next to the best possible with this noise (mock MRI vs CFD). Unreliable patient data
                               hatched and noted; bars far off the scale cut, with their true value
06_Caps/                       (if caps given) caps.csv, caps_flow.png (with the noise band),
                               caps_flow_waveforms_part2_sign.csv. The patient on each cap itself, exactly as Part 2
                               measures it (trilinear velocities at the cap nodes, triangle area x mean node velocity .
                               normal), so its waveform equals Part 2's total_flowrate_waveform.txt for that cap; the
                               CFD on the cap's plane moved cap_offset_mm (5 mm) into the model, on its own ROI (on the
                               cap itself the CFD reads low: beyond the model's own inlet / outlet there is no flow)
                               The mock MRI waveform (the CFD + the noise) is drawn too, here and in
                               flow_waveforms_at_stations.png. Check only, in caps.csv: the patient also on that
                               plane with its own ROI (columns patient_plane)
07_Checks/                     roi_quality.csv (every plane: ROI area and status, reason, noise band),
                               branch_planes.csv, edge_profile.png (speed across the wall: patient, mock MRI, CFD),
                               mock_mri_checks.json (the four checks), mock_vs_cfd_voxel_stats.csv
```

**Errors.** nRMSE = RMSE / range of the patient waveform, given over the whole cycle and in systole only (frames where
the patient waveform exceeds 20 % of its peak). Over the whole cycle the many diastolic frames, where both waveforms
are near zero and agree, lower it; the systolic value and the absolute peak error show the size of a systolic
mismatch. `SUMMARY.md` starts with the key numbers and has a table of the flow error over the whole cycle and in
systole per segment, plus the first 50 mm after the last branch.

**Reading the results.** Velocity magnitude = √(u²+v²+w²), always ≥ 0 and includes swirl; axial velocity = the part
along the vessel that carries the flow (negative = backflow). Compare net volumes per cycle for mass conservation
(a compliant vessel stores blood in systole; a rigid CFD does not). The whole-vessel voxel row can hide opposite
differences in its segments: read the segments.

Requires numpy, scipy, matplotlib, scikit-image (+ h5py for .h5). Typical run time: under a minute to a few minutes.
