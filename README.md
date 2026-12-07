# 4DFlowCFD

**An open-source workflow for patient-specific cardiovascular CFD driven by 4D Flow MRI: from the scanner's DICOM files to calibrated boundary conditions, and from the simulation back to a voxel-by-voxel comparison with the patient's own measurement.**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Python 3](https://img.shields.io/badge/python-3-blue.svg)
![CFD: SimVascular](https://img.shields.io/badge/CFD-SimVascular-informational.svg)

4D Flow MRI measures how blood moves inside the body: its velocity in three directions, in 3D, over a whole heartbeat. 4DFlowCFD uses that measurement **twice**:

1. **To build the simulation.** The measured velocities at the aortic inlet become the inflow of the CFD model, and the measured flows at the outlets set its outlet resistances and compliance (RCR Windkessel models).
2. **To check the simulation.** The CFD results are put back on the patient's MRI grid, given the scan's own noise, and compared with the measurement plane by plane, voxel by voxel and cap by cap.

**In five steps:**

| Step | What happens | In plain words |
|---|---|---|
| **1. MRI → arrays** | *Part 1* turns the scanner's DICOM files into one `.h5` file of velocities | read the scan |
| **2. 3D model** | the aorta is segmented and meshed in SimVascular | build the geometry |
| **3. Boundary conditions** | *Part 2* takes the inflow profile and the outlet flows from the MRI and calibrates an RCR model for each outlet | tell the model what the patient does |
| **4. Simulation** | 1D and 3D CFD in SimVascular | let the model run |
| **5. Comparison** | *Part 3* maps the CFD onto the MRI grid, makes a mock MRI with the scan's noise, and compares both with the patient | see how close the model is |

Every step uses the exact image geometry (voxel spacing, orientation and origin), so the model and the MRI share one coordinate system: no manual alignment, scaling or shifting.

---

## Contents

- [Highlights](#highlights)
- [Workflow](#workflow)
- [Repository structure](#repository-structure)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Conventions](#conventions)
- [Checks built into the workflow](#checks-built-into-the-workflow)
- [Example results](#example-results)
- [Limitations and good practice](#limitations-and-good-practice)
- [Roadmap](#roadmap)
- [Citing](#citing)
- [License](#license)

---

## Highlights

- **Patient-specific inlet profile.** The MRI velocity (u, v, w) on every inlet-cap node and frame, interpolated in time, in SimVascular's bct format. The cap edge is set to zero to satisfy no-slip, the measured flow rate is preserved at every time point, and the cycle closes without a jump.
- **Flow waveform of any cap**, by triangle integration, with SimVascular's sign convention.
- **The full chain, from images to validation:** 3D model creation and the 1D simulation happen in SimVascular, and the scripts provide and check what goes in and out of them: the patient's inflow for the 1D model, its outlet pressures for the calibration, the boundary conditions for the 3D model.
- **RCR calibration per outlet**, following in part the flow-based approach of Black et al. (2023). Three-element Windkessel (Rp, Rd, C) fitted to a reference flow waveform under a given pressure. It solves the exact periodic steady state, fixes Rp + Rd from mean pressure / mean flow, and matches the waveform shape, the peak, the backflow (at the time it is measured) and the reverse-flow fraction.
- **4D arrays of the CFD and artificial (mock) MRI.** The CFD results become files identical in layout to the patient's (same voxels, axes, signs, units, frames and VENC):
  - the CFD on the MRI grid, with partial volume at the wall;
  - a mock MRI: the same, with phase encoding (aliasing above VENC), the scan's resolution and the patient's noise level.
- **CFD vs 4D Flow MRI comparison.** One file, one run, one `SUMMARY.md`:
  - flow through planes every 2 mm from inlet to outlet, per segment (cut where each branch's flow leaves), and in every branch;
  - u, v, w, axial velocity and speed along each data set's own centreline; cross-sections and any slices you choose;
  - voxel-by-voxel agreement of the velocity vectors, next to the best score possible with the scan's noise;
  - every cap measured exactly as Part 2 measures it, so the patient waveform on a cap is the one the simulation was built from;
  - built-in checks: the noise band, the measuring method on the mock MRI, VENC aliasing and wall blur.
- **Reproducible runs.** Every script records every value it used (`run_settings.json`) and describes its outputs (`README.txt`). Random noise uses a fixed seed.
- **Few dependencies.** NumPy, SciPy, Matplotlib, h5py, pydicom (scikit-image for the comparison). Built-in readers for SimVascular's `.vtp`/`.vtu` files.

---

## Workflow

```mermaid
flowchart TD
    MRI[("4D Flow MRI · DICOM<br/>magnitude + phase for each<br/>velocity direction (x, y, z),<br/>every frame")]

    subgraph S1["① Part 1 · MRI to arrays"]
        direction TB
        A1["DICOM to 4D arrays conversion<br/>read and sort the series<br/>by trigger time"] --> A2["Phase → velocity<br/>u, v, w with the VENC"]
        A2 --> H[("mri_data.h5<br/>u, v, w · magnitudes · VENC · dx")]
    end

    subgraph S2["② 3D model · SimVascular"]
        direction TB
        G1[/"Paths and segmentation"/] --> G2[/"Solid model,<br/>flat inlet and outlets"/]
        G2 --> CAPS[("Caps .vtp")]
        G2 --> MESH[("Volume mesh")]
    end

    subgraph S3["③ Part 2 · Boundary conditions"]
        direction TB
        C1["Patient-specific velocity profile<br/>and flow rate application<br/>MRI velocities on the cap nodes"] --> BCT[("Inlet velocity profile .bct<br/>no-slip edge, flow kept,<br/>closed cycle")]
        C1 --> QIN[("Inflow waveform")]
        C1 --> QOUT[("Outlet flow waveforms")]
        QIN --> D1[/"1D simulation<br/>initial RCRs"/]
        D1 --> CHK{"Outlet pressures<br/>plausible?"}
        CHK -- "no: revise the RCRs" --> D1
        CHK -- "yes" --> R1["Outflow RCR values calibration<br/>fit Rp, Rd, C to each<br/>outlet's MRI flow"]
        QOUT --> R1
        R1 --> RCR[("Calibrated<br/>Rp, Rd, C")]
    end

    subgraph S4["④ 3D simulation · SimVascular"]
        direction TB
        CFD[/"3D CFD until the cycle repeats"/] --> VTU[("Last cycle .vtu")]
    end

    subgraph S5["⑤ Part 3 · CFD vs MRI"]
        direction TB
        SA["4D arrays of the CFD and<br/>artificial (mock) MRI creation<br/>CFD on the patient's voxels and frames"] --> GRID[("CFD_on_MRI_grid.h5<br/>the CFD, 1-to-1 with the MRI")]
        SA --> MOCK[("CFD_MRI_like.h5 · mock MRI<br/>+ the scan's noise, VENC, blur")]
        GRID -- "flows and<br/>signed velocities" --> SC["CFD vs 4D Flow MRI comparison<br/>centreline, planes every 2 mm,<br/>own ROI per data set"]
        MOCK -- "speeds, noise band,<br/>method checks" --> SC
        SC --> O1["01 Flow along the vessel<br/>02 Velocity along the centreline<br/>03 Cross-sections · 04 Slices"]
        SC --> O2["05 Voxel by voxel<br/>06 Caps · 07 Checks"]
        O1 --> SUM[("SUMMARY.md<br/>every key number")]
        O2 --> SUM
    end

    MRI --> A1
    MRI --> G1
    H --> C1
    CAPS --> C1
    BCT --> CFD
    RCR --> CFD
    MESH --> CFD
    VTU --> SA
    H -. "patient data" .-> SA
    H -. "patient data" .-> SC

    style S1 fill:#f9fafb,stroke:#9ca3af
    style S2 fill:#f9fafb,stroke:#9ca3af
    style S3 fill:#f9fafb,stroke:#9ca3af
    style S4 fill:#f9fafb,stroke:#9ca3af
    style S5 fill:#f9fafb,stroke:#9ca3af
    classDef repo fill:#dbeafe,stroke:#1d4ed8,color:#0b1b3f,stroke-width:2px;
    classDef ext fill:#f3f4f6,stroke:#6b7280,color:#111827,stroke-dasharray:4 3;
    classDef data fill:#fef3c7,stroke:#b45309,color:#3b2405;
    classDef dec fill:#fee2e2,stroke:#b91c1c,color:#450a0a;
    classDef out fill:#dcfce7,stroke:#15803d,color:#052e16;
    class A1,A2,C1,R1,SA,SC repo;
    class G1,G2,D1,CFD ext;
    class MRI,H,CAPS,MESH,BCT,QIN,QOUT,RCR,VTU,GRID,MOCK data;
    class CHK dec;
    class O1,O2,SUM out;
```

**Legend:** blue = scripts in this repository · grey dashed = steps done in SimVascular · yellow = files and data · red = a check you make before going on · green = results.

**Why two CFD files in Part 3?** Flows and velocity components are compared with the clean CFD on the MRI grid: random noise cancels in them. Speed (velocity magnitude) is compared with the mock MRI: speed is never negative, so noise always raises it, in the patient too, and only a CFD with the same noise is a fair match. The mock MRI also gives the noise band (how much one noisy measurement scatters) and checks that the measuring method returns the true CFD flow.

| Part | What it does | Main output |
|---|---|---|
| **1. MRI to HDF5** | Converts the DICOM magnitude and phase series into 4D velocity arrays | `mri_data.h5` |
| *(3D model)* | Patient-specific geometry in SimVascular: segmentation of the MRI images, solid model, caps and volume mesh | model, caps `.vtp`, mesh |
| **2. Boundary conditions** | Inlet velocity profile and inflow / outlet flow waveforms from the MRI | bct file, `.flow` files |
| *(1D simulation)* | 1D model of the same geometry, driven by the patient's inflow, with initial RCRs | outlet pressure waveforms |
| **2. RCR calibration** | Rp, Rd, C of each outlet, from its MRI flow waveform under its 1D pressure | calibrated Rp/Rd/C |
| *(3D simulation)* | 3D CFD in SimVascular with the bct inlet and the calibrated RCR outlets | `.vtu` results |
| **3. CFD vs MRI** | Puts the CFD results in the patient's MRI format and compares them with the measurement | comparison tables and figures |

Steps in *italics* are done in SimVascular (or another CFD package) and are not part of this repository; the scripts provide and check their inputs and outputs.

---

## Repository structure

```text
4DFlowCFD/
├── README.md                     this file
├── LICENSE                       MIT
├── requirements.txt
├── Part_1_MRI_to_h5_format/
│   ├── Main_Code/                notebook + DicomData.py + h5functions.py
│   └── Supporting materials/     DICOM inspection utilities (metadata, VENC, sequence names)
├── Part_2_Patient_Specific_Boundary_Conditions/
│   ├── README.md                 inputs, settings, method and outputs of each script
│   ├── Patient_Specific_BC_Velocity_Application.py   patient-specific velocity profile (bct) + flow rate of any cap
│   └── Outlet_BC_RCR_Calibration.py                  outflow RCR (Rp, Rd, C) calibration of one outlet
└── Part_3_CFD_to_MRI_Comparison/
    ├── README.md                 inputs, settings, method and outputs of each script
    ├── 4D_Array_CFD_and_Artificial_(Mock)_MRI_Creation.py   CFD results -> patient MRI format (CFD on the grid + mock MRI)
    └── Final_Comparison.py                                  CFD vs 4D Flow MRI comparison; SUMMARY.md
```

---

## Installation

```bash
git clone https://github.com/dpetrolekas/4DFlowCFD.git
cd 4DFlowCFD
pip install -r requirements.txt
```

Python 3 with `numpy`, `scipy`, `matplotlib`, `h5py`, `pydicom`.
Optional: `pyvista` or `meshio` (faster reading of large `.vtu` files).

---

## Quick start

All scripts of Parts 2 and 3 work the same way:

1. Open the script and edit the **`SETTINGS`** block at the top. Usually only the file paths; the rest has working defaults.
2. Run it: `python script.py` in a terminal, or `%run script.py` in Jupyter / Spyder.
3. Answer the questions it asks (period, frames, caps, …). Press **Enter** to keep a default. Set `"interactive": False` to run with `SETTINGS` only.
4. Read the summary it prints, then the `README.txt` in its output folder.

### Part 1: DICOM → HDF5
Run the notebook in `Part_1_MRI_to_h5_format/Main_Code/` on a folder with three magnitude and three phase series (one per velocity encoding), each with one sub-folder per trigger time. The result is one `.h5` file. Its layout is described under [Conventions](#conventions). The utilities in `Supporting materials/` help inspect the DICOM metadata, the VENC and the sequence names first.

### Patient-specific 3D model (SimVascular)
Build the geometry from the patient's images in SimVascular:
1. **Image:** load the MRI (magnitude/anatomical series). The SimVascular image files `<image>.vti` + `<image>.vti.hdr` hold the exact image geometry, which Parts 2 and 3 can also use.
2. **Paths and segmentation:** centrelines along the aorta and its branches, and lumen contours along them.
3. **Solid model:** loft the contours, blend the junctions, and cut the inlet and outlets flat.
4. **Caps:** export each cap as `.vtp` (ascending inlet, descending aorta and branch outlets). Parts 2 and 3 use them.
5. **Volume mesh:** fine enough near the wall and the inlet. A mesh-independence check is good practice.

The model and the MRI share one coordinate system through the image geometry, so no manual alignment is needed later.

### Part 2: boundary conditions
1. **Inlet profile and outlet waveforms:** run the velocity profile and flow rate application (`Patient_Specific_BC_Velocity_Application.py`) once per cap.
   - **On the inlet cap**, the boundary condition is `03_Temporal_interpolation/bc_complete_interpolation_correction.txt`.
   - **On each outlet cap**, the flow waveform is in `04_Flow_rate/`.
   - The **inlet cap's flow waveform** (`04_Flow_rate/<cap>_interpolated.flow`) is the patient-specific inflow for the 1D simulation. Check which sign convention your 1D solver expects for inflow: the file uses SimVascular's, inflow negative.
2. **1D simulation (SimVascular 1D solver or similar):** run the 1D model of the same geometry with the patient's inflow and an initial RCR at every outlet.
   - **Initial RCRs:** your choice, but realistic, e.g. from earlier simulations or the literature. Values far from physiological give pressures far from physiological, and the calibration inherits them.
   - **Always check the outlet pressures** before using them: realistic systolic, diastolic and mean values (the patient's cuff pressure if available, otherwise a normal adult range), a plausible waveform shape, and a converged, repeating last cycle. If not, revise the initial RCRs and run again.
   - **Time step:** 1D models need a small time step, because they resolve pressure waves travelling at the pulse-wave speed. Choose the time step and the save interval so that both divide T exactly.
   - The converged last cycle gives each outlet's **pressure waveform** for the calibration.
3. **RCR calibration:** run the outflow RCR values calibration (`Outlet_BC_RCR_Calibration.py`) once per outlet. It asks for:
   - **reference flow:** one cycle, one column, values from t = 0 to T;
   - **pressure:** that outlet's pressure from the 1D simulation, one or more whole cycles at time step dt (end point included);
   - **T and dt;**
   - **initial Rp, Rd, C:** your own starting values;
   - **error weights:** shape, peak, minimum, reverse fraction.

   The defaults are 1, 1, 1, 1. Raise the minimum-flow weight (e.g. 5 or 10) when a brief measured backflow must be reproduced at its time.

### 3D simulation
Use the Part 2 bct file on the inlet and the calibrated RCRs on the outlets. In SimVascular's RCR input the order is **Rp, C, Rd**. Run until the outlet flows and pressures repeat from cycle to cycle, and keep the last cycle.

### Part 3: comparison
1. **4D arrays of the CFD and artificial (mock) MRI creation** (`4D_Array_CFD_and_Artificial_(Mock)_MRI_Creation.py`):
   - **inputs:** the patient's original `.h5`, the image geometry (DICOM folder, SimVascular `.vti` + `.hdr`, or stored in the `.h5`), the results folder, the numbers of the first and last `.vtu` file of the last cycle (both included), and T;
   - **outputs:** `CFD_on_MRI_grid.h5` (the CFD on the MRI grid) and `CFD_MRI_like.h5` (the mock MRI).
2. **CFD vs 4D Flow MRI comparison** (`Final_Comparison.py`):
   - **inputs:** the patient's `.h5`, both files above (`CFD_on_MRI_grid.h5` for flows and signed velocities, `CFD_MRI_like.h5` for speeds, the noise band and the checks), T, the vessel, branch and segment names, optional slices and cap `.vtp` files, and the figure frames;
   - **outputs:** `01_Flow/`, `02_Velocity/`, `03_Cross_sections/`, `04_Slices/`, `05_Voxel_statistics/`, `06_Caps/`, `07_Checks/` and `SUMMARY.md`.

The per-part READMEs give every input, setting and output in detail:
[Part 2](Part_2_Patient_Specific_Boundary_Conditions/README.md) · [Part 3](Part_3_CFD_to_MRI_Comparison/README.md).

---

## Conventions

These conventions are shared by every script. They're what allows the parts to work together without manual conversions.

**Units**

| Quantity | MRI files (`.h5`) | CFD side (caps, bct, `.vtu`, RCR) |
|---|---|---|
| Length | voxel spacing `dx` in mm | cm |
| Velocity | m/s | cm/s |
| Flow | — | cm³/s |
| Pressure | — | dyne/cm² (1 mmHg = 1333.2 dyne/cm²) |
| Resistance, compliance | — | dyne·s/cm⁵, cm⁵/dyne |

**HDF5 layout (Part 1, mirrored by the mock MRI creation)**

| Key | Content |
|---|---|
| `u`, `v`, `w` | velocity components, shape `[t, k, j, i]`, m/s |
| `mag_u`, `mag_v`, `mag_w` | magnitude images of each encoding |
| `venc_u`, `venc_v`, `venc_w` | VENC per encoding, m/s |
| `triggerTimes` | frame trigger times, ms |
| `dx` | voxel spacing |
| `image_matrix`, `image_origin` | optional: image geometry, stored by the velocity profile application on request |

**Velocity axes.** `u`, `v`, `w` run along `+i`, `+j`, `−k` of the image (`velocity_axes` in each script). The scripts rotate them into the CFD frame and back. Change this setting only if your data uses a different convention.

**Time.** The N MRI frames span the cycle from t = 0 to t = T, with the last frame at T: `t_k = k·T/(N−1)`. For 24 frames and T = 0.98 s, the frame step is 0.0426 s, matching the scanner's trigger times. The same convention is used by every script.

**Flow sign.** As in SimVascular: positive = out of the model. Inflow through an inlet cap is negative.

**Image geometry.** Voxel → model coordinates use the exact image matrix and origin (`P = T·ijk + origin`). They come from the DICOM headers, the SimVascular `.vti` / `.vti.hdr`, or the `.h5` itself.

---

## Checks built into the workflow

| Where | What is checked |
|---|---|
| Velocity profile and flow rate application | cap position on the MRI (figure), flow direction, mean velocity at peak; the volume before and after the inlet corrections, with a warning if the cycle closure changes the flow noticeably |
| Outflow RCR values calibration | periodicity of the pressure cycle; NRMSE before → after; peak, timing, backflow and net volume against the reference |
| 4D arrays and mock MRI creation | mesh volume vs voxelised volume; the time of every MRI frame; the patient's measured noise and VENC |
| CFD vs 4D Flow MRI comparison | each data set's ROI on every plane, marked ok / limited / unreliable with its reason; branch planes where the CFD's branch volume is constant; the measuring method on the mock MRI (must return the CFD's flow); the noise band of one measurement; VENC aliasing; wall blur and noise of the mock MRI against the scan; distance between the patient's and the model's centreline |

A useful overall check: the volume per cycle through the inlet should equal the sum over the outlets (mass conservation), in the MRI references, in the calibrated RCRs and in the converged simulation.

---

## Example results

Part 1: a sagittal slice of the example thoracic-aorta data. Magnitude and phase in DICOM format (top), and as 4D arrays (bottom):
<p align="center">
  <img width="450" alt="DICOM magnitude" src="https://github.com/user-attachments/assets/1daa793e-0d9e-4809-b2c2-3b06c7faf800" />
  <img width="450" alt="DICOM phase" src="https://github.com/user-attachments/assets/6f4b2d56-04cd-42ae-af7a-00e6f9021a5d" />
</p>
<p align="center">
  <img width="450" alt="4D array magnitude" src="https://github.com/user-attachments/assets/1d946e64-fe87-48dc-9b41-49526fe154df" />
  <img width="450" alt="4D array phase" src="https://github.com/user-attachments/assets/a6abc58c-4b49-4e01-896c-c0bd57e38491" />
</p>

Part 2: (a) patient-specific inlet velocity profile at selected time points, (b) inflow waveform, (c) reference parabolic profile:
<p align="center">
  <img width="900" alt="Patient-specific inlet profile" src="https://github.com/user-attachments/assets/696f169a-3a31-4011-87e1-67cf247140c8" />
</p>

Part 3: CFD results in 4D-array form (right) compared with the in vivo 4D Flow MRI (left), and velocity magnitude in predefined ROIs, (b) ascending aorta, (c) proximal to the LCCA, (d) proximal to the LSA, (e) upper descending aorta, for (i) 4D Flow MRI, (ii) patient-specific inlet and (iii) parabolic inlet:
<p align="center">
  <img width="440" alt="CFD in MRI format" src="https://github.com/user-attachments/assets/12ccecca-d82e-4ff1-a7ce-5c2501aad974" />
  <img width="460" alt="4D Flow MRI" src="https://github.com/user-attachments/assets/8b3d2880-ea8f-41e2-8c29-eb912989a690" />
</p>
<p align="center">
  <img width="900" alt="ROI comparison" src="https://github.com/user-attachments/assets/2788905c-93d1-4217-be7c-d8a9daafc202" />
</p>

---

## Limitations and good practice

- **MRI resolution.** Voxels of a few millimetres and tens of frames per cycle smooth out fine detail and the near-wall layer. Velocities at the vessel edge are partial-volume values, which is why the inlet edge is set to zero.
- **Measured split.** Outlet references inherit the accuracy of the MRI planes they come from. Check the inflow against the sum of the outflows before calibrating.
- **Three-element Windkessel.** Under a given pressure, the RCR flow can only follow that pressure: it cannot rise again while the pressure falls. Diastolic features beyond that need a different model or a different pressure.
- **Plausible pressures.** The calibration fits each outlet to its 1D pressure, so check those pressures first: realistic levels and shape, and close to the patient's cuff pressure when available.
- **Convergence.** Calibrate on a converged pressure cycle. Compare the CFD only on a converged cycle (flows and pressures repeating).
- **Rigid walls.** If the 3D model has rigid walls, it has no wall compliance, unlike the 1D model or the real aorta. Keep this in mind when comparing pressures and waveforms.
- **CFD software.** The workflow is designed mainly for SimVascular and CRIMSON: it reads their cap files (.vtp), volume results (.vtu) and image files (.vti + .hdr), writes their inlet format (bct) and follows their                          conventions (units in cm, flow positive out of the model, RCR order Rp, C, Rd). Other CFD packages (e.g. ANSYS Fluent, OpenFOAM, COMSOL) may use other file formats, units, sign conventions or boundary-                     condition inputs, so their results may need converting first, and some steps may not work without changes.

---

## Roadmap

- **Anatomy from flow (experimental):** a 3D model of the aorta segmented directly from the 4D flow velocities, aligned with the measurement by construction.
- **Part 1 robustness:** sorting slices by position, pairing series by encoding direction, reading the VENC directly from the vendor tags, and storing the image geometry.

---

## Citing

If you use 4DFlowCFD in your research, please cite this repository:

```bibtex
@software{petrolekas_4dflowcfd,
  author = {Petrolekas, Dimitrios},
  title  = {4DFlowCFD: patient-specific cardiovascular CFD driven by 4D Flow MRI},
  url    = {https://github.com/dpetrolekas/4DFlowCFD}
}
```

4DFlowCFD builds on the following work. Please cite it as well where relevant:

- **Part 1** (DICOM to 4D arrays) is based on the 4DFlowNet framework:
  E. Ferdian, A. Suinesiaputra, D. J. Dubowitz, D. Zhao, A. Wang, B. Cowan, A. A. Young. *4DFlowNet: Super-Resolution 4D Flow MRI Using Deep Learning and Computational Fluid Dynamics.* Frontiers in Physics 8:138 (2020). [doi:10.3389/fphy.2020.00138](https://doi.org/10.3389/fphy.2020.00138)
- **The RCR calibration** (Part 2) follows in part the flow-based calibration of three-element Windkessel parameters from 4D Flow MRI of:
  S. M. Black, C. Maclean, P. Hall Barrientos, K. Ritos, A. McQueen, A. Kazakidi. *Calibration of patient-specific boundary conditions for coupled CFD models of the aorta derived from 4D Flow-MRI.* Frontiers in Bioengineering and Biotechnology 11:1178483 (2023). [doi:10.3389/fbioe.2023.1178483](https://doi.org/10.3389/fbioe.2023.1178483)

---

## License

Released under the [MIT License](LICENSE). Code derived from third-party software remains subject to its original license.
