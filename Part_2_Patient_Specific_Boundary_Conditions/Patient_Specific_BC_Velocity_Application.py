import json
import os
import re
import sys
import zlib

import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from scipy.interpolate import CubicSpline

# =============================================================================
# SETTINGS: defaults for the questions asked at run time
# =============================================================================
SETTINGS = {
    "interactive": True,          # False = take every value below without asking
    "data_file": r"Your path\mri_data.h5",
    "cap_file": r"Your path\Ascending_cap.vtp",
    "simvascular_vti": r"Your path\Images\4d_v3.vti",   # used only if the 4D file has no geometry
    "simvascular_hdr": None,      # None = <vti path> + ".hdr"
    "period_s": None,             # cardiac period [s]; asked at run time
    "n_interp_points": 201,       # temporal interpolation points; 0 = none; asked at run time
    # Inlet boundary-condition corrections applied to the bct files (the flow-rate results stay the raw MRI):
    "bc_zero_wall_edge": True,    # velocity 0 on the cap edge nodes (they belong to the no-slip wall) and the
                                  # flow rate restored at every time point by a small uniform through-plane addition
    "bc_cycle_blend_s": 0.10,     # the last part of the cycle (s, in diastole) is blended smoothly into t = 0 so the
                                  # profile repeats without a jump (the MRI's last frame never equals its first); 0 = off
    "output_dir": None,           # None = "<cap name>_results" next to this script

    # ---- data conventions (normally left unchanged) -------------------------------
    "components": None,           # None = auto-detect ("u","v","w"), ("vx","vy","vz"), ...
    "time_axis": 0,
    "velocity_unit": "m/s",
    "array_axes": ("k", "j", "i"),                       # stored spatial axes of your HDF5: [t, k, j, i]
    "velocity_axes": {"u": "+i", "v": "+j", "w": "-k"},  # = your Step 5 convention U=w, V=u, W=-v
    "cap_unit": "cm",
    "reference_area_cm2": None,   # optional area to compare with (e.g. from ParaView)
    "save_geometry_to_data_file": None,                  # None = ask (only for .h5 files)
}
UNIT_TO_CM_S = {"m/s": 100.0, "cm/s": 1.0, "mm/s": 0.1}
UNIT_TO_CM = {"cm": 1.0, "mm": 0.1, "m": 100.0}
COMMON_NAMES = [("u", "v", "w"), ("vx", "vy", "vz"), ("U", "V", "W")]
_VTK_DT = {"Float32": "<f4", "Float64": "<f8", "Int32": "<i4", "Int64": "<i8", "UInt8": "<u1",
           "UInt32": "<u4", "UInt64": "<u8", "Int8": "<i1", "Int16": "<i2", "UInt16": "<u2"}


# =============================================================================
# 1. INPUT HELPERS
# =============================================================================
def ask(cfg, prompt, default=None, cast=str, check=None):
    """Ask on the console (Enter keeps the default). Non-interactive: return the default."""
    while True:
        if not cfg["interactive"]:
            raw = ""
        else:
            shown = f" [Enter = {default}]" if default not in (None, "") else ""
            try:
                raw = input(f"{prompt}{shown}: ").strip().strip('"').strip("'")
            except EOFError:
                raw = ""
        if raw == "":
            if default in (None, ""):
                if not cfg["interactive"]:
                    raise ValueError(f"No value for: {prompt}")
                print("  A value is required.")
                continue
            raw = default
        try:
            value = cast(raw)
        except (TypeError, ValueError):
            print("  Invalid value, try again.")
            if not cfg["interactive"]:
                raise
            continue
        if check is not None:
            message = check(value)
            if message:
                print("  " + message)
                if not cfg["interactive"]:
                    raise ValueError(message)
                continue
        return value


def exists(path):
    return None if os.path.isfile(path) else f"File not found: {path}"


# =============================================================================
# 2. READERS
# =============================================================================
def read_cap(path):
    """Cap nodes (n,3), triangles (m,3), GlobalNodeID (n,) or None, stored cell normals (m,3) or None."""
    try:
        import pyvista as pv
        mesh = pv.read(path)
        if not mesh.is_all_triangles:
            mesh = mesh.triangulate()
        tris = mesh.faces.reshape(-1, 4)[:, 1:].astype(int)
        gid = np.asarray(mesh.point_data["GlobalNodeID"]).astype(int) if "GlobalNodeID" in mesh.point_data else None
        nrm = np.asarray(mesh.cell_data["Normals"], float) if "Normals" in mesh.cell_data else None
        return np.asarray(mesh.points, float), tris, gid, nrm
    except ImportError:
        pass

    raw = open(path, "rb").read()
    cut = raw.find(b"<AppendedData")
    head = (raw[:cut] if cut >= 0 else raw).decode("latin-1")
    root = re.search(r"<VTKFile([^>]*)>", head).group(1)
    hdr_t = "<u8" if 'header_type="UInt64"' in root else "<u4"
    compressed = "vtkZLibDataCompressor" in root
    m = re.search(rb"<AppendedData\s+encoding=\"(\w+)\"\s*>\s*_", raw)
    app = raw[m.end():] if m else None
    if m and m.group(1) != b"raw":
        raise NotImplementedError("base64-encoded .vtp: install pyvista (pip install pyvista)")

    def array(tag):
        dtype = np.dtype(_VTK_DT[re.search(r'type="(\w+)"', tag).group(1)])
        fmt = re.search(r'format="(\w+)"', tag).group(1)
        if fmt == "ascii":
            body = re.search(re.escape(tag) + r"(.*?)</DataArray>", head, re.S).group(1)
            return np.array(body.split(), dtype)
        if fmt != "appended":
            raise NotImplementedError("binary inline .vtp: install pyvista (pip install pyvista)")
        buf = app[int(re.search(r'offset="(\d+)"', tag).group(1)):]
        hs = np.dtype(hdr_t).itemsize
        if not compressed:
            n = int(np.frombuffer(buf[:hs], hdr_t)[0])
            return np.frombuffer(buf[hs:hs + n], dtype)
        nb = int(np.frombuffer(buf[:hs], hdr_t)[0])
        sizes = np.frombuffer(buf[:hs * (3 + nb)], hdr_t)[3:]
        p, out = hs * (3 + nb), b""
        for s in sizes:
            out += zlib.decompress(buf[p:p + int(s)])
            p += int(s)
        return np.frombuffer(out, dtype)

    def named(section, name):
        block = re.search(rf"<{section}[^>]*>(.*?)</{section}>", head, re.S)
        if not block:
            return None
        for t in re.findall(r"<DataArray[^>]*>", block.group(1)):
            if re.search(r'Name="(\w+)"', t).group(1) == name:
                return array(t)
        return None

    points = array(re.search(r"<Points>\s*(<DataArray[^>]*>)", head).group(1)).reshape(-1, 3).astype(float)
    polys = re.search(r"<Polys>(.*?)</Polys>", head, re.S).group(1)
    tags = {re.search(r'Name="(\w+)"', t).group(1): t for t in re.findall(r"<DataArray[^>]*>", polys)}
    conn, offs = array(tags["connectivity"]).astype(int), array(tags["offsets"]).astype(int)
    lengths = offs - np.r_[0, offs[:-1]]
    if not np.all(lengths == 3):
        raise ValueError("The cap contains non-triangular cells; triangulate it (e.g. in ParaView) or install pyvista.")
    gid = named("PointData", "GlobalNodeID")
    nrm = named("CellData", "Normals")
    return (points, conn.reshape(-1, 3), None if gid is None else gid.astype(int),
            None if nrm is None else nrm.reshape(-1, 3).astype(float))


def _open(path):
    ext = os.path.splitext(path)[1].lower()
    if ext in (".h5", ".hdf5", ".hdf"):
        import h5py
        return h5py.File(path, "r")
    if ext == ".npz":
        return np.load(path)
    raise ValueError(f"Unsupported 4D file '{ext}' (use .h5/.hdf5 or .npz)")


def read_simvascular_geometry(vti, hdr):
    tag = re.search(r"<transform_lps([^/]*)/>", open(hdr).read())
    if tag is None:
        raise ValueError(f"No <transform_lps> entry in {hdr}")
    T = np.zeros((3, 3))
    for i, j, val in re.findall(r't(\d)(\d)="([^"]+)"', tag.group(1)):
        T[int(i), int(j)] = float(val)
    T[np.abs(T) < 1e-12] = 0.0
    with open(vti, "rb") as fh:
        head = fh.read(4096).decode("latin-1")
    o = np.array(re.search(r'Origin="([^"]+)"', head).group(1).split(), float)
    return T, o


# =============================================================================
# 3. WRITERS (formats of the original scripts)
# =============================================================================
def write_cap_coordinates(path, P):
    with open(path, "w") as f:
        f.write("X\tY\tZ\tU\tV\tW\n")
        for x, y, z in P:
            f.write(f"{x:.6f}\t{y:.6f}\t{z:.6f}\t0.000000\t0.000000\t0.000000\n")


def write_connectivity(path, P, tris):
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"Number of points: {len(P)}\nNumber of cells: {len(tris)}\n\n")
        for c, tri in enumerate(tris):
            f.write(f"Cell ID: {c}\nNumber of vertices: 3\n")
            for k, pid in enumerate(tri, start=1):
                x, y, z = P[pid]
                f.write(f"  Vertex {k}: Point ID = {pid}, Coordinates = ({x:.8f}, {y:.8f}, {z:.8f})\n")
            f.write("\n")


def write_interpolated_timesteps(path, P, vel):
    """Same block layout as 13_Cap_interpolated_timesteps_step_3.txt (CFD frame, cm, cm/s)."""
    with open(path, "w") as f:
        for t in range(vel.shape[0]):
            f.write(f"aligned_comp_{t}:\nx, y, z, u, v, w\n")
            np.savetxt(f, np.column_stack([P, vel[t]]), delimiter=",", fmt="%.6f")
            f.write("\n")


def write_bct(path, P, ids, times, vel):
    """bct format of the original Step 5/6: 'np nl', then per node 'x y z nl id' and nl lines 'u v w t'."""
    nl = len(times)
    with open(path, "w") as f:
        f.write(f"{len(P)} {nl}\n")
        for n in range(len(P)):
            x, y, z = P[n]
            f.write(f"{x:.6f} {y:.6f} {z:.6f} {nl} {ids[n]}\n")
            for t in range(nl):
                u, v, w = vel[t, n]
                f.write(f"{u:.6f} {v:.6f} {w:.6f} {times[t]:.6f}\n")


def write_triangle_file(path, P, tris, vel_t, time, step, cent, normals, areas, vn, q, flow_text):
    """Same content and order as the files produced by the original scripts 3-6."""
    lines = [f"Number of points: {len(P)}", f"Number of cells: {len(tris)}", f"Timestep index: {step}",
             f"Flow direction: {flow_text}", ""]
    for c, tri in enumerate(tris):
        lines += [f"Cell ID: {c}",
                  f"Centroid Velocity= ({cent[c, 0]:.8f}, {cent[c, 1]:.8f}, {cent[c, 2]:.8f})",
                  f"Normal Vector = ({normals[c, 0]:.8f}, {normals[c, 1]:.8f}, {normals[c, 2]:.8f})",
                  f"Triangle (Cell) Area= {areas[c]:.8f}",
                  f"Normal Velocity= {vn[c]:.10f}",
                  f"Flow rate= {q[c]:.10f}",
                  "Number of vertices: 3"]
        for k, pid in enumerate(tri, start=1):
            x, y, z = P[pid]
            u, v, w = vel_t[pid]
            lines.append(f"  Vertex {k}: Point ID = {pid}, Coordinates = ({x:.8f}, {y:.8f}, {z:.8f}), "
                         f"Velocities = ({u:.8f}, {v:.8f}, {w:.8f}), Time = {time:.8f}")
        lines.append("")
    lines.append(f"Total Flowrate sum= {q.sum():.10f}")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def write_vtp(path, P, tris, arrays):
    """ASCII VTK PolyData with point arrays {name: (n,) or (n,3)} for ParaView."""
    def fmt(a):
        return " ".join(f"{x:.6g}" for x in np.ravel(a))
    with open(path, "w") as f:
        f.write('<?xml version="1.0"?>\n<VTKFile type="PolyData" version="0.1" byte_order="LittleEndian">\n'
                f'<PolyData><Piece NumberOfPoints="{len(P)}" NumberOfPolys="{len(tris)}">\n<PointData>\n')
        for name, a in arrays.items():
            a = np.asarray(a)
            ncomp = 1 if a.ndim == 1 else a.shape[1]
            dtype = "Int64" if np.issubdtype(a.dtype, np.integer) else "Float32"
            f.write(f'<DataArray type="{dtype}" Name="{name}" NumberOfComponents="{ncomp}" format="ascii">'
                    f'{fmt(a)}</DataArray>\n')
        f.write('</PointData>\n<Points><DataArray type="Float32" NumberOfComponents="3" format="ascii">'
                f'{fmt(P)}</DataArray></Points>\n<Polys>'
                f'<DataArray type="Int64" Name="connectivity" format="ascii">{fmt(tris)}</DataArray>'
                f'<DataArray type="Int64" Name="offsets" format="ascii">{fmt(np.arange(1, len(tris) + 1) * 3)}</DataArray>'
                '</Polys>\n</Piece></PolyData>\n</VTKFile>\n')


# =============================================================================
# 4. CORE CALCULATIONS
# =============================================================================
def triangle_geometry(P, tris, stored_normals):
    """Per-triangle unit normals (cross product, vertex order) and areas; orientation vs stored normals."""
    cross = np.cross(P[tris[:, 1]] - P[tris[:, 0]], P[tris[:, 2]] - P[tris[:, 0]])
    mag = np.linalg.norm(cross, axis=1)
    if np.any(mag <= 1e-14):
        raise ValueError(f"{np.sum(mag <= 1e-14)} degenerate (zero-area) triangles in the cap.")
    normals, areas = cross / mag[:, None], 0.5 * mag
    if stored_normals is not None and len(stored_normals) == len(tris):
        flip = np.sum(normals * stored_normals, axis=1) < 0
        normals[flip] *= -1
        source = f"SimVascular cap normals (outward); {int(flip.sum())} triangle(s) re-oriented"
    else:
        mean = normals.mean(axis=0)
        flip = normals @ mean < 0
        normals[flip] *= -1
        source = "triangle vertex order (no stored normals found; assumed to point out of the model)"
    return normals, areas, source


def triangle_flow(vel_t, tris, normals, areas):
    cent = vel_t[tris].mean(axis=1)                       # centroid velocity = mean of 3 vertices
    vn = np.sum(cent * normals, axis=1)
    return cent, vn, areas * vn


def edge_nodes(n_nodes, tris):
    """Nodes on the cap boundary: on edges used by only one triangle."""
    e = np.sort(np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1)
    u, c = np.unique(e, axis=0, return_counts=True)
    rim = np.zeros(n_nodes, bool)
    rim[u[c == 1].ravel()] = True
    return rim


def correct_inlet_bc(times, vel, tris, normals, areas, zero_edge=True, blend_s=0.10):
    """Inlet boundary condition from the MRI velocities [time, node, xyz] (cm/s):
    1. seamless cycle: over the last blend_s seconds the velocities are blended (smoothstep weight)
       into those at t = 0, so the profile repeats without a jump;
    2. cap edge nodes set to 0 (they are wall nodes: no-slip), and the flow rate of step 1 restored at
       every time point by a uniform through-plane velocity added to the interior nodes.
    Returns the corrected velocities and a dict of numbers for the report."""
    times = np.asarray(times, float)
    flow = lambda V: np.array([triangle_flow(V[k], tris, normals, areas)[2].sum() for k in range(len(V))])
    Q_raw = flow(vel)
    V = vel.copy()
    if blend_s and blend_s > 0:
        w = np.clip((times - (times[-1] - blend_s)) / blend_s, 0.0, 1.0)
        w = w * w * (3.0 - 2.0 * w)
        V = V + w[:, None, None] * (vel[:1] - vel[-1:])
    Q_target = flow(V)
    rim = edge_nodes(vel.shape[1], tris)
    dv = np.zeros(len(times))
    if zero_edge and rim.any():
        V[:, rim] = 0.0
        n_mean = (normals * areas[:, None]).sum(0)
        n_mean /= np.linalg.norm(n_mean)
        phi = (~rim).astype(float)
        unit_flow = float(np.sum(areas * phi[tris].mean(axis=1) * (normals @ n_mean)))
        dv = (Q_target - flow(V)) / unit_flow
        V[:, ~rim] += dv[:, None, None] * n_mean[None, None, :]
    Q_fixed = flow(V)
    trap = lambda q: float(np.sum(0.5 * (q[1:] + q[:-1]) * np.diff(times)))
    info = {"edge_nodes": int(rim.sum()), "blend_s": float(blend_s or 0.0),
            "volume_raw_cm3": trap(Q_raw), "volume_fixed_cm3": trap(Q_fixed),
            "max_flow_change_cm3_s": float(np.abs(Q_fixed - Q_raw).max()),
            "max_through_plane_addition_cm_s": float(np.abs(dv).max()),
            "start_end_jump_before_cm_s": float(np.abs(vel[0] - vel[-1]).max()),
            "start_end_jump_after_cm_s": float(np.abs(V[0] - V[-1]).max())}
    return V, info


# =============================================================================
# 5. MAIN
# =============================================================================
def main(cfg=None):
    cfg = dict(SETTINGS if cfg is None else cfg)
    print("=" * 72)
    print("  CAP FLOW PIPELINE: 4D flow MRI -> velocity on a CFD cap -> flow-rate waveform")
    print("=" * 72)

    # ---------------- inputs ----------------
    cfg["data_file"] = ask(cfg, "4D flow file (.h5/.npz)", cfg["data_file"], check=exists)
    cfg["cap_file"] = ask(cfg, "Cap file (.vtp)", cfg["cap_file"], check=exists)

    P, tris, gids, stored_normals = read_cap(cfg["cap_file"])
    P = P * UNIT_TO_CM[cfg["cap_unit"]]
    cap_name = os.path.splitext(os.path.basename(cfg["cap_file"]))[0]

    f = _open(cfg["data_file"])
    try:
        keys = list(f.keys())
        comps = cfg["components"] or next((c for c in COMMON_NAMES if all(k in keys for k in c)), None)
        if comps is None:
            raise KeyError(f"No velocity components found in the 4D file. Datasets: {keys}")
        if "image_matrix" in keys and "image_origin" in keys:
            T = np.asarray(f["image_matrix"], float).reshape(3, 3)
            o = np.asarray(f["image_origin"], float).ravel()[:3]
            geo_src = "image_matrix / image_origin stored in the 4D file"
        else:
            print("\nThe 4D file has no image geometry. It is read from the SimVascular image files.")
            vti = ask(cfg, "SimVascular image (.vti)", cfg["simvascular_vti"], check=exists)
            hdr = ask(cfg, "SimVascular image header (.vti.hdr)", cfg["simvascular_hdr"] or vti + ".hdr",
                      check=exists)
            T, o = read_simvascular_geometry(vti, hdr)
            geo_src = f"SimVascular files ({os.path.basename(vti)}, {os.path.basename(hdr)})"
            cfg["simvascular_vti"], cfg["simvascular_hdr"] = vti, hdr

        shape = f[comps[0]].shape
        if len(shape) != 4:
            raise ValueError(f"'{comps[0]}' has shape {shape}; expected [time, 3 spatial axes].")
        t_ax = cfg["time_axis"] % 4
        spatial = [a for a in range(4) if a != t_ax]
        size = {cfg["array_axes"][q]: shape[spatial[q]] for q in range(3)}
        n_frames = shape[t_ax]

        # ---- cap nodes in voxel coordinates
        D = T / np.linalg.norm(T, axis=0)
        spacing_ijk = np.linalg.norm(T, axis=0)
        ijk = np.linalg.solve(T, (P - o).T).T
        lim = np.array([size["i"], size["j"], size["k"]]) - 1
        outside = ~np.all((ijk >= 0) & (ijk <= lim), axis=1)
        if outside.any():
            raise ValueError(f"{outside.sum()} of {len(P)} cap nodes fall outside the MRI volume "
                             f"(voxel range found: {ijk.min(0).round(1)} to {ijk.max(0).round(1)}, volume 0 to {lim}).\n"
                             "Check the image geometry files, the cap units and 'array_axes'.")

        # ---- read only the voxels around the cap (2-voxel margin), all frames
        lo = np.maximum(np.floor(ijk.min(0)).astype(int) - 2, 0)
        hi = np.minimum(np.ceil(ijk.max(0)).astype(int) + 2, lim)
        index = [slice(None)] * 4
        for q in range(3):
            a = "ijk".index(cfg["array_axes"][q])
            index[spatial[q]] = slice(lo[a], hi[a] + 1)
        block = {c: np.moveaxis(np.asarray(f[c][tuple(index)], float), t_ax, 0) * UNIT_TO_CM_S[cfg["velocity_unit"]]
                 for c in comps}
    finally:
        if hasattr(f, "close"):
            f.close()

    # ---- optionally store the geometry in the .h5 for next time
    is_h5 = os.path.splitext(cfg["data_file"])[1].lower() in (".h5", ".hdf5", ".hdf")
    if "SimVascular" in geo_src and is_h5:
        store = cfg["save_geometry_to_data_file"]
        if store is None:
            store = ask(cfg, "Store the image geometry in the .h5 so next time only the 4D file and cap are "
                             "needed? (y/n)", "n", cast=lambda s: s.lower().startswith("y"))
        if store:
            import h5py
            with h5py.File(cfg["data_file"], "a") as fa:
                for key, val in (("image_matrix", T), ("image_origin", o)):
                    if key in fa:
                        del fa[key]
                    fa.create_dataset(key, data=val)
                fa["image_matrix"].attrs["description"] = "columns = one voxel step along i, j, k [cm]"
                fa["image_origin"].attrs["description"] = "world position of voxel (0,0,0) [cm]"
            print("  Image geometry stored in the 4D file.")

    # ---- time axis
    print(f"\nThe 4D arrays contain {n_frames} time frames.")
    period = ask(cfg, "Cardiac period of this cycle T [s]", cfg["period_s"], cast=float,
                 check=lambda x: None if x > 0 else "The period must be positive.")
    frame_times = np.linspace(0.0, period, n_frames)          # as Step 5: last frame at t = T
    print(f"  The {n_frames} frames are placed from t = 0 to t = {period} s, every "
          f"{frame_times[1] * 1000:.3f} ms (last frame at T, as in the previous scripts).")
    n_interp = ask(cfg, f"Number of time points for the temporal interpolation over one cycle "
                        f"(the data has {n_frames} frames; 0 = no interpolation)",
                   cfg["n_interp_points"], cast=int,
                   check=lambda x: None if x == 0 or x >= 2 else "Use 0 or at least 2 points.")

    out_root = cfg["output_dir"] or os.path.join(os.path.dirname(os.path.abspath(sys.argv[0] or ".")),
                                                 f"{cap_name}_results")
    out_root = ask(cfg, "Output folder", out_root)
    dirs = {k: os.path.join(out_root, k) for k in
            ("01_Cap_geometry", "02_Spatial_interpolation", "03_Temporal_interpolation",
             "04_Flow_rate", "05_Figures", "06_ParaView")}
    if n_interp == 0:
        dirs.pop("03_Temporal_interpolation")
    for d in dirs.values():
        os.makedirs(d, exist_ok=True)
    os.makedirs(os.path.join(dirs["04_Flow_rate"], "Triangles"), exist_ok=True)

    # =====================================================================
    # PART A - VELOCITY PROFILE ON THE CAP
    # =====================================================================
    print("\nPART A - velocity profile: spatial interpolation of u, v, w at the cap nodes ...")
    coords = np.array([ijk[:, "ijk".index(ax)] - lo["ijk".index(ax)] for ax in cfg["array_axes"]])
    vel_img = np.zeros((n_frames, len(P), 3))
    for c in comps:
        sgn, axis = (1.0 if cfg["velocity_axes"][c][0] == "+" else -1.0), "ijk".index(cfg["velocity_axes"][c][1])
        for t in range(n_frames):
            vel_img[t, :, axis] = sgn * ndi.map_coordinates(block[c][t], coords, order=1, mode="nearest")
    vel = vel_img @ D.T                                                # cm/s, CFD frame, [frame, node, xyz]

    # ---------------- temporal interpolation (cubic spline per node, as Step 6) ----------------
    if n_interp:
        print(f"PART A - temporal interpolation of every node velocity to {n_interp} points ...")
        t_interp = np.linspace(0.0, period, n_interp)
        vel_interp = CubicSpline(frame_times, vel, axis=0)(t_interp)

    # =====================================================================
    # PART B - FLOW RATE THROUGH THE CAP (scripts 3-6)
    # =====================================================================
    print("PART B - flow rate: triangle centroid velocity, normal, area and flow for every frame ...")
    normals, areas, normal_source = triangle_geometry(P, tris, stored_normals)
    flow_text = ("positive = out of the model (normals point out of the model, as SimVascular); "
                 "flow entering the model is negative")
    area = areas.sum()
    Q = np.zeros(n_frames)
    for t in range(n_frames):
        cent, vn, q = triangle_flow(vel[t], tris, normals, areas)
        Q[t] = q.sum()
        write_triangle_file(os.path.join(dirs["04_Flow_rate"], "Triangles", f"{cap_name}_timestep_{t:02d}.txt"),
                            P, tris, vel[t], frame_times[t], t, cent, normals, areas, vn, q, flow_text)
    dt = frame_times[1] - frame_times[0]
    net = float(np.trapezoid(Q, frame_times)) if hasattr(np, "trapezoid") else float(np.trapz(Q, frame_times))
    peak = int(np.argmax(np.abs(Q)))
    if n_interp:
        Q_interp = np.array([triangle_flow(vel_interp[k], tris, normals, areas)[2].sum() for k in range(n_interp)])

    # ---------------- files ----------------
    ids = gids if gids is not None else np.arange(1, len(P) + 1)
    write_cap_coordinates(os.path.join(dirs["01_Cap_geometry"], "1_cap_coor.txt"), P)
    write_connectivity(os.path.join(dirs["01_Cap_geometry"], "cap_connectivity.txt"), P, tris)
    write_interpolated_timesteps(os.path.join(dirs["02_Spatial_interpolation"], "Cap_interpolated_timesteps.txt"), P, vel)
    # inlet boundary condition: edge nodes 0 (no-slip), flow kept, cycle closed (the raw MRI files are kept too)
    zero_edge, blend_s = bool(cfg["bc_zero_wall_edge"]), float(cfg["bc_cycle_blend_s"] or 0.0)
    vel_bc, bc_info = correct_inlet_bc(frame_times, vel, tris, normals, areas, zero_edge, blend_s)
    write_bct(os.path.join(dirs["02_Spatial_interpolation"], "bc_interpolated_cm_corrected.txt"),
              P, ids, frame_times, vel_bc)
    write_bct(os.path.join(dirs["02_Spatial_interpolation"], "bc_interpolated_cm_raw_MRI.txt"),
              P, ids, frame_times, vel)
    if n_interp:
        vel_interp_bc, bc_info_i = correct_inlet_bc(t_interp, vel_interp, tris, normals, areas, zero_edge, blend_s)
        write_bct(os.path.join(dirs["03_Temporal_interpolation"], "bc_complete_interpolation_correction.txt"),
                  P, ids, t_interp, vel_interp_bc)
        write_bct(os.path.join(dirs["03_Temporal_interpolation"], "bc_complete_interpolation_raw_MRI.txt"),
                  P, ids, t_interp, vel_interp)
    bc_rep = bc_info_i if n_interp else bc_info
    vol_change = abs(bc_rep["volume_fixed_cm3"] - bc_rep["volume_raw_cm3"]) / max(abs(bc_rep["volume_raw_cm3"]), 1e-12)
    flow_change = bc_rep["max_flow_change_cm3_s"] / max(float(np.abs(Q).max()), 1e-12)
    bc_warning = None
    if blend_s > 0 and (vol_change > 0.01 or flow_change > 0.05):
        bc_warning = (f"the cycle closure changes the flow noticeably (volume {100 * vol_change:.1f} %, up to "
                      f"{100 * flow_change:.0f} % of the peak flow): the end of the cycle is not quiet, so the last MRI "
                      "frame is far from the first. Check the cardiac period and the frame times (last frame at T); "
                      "if they are right and you prefer the raw end of the cycle, set bc_cycle_blend_s = 0.")
    with open(os.path.join(dirs["02_Spatial_interpolation"], "inlet_bc_corrections.txt"), "w") as fh:
        fh.write("Inlet boundary-condition corrections applied to the bct files\n"
                 "(the files ending in _raw_MRI hold the uncorrected MRI velocities)\n\n")
        fh.write(f"Cap edge nodes set to 0 (no-slip wall nodes): {'yes' if zero_edge else 'no'} "
                 f"({bc_info['edge_nodes']} edge nodes)\n")
        fh.write(f"Cycle closure: last {blend_s:g} s blended into t = 0 ({'on' if blend_s > 0 else 'off'})\n\n")
        if bc_warning:
            fh.write(f"WARNING: {bc_warning}\n\n")
        for lab, inf in (("MRI frames (02_Spatial_interpolation)", bc_info),) + \
                ((("Temporal interpolation (03_Temporal_interpolation)", bc_info_i),) if n_interp else ()):
            fh.write(f"{lab}\n")
            fh.write(f"  volume per cycle: raw {inf['volume_raw_cm3']:.4f} cm3, corrected {inf['volume_fixed_cm3']:.4f} cm3\n")
            fh.write(f"  largest flow change (only inside the blend window): {inf['max_flow_change_cm3_s']:.4f} cm3/s\n")
            fh.write(f"  largest through-plane addition on interior nodes: {inf['max_through_plane_addition_cm_s']:.4f} cm/s\n")
            fh.write(f"  start/end jump per node: before {inf['start_end_jump_before_cm_s']:.3f} cm/s, "
                     f"after {inf['start_end_jump_after_cm_s']:.2e} cm/s\n\n")

    fr = dirs["04_Flow_rate"]
    with open(os.path.join(fr, "total_flowrate_waveform.txt"), "w") as fh:
        fh.write("t(s) Q(cm3/s)\n")
        for t, q in zip(frame_times, Q):
            fh.write(f"{t:.10f} {q:.10f}\n")
    if n_interp:
        with open(os.path.join(fr, "total_flowrate_waveform_interpolated.txt"), "w") as fh:
            fh.write("t(s) Q(cm3/s)\n")
            for t, q in zip(t_interp, Q_interp):
                fh.write(f"{t:.10f} {q:.10f}\n")
    with open(os.path.join(fr, f"{cap_name}.flow"), "w") as fh:          # SimVascular .flow format
        for t, q in zip(frame_times, Q):
            fh.write(f"{t:.9g}\t{q:.6f}\n")
    if n_interp:
        with open(os.path.join(fr, f"{cap_name}_interpolated.flow"), "w") as fh:
            for t, q in zip(t_interp, Q_interp):
                fh.write(f"{t:.9g}\t{q:.6f}\n")
    with open(os.path.join(fr, "timing_summary.txt"), "w") as fh:
        fh.write(f"Cardiac period entered (s): {period:.10f}\n")
        fh.write(f"Number of MRI frames: {n_frames}\n")
        fh.write(f"Frame spacing (s): {dt:.10f} (frames from 0 to T, last frame at T)\n")
        fh.write(f"First frame time (s): {frame_times[0]:.10f}\n")
        fh.write(f"Last frame time (s): {frame_times[-1]:.10f}\n")
        fh.write(f"Temporal interpolation points: {n_interp}\n")
    ref = cfg["reference_area_cm2"]
    with open(os.path.join(fr, "cap_area_summary.txt"), "w") as fh:
        fh.write("Timestep  Triangle_Area_Sum(cm2)  Difference_from_reference(cm2)  Difference(%)\n")
        for t in range(n_frames):
            if ref:
                fh.write(f"{t:02d}  {area:.8f}  {area - ref:+.8f}  {abs(area - ref) / ref * 100:.4f}\n")
            else:
                fh.write(f"{t:02d}  {area:.8f}  n/a  n/a\n")

    n_mean_out = normals.mean(axis=0) / np.linalg.norm(normals.mean(axis=0))
    n_img = D.T @ n_mean_out
    main_axis = "ijk"[int(np.argmax(np.abs(n_img)))]
    tilt = float(np.degrees(np.arccos(min(1.0, np.max(np.abs(n_img))))))
    centroid = P.mean(0)
    with open(os.path.join(dirs["01_Cap_geometry"], "cap_info.txt"), "w") as fh:
        fh.write(f"Cap file: {cfg['cap_file']}\n")
        fh.write(f"Number of points: {len(P)}\nNumber of triangles: {len(tris)}\n")
        fh.write(f"Total area (cm2): {area:.8f}\nEquivalent diameter (cm): {2 * np.sqrt(area / np.pi):.6f}\n")
        fh.write(f"Centroid (cm): {centroid[0]:.6f} {centroid[1]:.6f} {centroid[2]:.6f}\n")
        fh.write(f"Outward normal (mean): {np.round(n_mean_out, 6).tolist()}\n")
        fh.write(f"Normal orientation from: {normal_source}\n")
        fh.write(f"Node IDs in the bct files: {'GlobalNodeID from the cap file' if gids is not None else 'local index + 1 (no GlobalNodeID in the cap file)'}\n")
        fh.write(f"Image geometry from: {geo_src}\n")
        fh.write(f"Cap centroid in voxels (i j k): {ijk.mean(0).round(3).tolist()}\n")
        fh.write(f"Voxel range of the cap: i {ijk[:, 0].min():.2f}-{ijk[:, 0].max():.2f}, "
                 f"j {ijk[:, 1].min():.2f}-{ijk[:, 1].max():.2f}, k {ijk[:, 2].min():.2f}-{ijk[:, 2].max():.2f}\n")
        fh.write(f"Cap normal is {tilt:.2f} deg from the image {main_axis} axis\n")

    # ParaView time series
    pv_files = []
    for t in range(n_frames):
        name = f"cap_velocity_t{t:02d}.vtp"
        write_vtp(os.path.join(dirs["06_ParaView"], name), P, tris,
                  {"Velocity": vel[t], "Velocity_Magnitude": np.linalg.norm(vel[t], axis=1),
                   "Velocity_Normal_Outward": vel[t] @ n_mean_out, "GlobalNodeID": np.asarray(ids)})
        pv_files.append((frame_times[t], name))
    with open(os.path.join(dirs["06_ParaView"], "cap_velocity.pvd"), "w") as fh:
        fh.write('<?xml version="1.0"?>\n<VTKFile type="Collection" version="0.1">\n<Collection>\n')
        for t, name in pv_files:
            fh.write(f'  <DataSet timestep="{t:.6f}" file="{name}"/>\n')
        fh.write("</Collection>\n</VTKFile>\n")

    # ---------------- figures ----------------
    figs = dirs["05_Figures"]
    q_ax = cfg["array_axes"].index(main_axis)
    j0 = int(round(ijk[:, "ijk".index(main_axis)].mean()))
    rows_ax, cols_ax = [a for a in cfg["array_axes"] if a != main_axis]
    sl = [slice(None)] * 3
    sl[q_ax] = min(max(j0 - lo["ijk".index(main_axis)], 0), hi["ijk".index(main_axis)] - lo["ijk".index(main_axis)])
    nf = n_mean_out
    img = 0.0
    for c in comps:
        sgn, axis = (1.0 if cfg["velocity_axes"][c][0] == "+" else -1.0), "ijk".index(cfg["velocity_axes"][c][1])
        img = img + sgn * block[c][peak][tuple(sl)] * (D[:, axis] @ nf)
    ri, ci = "ijk".index(rows_ax), "ijk".index(cols_ax)
    fig, ax = plt.subplots(figsize=(8, 6.5))
    vl = float(np.nanmax(np.abs(img))) or 1.0
    im = ax.imshow(img, origin="lower", cmap="RdBu_r", vmin=-vl, vmax=vl,
                   extent=(lo[ci] - 0.5, hi[ci] + 0.5, lo[ri] - 0.5, hi[ri] + 0.5),
                   aspect=spacing_ijk[ri] / spacing_ijk[ci])
    ax.triplot(ijk[:, ci], ijk[:, ri], tris, lw=0.3, color="k", alpha=0.6)
    plt.colorbar(im, ax=ax, label="velocity along the outward cap normal [cm/s] (negative = into the model)")
    ax.set_xlabel(f"voxel {cols_ax} (array column)"); ax.set_ylabel(f"voxel {rows_ax} (array row)")
    ax.set_title(f"{cap_name} on MRI slice {main_axis} = {j0}, frame {peak} (t = {frame_times[peak]:.3f} s)", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(figs, "cap_on_mri.png"), dpi=180); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5))
    if n_interp:
        ax.plot(t_interp, Q_interp, "-", color="tab:blue", lw=1.5, label=f"temporal interpolation ({n_interp} points)")
    ax.plot(frame_times, Q, "o", color="tab:red", label=f"MRI frames ({n_frames})")
    ax.axhline(0, color="gray", lw=0.6); ax.set_xlim(0, period)
    ax.set_xlabel("Time [s]"); ax.set_ylabel("Flow rate [cm³/s]"); ax.grid(alpha=0.3); ax.legend()
    ax.set_title(f"{cap_name}: net {net:.2f} cm³ per cycle, peak {Q[peak]:.1f} cm³/s, area {area:.3f} cm² "
                 f"(positive = out of the model)", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(figs, "flow_waveform.png"), dpi=180); plt.close(fig)

    e1 = np.linalg.svd(P - centroid)[2]
    x2, y2 = (P - centroid) @ e1[0], (P - centroid) @ e1[1]
    vnode = vel[peak] @ nf
    fig, ax = plt.subplots(figsize=(7, 6))
    vmax = float(np.abs(vnode).max()) or 1.0
    tp = ax.tripcolor(x2, y2, tris, vnode, shading="gouraud", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    ax.set_aspect("equal"); ax.set_xlabel("cm"); ax.set_ylabel("cm")
    ax.set_title(f"Velocity along the outward normal on the cap nodes, t = {frame_times[peak]:.3f} s", fontsize=10)
    plt.colorbar(tp, ax=ax, label="cm/s")
    fig.tight_layout(); fig.savefig(os.path.join(figs, "cap_velocity_peak.png"), dpi=180); plt.close(fig)

    # ---------------- run record ----------------
    used = {k: v for k, v in cfg.items()}
    used.update({"geometry_source": geo_src, "image_matrix_cm": T.tolist(), "image_origin_cm": o.tolist(),
                 "n_frames": n_frames, "frame_times_s": frame_times.tolist(), "cap_area_cm2": area,
                 "cap_centroid_voxel_ijk": ijk.mean(0).tolist(), "tilt_deg": tilt,
                 "normal_orientation": normal_source, "peak_flow_cm3_s": float(Q[peak]), "flow_sign": flow_text,
                 "net_volume_cm3": net, "components": list(comps), "inlet_bc_corrections": bc_rep})
    with open(os.path.join(out_root, "run_settings.json"), "w") as fh:
        json.dump(used, fh, indent=2, default=str)
    with open(os.path.join(out_root, "README.txt"), "w") as fh:
        fh.write(f"Cap flow pipeline results for {cap_name}\n\n"
                 "Units: coordinates cm, velocities cm/s, flow cm3/s; velocities in the CFD frame.\n"
                 f"Time: {n_frames} MRI frames from t = 0 to T = {period} s (last frame at T), as the previous scripts.\n"
                 f"Flow sign: {flow_text}.\n\n"
                 "01_Cap_geometry           cap information, node coordinates, triangle connectivity\n"
                 "02_Spatial_interpolation  MRI velocity at every cap node and frame (block text file and\n"
                 "                          bct format 'np nl' / 'x y z nl id' / 'u v w t'). The bct files are the\n"
                 "                          inlet boundary condition: cap edge nodes 0 (no-slip), flow rate kept,\n"
                 "                          cycle closed smoothly (inlet_bc_corrections.txt); *_raw_MRI = uncorrected\n"
                 "03_Temporal_interpolation same bct format after cubic-spline interpolation in time (same corrections)\n"
                 "04_Flow_rate              per-frame triangle files (centroid velocity, normal, area, flow),\n"
                 "                          flow waveform(s), SimVascular .flow files, timing and area summaries\n"
                 "05_Figures                cap on the MRI slice, flow waveform, cap velocity at peak flow\n"
                 "06_ParaView               open cap_velocity.pvd in ParaView (time series)\n")

    # ---------------- summary ----------------
    print("\n" + "=" * 72)
    print(f"Cap         : {cap_name}, {len(P)} nodes, {len(tris)} triangles, "
          f"area {area:.4f} cm^2")
    print(f"Geometry    : {geo_src}")
    print(f"Position    : voxel i {ijk[:, 0].min():.1f}-{ijk[:, 0].max():.1f}, j {ijk[:, 1].min():.1f}-{ijk[:, 1].max():.1f}, "
          f"k {ijk[:, 2].min():.1f}-{ijk[:, 2].max():.1f}; normal {tilt:.1f} deg from the {main_axis} axis")
    print(f"Normals     : {normal_source}")
    print(f"Flow        : peak {Q[peak]:.3f} cm^3/s at t = {frame_times[peak]:.3f} s, min {Q.min():.3f}, "
          f"max {Q.max():.3f}, net {net:.3f} cm^3 per cycle")
    mean_vn_peak = float(np.max(np.abs(Q)) / area)
    print(f"Velocity    : mean velocity through the cap at peak flow {mean_vn_peak:.2f} cm/s, "
          f"largest node speed {np.linalg.norm(vel, axis=2).max():.2f} cm/s")
    if mean_vn_peak < 5.0:
        print("WARNING     : almost no flow passes through the cap (mean velocity at peak < 5 cm/s).\n"
              "              The cap may not lie in the vessel: check the cap units, the image geometry\n"
              "              files and 'array_axes'. Look at 05_Figures/cap_on_mri.png.")
    print(f"Direction   : net flow {'INTO' if net < 0 else 'OUT OF'} the model through this cap "
          f"({'inlet' if net < 0 else 'outlet'}-like); positive values = out of the model")
    print(f"Inlet BC    : {bc_rep['edge_nodes']} edge nodes set to 0 {'(on)' if zero_edge else '(off)'}, "
          f"cycle closed over the last {blend_s:g} s; flow kept (volume {-bc_rep['volume_raw_cm3']:.3f} -> "
          f"{-bc_rep['volume_fixed_cm3']:.3f} cm^3 per cycle entering if inlet); start/end jump "
          f"{bc_rep['start_end_jump_before_cm_s']:.2f} -> {bc_rep['start_end_jump_after_cm_s']:.1e} cm/s")
    if bc_warning:
        print(f"WARNING     : {bc_warning}")
    print(f"Saved in    : {os.path.abspath(out_root)}")
    print("=" * 72)
    return {"times": frame_times, "Q": Q, "vel": vel, "areas": areas, "normals": normals,
            "Q_interp": Q_interp if n_interp else None, "t_interp": t_interp if n_interp else None,
            "out": out_root, "ijk": ijk}


if __name__ == "__main__":
    main()
