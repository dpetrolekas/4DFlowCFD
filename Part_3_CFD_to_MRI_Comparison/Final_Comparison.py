import json
import os
import re
import sys
import time
import zlib

import numpy as np
import matplotlib
if "ipykernel" not in sys.modules:          # run as a script: draw to files only (Jupyter keeps its own backend)
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra, connected_components
from scipy.spatial import cKDTree

try:
    HERE = os.path.dirname(os.path.abspath(__file__))                  # run as a .py file
except NameError:
    HERE = os.getcwd()                                                 # pasted into Jupyter: the notebook's folder

# =============================================================================
# SETTINGS: defaults for the questions asked at run time, and the method's parameters
# =============================================================================
SETTINGS = {
    "interactive": True,            # False = take every value below without asking
    "patient_file": r"Your path\mri_data.h5",
    "cfd_grid_file": r"Your path\CFD_on_MRI_grid.h5",  # CFD on the patient grid: flows, signed velocities
    "mock_mri_file": r"Your path\CFD_MRI_like.h5",     # mock MRI: speeds, voxel statistics, the checks
    "simvascular_vti": r"Your path\Images\4d_v3.vti",  # only if no file holds the geometry
    "simvascular_hdr": None,
    "period_s": None,
    "vessel_name": "vessel",        # e.g. aorta
    "branch_names": "",             # in the order they leave the main vessel, e.g. "BCT LCCA LSA"; "" = numbered
    "segment_names": "proximal middle distal",   # before the first branch / between first and last / after the last
    "slice_orientations": "none",   # any of axial coronal sagittal, or none
    "slice_indices": {},            # e.g. {"axial": "70 100", "sagittal": "auto"}; auto = the slice with most vessel
    "figure_frames": "peak",        # frames for the cross-section and slice figures: "peak", "all" or e.g. "2 4 8"
    "cap_files": [],                # .vtp caps / planes of the model (optional)
    "cap_unit": "cm",               # unit of the cap coordinates (SimVascular: cm)
    "cap_offset_mm": 5.0,           # the CFD is measured on the cap's plane moved this far INTO the model (the CFD has
                                    # no flow beyond its own inlet / outlet); the patient on the cap itself, as Part 2
    "output_dir": None,             # None = "CFD_vs_MRI_comparison" next to this script

    # ---- planes along the vessel ------------------------------------------------
    "plane_step_mm": 2.0,           # distance between the planes along the centreline
    "plane_half_size_mm": 24.0,     # half the size of each plane; grows by itself for wide vessels (aneurysms)
    "plane_pixel_mm": 0.5,          # sampling step on each plane
    "reference_margin_mm": 2.0,     # CFD reference flow (inlet / outlet and branch planes): CFD lumen + this margin
    "end_plane_tolerance": 0.03,    # planes at the inlet / outlet whose CFD volume differs from the vessel's by more
                                    # than this are cut by the model's cap: marked
    # ---- ROI of each data set on each plane (see the description at the top) --
    "roi_threshold": 0.30,          # fraction of the plane's 95th-percentile systolic speed
    "roi_edge_mm": 1.0,             # widening for the slow layer at the wall
    "roi_bound_mm": 3.0,            # the ROI stays within the CFD wall + this
    "roi_tight_mm": 1.0,            # ... + this when it is joined to flow outside the vessel ("limited")
    "roi_window_mm": 12.0,          # window in which "joined to flow outside the vessel" is tested
    "roi_leak_fraction": 0.25,      # joined = the region continues beyond the bound over this fraction of the lumen
    "roi_min_speed": 0.10,          # m/s: below this 95th-percentile speed there is no flow signal
    "roi_area_limits": (0.5, 2.0),  # accepted ROI area / CFD lumen area
    "roi_min_coherence": 0.5,       # share of the systolic speed that runs along the vessel; below = noise, rejected
                                    # (a branch needs at least half of its measuring planes accepted)
    # ---- centreline -----------------------------------------------------------
    "centreline_smoothing_mm": 3.0,
    "skeleton_grid_mm": 1.0,
    "min_branch_length_mm": 15.0,   # shorter skeleton side paths are spurs, not branches
    "centreline_method": "auto",    # "auto": wall-distance paths only where the vessel is very wide (aneurysm),
                                    # the skeleton elsewhere; or force "skeleton" / "wall_distance"
    "aneurysm_ratio": 1.5,          # auto: very wide = largest lumen radius on the centreline > this x its median
    "min_branch_beyond_wall_mm": 10.0,  # wall-distance paths: a branch must reach this far past the main vessel wall
    "branch_volume_tolerance": 0.03,    # branch planes: CFD volume agrees within this
    "root_voxel": None,             # optional (k, j, i) near the inlet, if the automatic choice is wrong
    "outlet_voxel": None,           # optional (k, j, i) near the main outlet
    # ---- velocity along each data set's own centreline (02) -------------------
    "lumen_speed_threshold": 0.15,  # m/s: own lumen = systolic speed above this ...
    "lumen_search_mm": 8.0,         # ... within this distance of the CFD wall
    "disk_radius_mm": 3.0,          # velocity on a centreline = mean over a disk of this radius across the vessel
    "pwv_fit": "last",              # pulse wave velocity fitted over the "last" segment or the "whole" vessel
    # ---- voxel statistics, stations, checks --------------------------------------
    "erode_mask_voxels": 1,         # voxel statistics: stay this many voxels off the CFD wall
    "angle_speed_threshold": 0.10,  # m/s: direction angle only where both speeds exceed this
    "stations_mm": "auto",          # distances from the inlet for 03, e.g. "30 90 130 180 240"; auto = per segment
    "noise_ring_voxels": (2, 6),    # tissue ring outside the CFD wall for the noise estimate
    "crop_margin_voxels": 12,       # files are read only in the box around the CFD vessel plus this margin

    # ---- data layout ----------------------------------------------------------------
    "components": None, "time_axis": 0, "velocity_unit": "m/s",
    "array_axes": ("k", "j", "i"),
    "velocity_axes": {"u": "+i", "v": "+j", "w": "-k"},
}
UNIT_TO_CM_S = {"m/s": 100.0, "cm/s": 1.0, "mm/s": 0.1}
UNIT_TO_CM = {"cm": 1.0, "mm": 0.1, "m": 100.0}
COMMON_NAMES = [("u", "v", "w"), ("vx", "vy", "vz"), ("U", "V", "W")]
ORIENT = {"axial": "j", "coronal": "i", "sagittal": "k"}   # the array axis held fixed (the CFD files' layout)
_VTK_DT = {"Float32": "<f4", "Float64": "<f8", "Int32": "<i4", "Int64": "<i8", "UInt8": "<u1",
           "UInt32": "<u4", "UInt64": "<u8", "Int8": "<i1", "Int16": "<i2", "UInt16": "<u2"}
CP, CC, CM = "#1f1f1f", "#257de0", "#f47230"       # patient, CFD, mock MRI
LAB = {"patient": "Patient 4D flow MRI", "cfd": "CFD", "mock": "Mock MRI"}
COL = {"patient": CP, "cfd": CC, "mock": CM}


# =============================================================================
# 1. HELPERS, READING, CENTRELINES, METRICS (as in version 1)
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


def open_data(path):
    ext = os.path.splitext(path)[1].lower()
    if ext in (".h5", ".hdf5", ".hdf"):
        import h5py
        return h5py.File(path, "r")
    if ext == ".npz":
        return np.load(path)
    raise ValueError(f"Unsupported file '{path}' (use .h5/.hdf5 or .npz)")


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


def safe(name):
    return re.sub(r"[^\w\-]+", "_", name).strip("_")


def trapz(y, x):
    return float(np.trapezoid(y, x)) if hasattr(np, "trapezoid") else float(np.trapz(y, x))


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


def read_box(f, key, box, t_ax):
    sl = [slice(None)] * 4
    for q, a in enumerate([a for a in range(4) if a != t_ax]):
        sl[a] = box[q]
    return np.moveaxis(np.asarray(f[key][tuple(sl)], np.float32), t_ax, 0)


def velocity_vector(cfg, comps, f, box, t_ax, to_m_s):
    """Velocity as a vector along the array axes: (t, 3, a0, a1, a2), m/s."""
    axes = list(cfg["array_axes"])
    V = None
    for c in comps:
        sgn = -1.0 if cfg["velocity_axes"][c][0] == "-" else 1.0
        q = axes.index(cfg["velocity_axes"][c][1])
        a = read_box(f, c, box, t_ax)
        if V is None:
            V = np.zeros((a.shape[0], 3) + a.shape[1:], np.float32)
        V[:, q] = sgn * a * to_m_s
    return V


def iso_mask(mask, sp_mm, grid_mm):
    """The lumen on an isotropic grid; scale = mm per grid step along each axis."""
    shp = np.array(mask.shape)
    iso = np.maximum(np.round(shp * sp_mm / grid_mm).astype(int), 2)
    mi = ndi.binary_opening(ndi.zoom(mask.astype(np.float32), iso / shp, order=1) >= 0.5)
    return mi, (shp - 1) / (iso - 1) * sp_mm


def skeleton_graph(mask, sp_mm, grid_mm):
    from skimage.morphology import skeletonize
    mi, scale = iso_mask(mask, sp_mm, grid_mm)
    pts = np.argwhere(skeletonize(mi))
    if len(pts) < 10:
        raise RuntimeError("The vessel skeleton is too small: check the fluid fraction / lumen.")
    mm = pts * scale
    idx = {tuple(p): n for n, p in enumerate(pts)}
    rows, cols, w = [], [], []
    for n, p in enumerate(pts):
        for d in np.argwhere(np.ones((3, 3, 3))) - 1:
            q = idx.get(tuple(p + d))
            if q is not None and q != n:
                rows.append(n); cols.append(q); w.append(float(np.linalg.norm(d * grid_mm)))
    G = csr_matrix((w, (rows, cols)), shape=(len(pts), len(pts)))
    _, lab = connected_components(G, directed=False)
    keep = np.flatnonzero(lab == np.bincount(lab).argmax())
    G = G[keep][:, keep]
    return G, mm[keep], np.flatnonzero(np.diff(G.indptr) == 1)


class WallPaths:
    """Minimal-cost paths through the lumen with cost 1/R^2 (R = distance to the wall): the paths keep to the middle
    of the vessel, also through a wide sac, where a skeleton grows side spurs. A path started at a narrow vessel end
    runs inwards until it meets the other path (e.g. both iliacs meet the aorta inside an abdominal aneurysm)."""

    def __init__(self, mask, sp_mm, grid_mm):
        self.mi, self.scale = iso_mask(mask, sp_mm, grid_mm)
        if not self.mi.any():
            raise RuntimeError("Empty lumen for the wall-distance paths.")
        R = ndi.distance_transform_edt(self.mi, sampling=self.scale)
        self.cost = np.where(self.mi, 1.0 / (R + 0.25 * self.scale.min()) ** 2, np.inf)
        self.near = ndi.distance_transform_edt(~self.mi, return_distances=False, return_indices=True)

    def index(self, x_mm):
        q = np.clip(np.round(np.asarray(x_mm, float) / self.scale).astype(int), 0, np.array(self.mi.shape) - 1)
        return tuple(int(n[tuple(q)]) for n in self.near)          # nearest lumen voxel

    def path(self, starts_mm, end_mm):
        """Cheapest path from any of the start points to the end point, in mm, from the start reached."""
        from skimage.graph import MCP_Geometric
        m = MCP_Geometric(self.cost, fully_connected=True)
        st = list(dict.fromkeys(self.index(x) for x in np.atleast_2d(starts_mm)))
        e = self.index(end_mm)
        m.find_costs(st, [e])
        p = np.array(m.traceback(e), float)
        if len(p) < 2:
            raise RuntimeError("No wall-distance path between the centreline ends.")
        return p * self.scale


def path_from(pred, a, b):
    out = [b]
    while out[-1] != a:
        p = pred[out[-1]]
        if p < 0:
            raise RuntimeError("No path between the centreline ends.")
        out.append(p)
    return out[::-1]


def smooth_line(X, step, sig):
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]
    s = np.arange(0, d[-1], 0.5)
    Y = np.stack([np.interp(s, d, X[:, c]) for c in range(3)], 1)
    Y = np.stack([ndi.gaussian_filter1d(Y[:, c], sig / 0.5, mode="nearest") for c in range(3)], 1)
    d2 = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Y, axis=0), axis=1))]
    s2 = np.arange(0, d2[-1], step)
    Z = np.stack([np.interp(s2, d2, Y[:, c]) for c in range(3)], 1)
    Tg = np.gradient(Z, axis=0)
    return Z, Tg / np.linalg.norm(Tg, axis=1, keepdims=True), s2


def basis(t):
    a = np.array([1.0, 0, 0]) if abs(t[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(t, a); e1 /= np.linalg.norm(e1)
    return e1, np.cross(t, e1)


def sample(field, X, sp_mm):
    sh = X.shape[:-1]
    return ndi.map_coordinates(field, (X.reshape(-1, 3) / sp_mm).T, order=1, mode="constant").reshape(sh)


def model_centreline(frac, V_cfd, peak, sp_mm, cfg, names):
    G, mm, ends = skeleton_graph(frac >= 0.5, sp_mm, cfg["skeleton_grid_mm"])
    if len(ends) < 2:
        raise RuntimeError("The skeleton has fewer than two ends: cannot find the centreline.")
    near = lambda x: ends[np.argmin(np.linalg.norm(mm[ends] - np.asarray(x, float) * sp_mm, axis=1))]
    if cfg["root_voxel"] is not None and cfg["outlet_voxel"] is not None:
        a, b = near(cfg["root_voxel"]), near(cfg["outlet_voxel"])
    else:                                                  # the longest path through the skeleton
        d0 = dijkstra(G, indices=ends[0])
        a = ends[np.argmax(np.where(np.isfinite(d0[ends]), d0[ends], -1))]
        da = dijkstra(G, indices=a)
        b = ends[np.argmax(np.where(np.isfinite(da[ends]), da[ends], -1))]
    _, pred = dijkstra(G, indices=a, return_predecessors=True)
    main = path_from(pred, a, b)
    D = ndi.distance_transform_edt(frac >= 0.5, sampling=sp_mm)              # lumen radius (distance to the wall)
    Rm = sample(D, mm[main], sp_mm)
    ratio = float(Rm.max() / max(np.median(Rm), 1e-6))
    mode = cfg["centreline_method"]
    if mode == "auto":
        mode = "wall_distance" if ratio > cfg["aneurysm_ratio"] else "skeleton"
    info = dict(method=mode, radius_ratio=ratio, radius_max_mm=float(Rm.max()), radius_median_mm=float(np.median(Rm)))
    if mode == "wall_distance":
        return wall_distance_centreline(frac, V_cfd, peak, sp_mm, cfg, names, G, mm, ends, main, D, info)
    Z, Tg, s = smooth_line(mm[main], cfg["plane_step_mm"], cfg["centreline_smoothing_mm"])
    vt = np.mean([sum(sample(V_cfd[peak, c], z[None], sp_mm)[0] * t[c] for c in range(3)) for z, t in zip(Z, Tg)])
    if vt < 0:                                             # blood flows from the inlet to the outlet
        main = main[::-1]
        Z, Tg, s = smooth_line(mm[main], cfg["plane_step_mm"], cfg["centreline_smoothing_mm"])
    d_main, pred_all, _ = dijkstra(G, indices=main, return_predecessors=True, min_only=True)
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(mm[main], axis=0), axis=1))]
    pos = {n: arc[q] for q, n in enumerate(main)}
    br = []
    for e in ends:
        if e in pos or not np.isfinite(d_main[e]) or d_main[e] < cfg["min_branch_length_mm"]:
            continue
        p = [e]
        while p[-1] not in pos:
            p.append(pred_all[p[-1]])
        br.append(dict(path=p[::-1], takeoff_mm=float(pos[p[-1]]), length_mm=float(d_main[e])))
    br.sort(key=lambda x: x["takeoff_mm"])
    for q, x in enumerate(br):
        x["name"] = names[q] if len(names) == len(br) else f"branch {q + 1}"
        x["Z"], x["Tg"], x["s"] = smooth_line(mm[x["path"]], cfg["plane_step_mm"], cfg["centreline_smoothing_mm"])
    return dict(Z=Z, Tg=Tg, s=s, root_mm=mm[main[0]], outlet_mm=mm[main[-1]], **info), br


def wall_distance_centreline(frac, V_cfd, peak, sp_mm, cfg, names, G, mm, ends, main, D, info):
    """Very wide vessel: the skeleton gives only the vessel ends; the lines follow the wall-distance paths."""
    step, sig = cfg["plane_step_mm"], cfg["centreline_smoothing_mm"]
    W = WallPaths(frac >= 0.5, sp_mm, cfg["skeleton_grid_mm"])
    P = W.path(mm[main[0]], mm[main[-1]])
    Z, Tg, s = smooth_line(P, step, sig)
    vt = np.mean([sum(sample(V_cfd[peak, c], z[None], sp_mm)[0] * t[c] for c in range(3)) for z, t in zip(Z, Tg)])
    if vt < 0:
        P = P[::-1]
        Z, Tg, s = smooth_line(P, step, sig)
    # branch ends: skeleton ends that reach far enough past the main vessel wall (spurs inside a sac do not)
    d_sk, pred_sk, _ = dijkstra(G, indices=main, return_predecessors=True, min_only=True)
    on_main = set(main)
    cand = []
    for e in ends:
        if e in on_main or not np.isfinite(d_sk[e]):
            continue
        p = [e]
        while p[-1] not in on_main:
            p.append(pred_sk[p[-1]])
        beyond = d_sk[e] - sample(D, mm[p[-1]][None], sp_mm)[0]        # length outside the main vessel
        if beyond >= cfg["min_branch_beyond_wall_mm"]:
            cand.append(e)
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    tree = cKDTree(P)
    br = []
    for e in cand:
        Pb = W.path(P, mm[e])                                    # from the main line out to the branch end
        q = int(tree.query(Pb[0])[1])
        br.append(dict(path=None, P=Pb, takeoff_mm=float(arc[q]),
                       length_mm=float(np.sum(np.linalg.norm(np.diff(Pb, axis=0), axis=1)))))
    br.sort(key=lambda x: x["takeoff_mm"])
    for q, x in enumerate(br):
        x["name"] = names[q] if len(names) == len(br) else f"branch {q + 1}"
        x["Z"], x["Tg"], x["s"] = smooth_line(x.pop("P"), step, sig)
    return dict(Z=Z, Tg=Tg, s=s, root_mm=P[0], outlet_mm=P[-1], **info), br


def own_centreline(lumen, sp_mm, cfg, root_mm, outlet_mm, method="skeleton"):
    if method == "wall_distance":
        W = WallPaths(lumen, sp_mm, cfg["skeleton_grid_mm"])
        P = W.path(root_mm, outlet_mm)
    else:
        G, mm, ends = skeleton_graph(lumen, sp_mm, cfg["skeleton_grid_mm"])
        a = ends[np.argmin(np.linalg.norm(mm[ends] - root_mm, axis=1))]
        b = ends[np.argmin(np.linalg.norm(mm[ends] - outlet_mm, axis=1))]
        _, pred = dijkstra(G, indices=a, return_predecessors=True)
        P = mm[path_from(pred, a, b)]
    Z, Tg, s = smooth_line(P, cfg["plane_step_mm"], cfg["centreline_smoothing_mm"])
    return dict(Z=Z, Tg=Tg, s=s)


def plane_points(Z, Tg, cfg):
    o = np.arange(-cfg["plane_half_size_mm"], cfg["plane_half_size_mm"] + 1e-9, cfg["plane_pixel_mm"])
    A, B = np.meshgrid(o, o, indexing="ij")
    X = np.empty((len(Z),) + A.shape + (3,))
    for q, (c, t) in enumerate(zip(Z, Tg)):
        e1, e2 = basis(t)
        X[q] = c + A[..., None] * e1 + B[..., None] * e2
    return X, o


def plane_regions(X, frac, sp_mm, margin_mm, pix):
    F = sample(frac, X, sp_mm)
    c0 = (F.shape[1] // 2, F.shape[2] // 2)
    px = int(round(margin_mm / pix))
    regs, lum = np.zeros(F.shape, bool), np.zeros(F.shape, bool)
    for q in range(len(F)):
        lab, nl = ndi.label(F[q] >= 0.5)
        if nl == 0:
            continue
        l0 = lab[c0]
        if l0 == 0:                                        # nearest lumen pixel to the centre
            ind = ndi.distance_transform_edt(lab == 0, return_distances=False, return_indices=True)
            l0 = lab[ind[0][c0], ind[1][c0]]
        L = lab == l0
        others = (lab > 0) & ~L
        R = ndi.binary_dilation(L, iterations=px) if px > 0 else L.copy()
        if px > 0 and others.any():
            R &= ~ndi.binary_dilation(others, iterations=px)
        regs[q], lum[q] = R, L
    return regs, lum, F


def in_image(P_mm, sp_mm, shape):
    """True when every point lies inside the (read) image volume."""
    g = np.asarray(P_mm).reshape(-1, 3) / sp_mm
    return bool(np.all((g >= 0) & (g <= np.array(shape) - 1)))


def flux(V, X, Tg, regs, sp_mm, pix):
    """Flow (cm3/s) through every plane region, every frame, along the tangent (m/s * mm^2 = cm3/s)."""
    sel = [np.argwhere(r) for r in regs]
    pts = np.concatenate([X[q][s_[:, 0], s_[:, 1]] for q, s_ in enumerate(sel)])
    owner = np.concatenate([np.full(len(s_), q) for q, s_ in enumerate(sel)])
    tang, idx = Tg[owner], (pts / sp_mm).T
    Q = np.zeros((len(X), V.shape[0]))
    for k in range(V.shape[0]):
        vn = sum(ndi.map_coordinates(V[k, c], idx, order=1, mode="constant") * tang[:, c] for c in range(3))
        Q[:, k] = np.bincount(owner, weights=vn, minlength=len(X)) * pix * pix
    return Q


def disk_velocity(cfg, V, comps, Z, Tg, sp_mm):
    """Mean over a disk across the vessel at every centreline point: u, v, w (as stored), speed, along-centreline."""
    r = cfg["disk_radius_mm"]
    o = np.arange(-r, r + 1e-9, 0.5)
    A, B = np.meshgrid(o, o)
    keep = A ** 2 + B ** 2 <= r ** 2
    A, B = A[keep], B[keep]
    pts = np.array([c + A[:, None] * basis(t)[0] + B[:, None] * basis(t)[1] for c, t in zip(Z, Tg)])
    n, m, _ = pts.shape
    idx = (pts.reshape(-1, 3) / sp_mm).T
    tvec = np.repeat(Tg, m, axis=0)
    out = {c: np.zeros((n, V.shape[0])) for c in list(comps) + ["speed", "along"]}
    for k in range(V.shape[0]):
        g = [ndi.map_coordinates(V[k, c], idx, order=1, mode="constant") for c in range(3)]
        for c in comps:
            sgn = -1.0 if cfg["velocity_axes"][c][0] == "-" else 1.0
            q = list(cfg["array_axes"]).index(cfg["velocity_axes"][c][1])
            out[c][:, k] = (sgn * g[q]).reshape(n, m).mean(1)
        out["speed"][:, k] = np.sqrt(g[0] ** 2 + g[1] ** 2 + g[2] ** 2).reshape(n, m).mean(1)
        out["along"][:, k] = sum(g[c] * tvec[:, c] for c in range(3)).reshape(n, m).mean(1)
    return out


def foot(q, t):
    """Foot of the systolic upstroke: tangent through the steepest rise, crossing the minimum before it."""
    k = int(np.argmax(q[: max(len(q) // 2, 3)]))
    if k < 1:
        return np.nan
    sl = np.diff(q[: k + 1]) / np.diff(t[: k + 1])
    j = int(np.argmax(sl))
    return np.nan if sl[j] <= 0 else t[j] + (q[: j + 1].min() - q[j]) / sl[j]


def waveform_errors(P, C, t, flow=False):
    """Per point: nRMSE (% of the patient range), peak error (%), r; flow also net-volume error (%)."""
    rng = P.max(1) - P.min(1)
    nrmse = 100 * np.sqrt(((C - P) ** 2).mean(1)) / np.where(rng > 0, rng, np.nan)
    pp = np.abs(P[np.arange(len(P)), np.abs(P).argmax(1)])
    pc = np.abs(C[np.arange(len(C)), np.abs(C).argmax(1)])
    peak = 100 * (pc - pp) / np.where(pp > 0, pp, np.nan)
    r = np.array([np.corrcoef(a, b)[0, 1] if a.std() > 0 and b.std() > 0 else np.nan for a, b in zip(P, C)])
    # systole only: the frames where the patient waveform exceeds 20% of its peak (in the direction of the peak);
    # diastole, where both are near zero and agree, does not dilute it
    sgn = np.sign(P[np.arange(len(P)), np.abs(P).argmax(1)])
    Ps = P * sgn[:, None]
    msk = Ps > 0.2 * Ps.max(1, keepdims=True)
    nsys = np.array([np.sqrt(((c - p)[m] ** 2).mean()) if m.any() else np.nan for p, c, m in zip(P, C, msk)])
    out = dict(nrmse=nrmse, peak=peak, r=r, peak_patient=pp, peak_cfd=pc,
               nrmse_sys=100 * nsys / np.where(rng > 0, rng, np.nan))
    if flow:
        sg = np.sign(P[np.arange(len(P)), np.abs(P).argmax(1)])
        npat = np.array([trapz(s_ * p, t) for s_, p in zip(sg, P)])
        ncfd = np.array([trapz(s_ * c, t) for s_, c in zip(sg, C)])
        out.update(net_patient=npat, net_cfd=ncfd,
                   net=100 * (ncfd - npat) / np.where(npat != 0, np.abs(npat), np.nan))
    return out


def segment_rows(err, s, segs, extra=None):
    rows = []
    for name, (lo, hi) in segs.items():
        sel = (s >= lo) & (s <= hi)
        if not sel.any():
            continue
        row = {"segment": name, "points": int(sel.sum()), "nRMSE_%": np.nanmean(err["nrmse"][sel]),
               "nRMSE_systole_%": np.nanmean(err["nrmse_sys"][sel]),
               "peak_patient": np.nanmean(err["peak_patient"][sel]), "peak_cfd": np.nanmean(err["peak_cfd"][sel]),
               "peak_error_%": np.nanmean(err["peak"][sel]), "abs_peak_error_%": np.nanmean(np.abs(err["peak"][sel])),
               "r": np.nanmean(err["r"][sel])}
        if "net" in err:
            row.update({"net_volume_patient_cm3": np.nanmean(err["net_patient"][sel]),
                        "net_volume_cfd_cm3": np.nanmean(err["net_cfd"][sel]),
                        "net_volume_error_%": np.nanmean(err["net"][sel])})
        for k_, v_ in (extra or {}).items():
            row[k_] = np.nanmean(v_[sel])
        rows.append(row)
    return rows


def voxel_stats(A, B, cfg):
    """A = reference (n_frames, 3, n), B = compared; speed ratio, slope through 0, r of u,v,w,
    Bland-Altman of the speed (bias, 1.96 SD), speed-weighted direction angle."""
    sa, sb = np.linalg.norm(A, axis=1).ravel(), np.linalg.norm(B, axis=1).ravel()
    cos = (A * B).sum(1).ravel() / np.maximum(sa * sb, 1e-12)
    w = (sa > cfg["angle_speed_threshold"]) & (sb > cfg["angle_speed_threshold"])
    d = sb - sa
    return {"voxels": A.shape[2], "speed_ref_m_s": sa.mean(), "speed_cmp_m_s": sb.mean(),
            "speed_ratio": sb.mean() / sa.mean() if sa.mean() > 0 else np.nan,
            "slope": float(sa @ sb / (sa @ sa)) if (sa @ sa) > 0 else np.nan,
            "r_uvw": float(np.corrcoef(A.ravel(), B.ravel())[0, 1]),
            "bias_m_s": d.mean(), "loa_1.96sd_m_s": 1.96 * d.std(),
            "angle_deg": float(np.degrees(np.arccos(np.clip(np.average(cos[w], weights=(sa * sb)[w]), -1, 1))))
            if w.any() else np.nan}


def write_csv(path, rows):
    keys = list(rows[0].keys())
    for r in rows[1:]:
        keys += [k for k in r if k not in keys]
    import csv as _csv
    with open(path, "w", newline="") as fh:
        w = _csv.writer(fh)                       # quotes any text that holds a comma
        w.writerow(keys)
        for r in rows:
            w.writerow([("" if k not in r else f"{r[k]:.4g}" if isinstance(r[k], (float, np.floating)) else str(r[k]))
                        for k in keys])


def snug_title(fig, top_axes, gap=0.006):
    """Move the figure's title down to just above the top row of axes (panels with a fixed aspect leave empty
    space above them); save with bbox_inches="tight" afterwards to crop the freed margin."""
    st = getattr(fig, "_suptitle", None)
    if st is None:
        return
    fig.canvas.draw()
    rnd = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    top = max(inv.transform(a.get_tightbbox(rnd).corners()).max(0)[1] for a in top_axes if a.get_visible())
    st.set_y(top + gap)
    st.set_va("bottom")


def md_table(rows, cols, fmt):
    head = "| " + " | ".join(c for c, _ in cols) + " |\n|" + "---|" * len(cols) + "\n"
    body = ""
    for r in rows:
        cells = []
        for (_, k), f in zip(cols, fmt):
            v = r.get(k, "")
            num = isinstance(v, (int, float, np.floating, np.integer))
            cells.append(f.format(v) if num and v == v else ("—" if num else str(v)))
        body += "| " + " | ".join(cells) + " |\n"
    return head + body


# =============================================================================
# 2. PLANES AND ROIs
# =============================================================================
def plane_lumens(X, frac, sp_mm):
    """CFD lumen on every plane (the vessel at, or nearest to, the plane centre) and the other vessels it cuts."""
    F = sample(frac, X, sp_mm)
    if F.ndim == 2:
        F = F[None]
    c0 = (F.shape[1] // 2, F.shape[2] // 2)
    L, O = np.zeros(F.shape, bool), np.zeros(F.shape, bool)
    for q in range(len(F)):
        lab, n = ndi.label(F[q] >= 0.5)
        if n == 0:
            continue
        l0 = lab[c0]
        if l0 == 0:
            ind = ndi.distance_transform_edt(lab == 0, return_distances=False, return_indices=True)
            l0 = lab[ind[0][c0], ind[1][c0]]
        L[q] = lab == l0
        O[q] = (lab > 0) & ~L[q]
    return L, O, F


def plane_speed(V, X, sp_mm, frames, Tg=None):
    """Mean speed over the given frames at every plane pixel (m/s) and, with the plane directions Tg, the mean
    velocity along them (through-plane, m/s)."""
    idx = (X.reshape(-1, 3) / sp_mm).T
    out = np.zeros(X.shape[:-1], np.float32)
    vn = np.zeros(X.shape[:-1], np.float32) if Tg is not None else None
    if Tg is not None:
        tv = np.broadcast_to(np.asarray(Tg).reshape((-1,) + (1,) * (X.ndim - 2) + (3,)), X.shape).reshape(-1, 3)
    for k in frames:
        g = [ndi.map_coordinates(V[k, c], idx, order=1, mode="constant") for c in range(3)]
        out += (np.sqrt(g[0] ** 2 + g[1] ** 2 + g[2] ** 2) / len(frames)).reshape(X.shape[:-1])
        if Tg is not None:
            vn += (sum(g[c] * tv[:, c] for c in range(3)) / len(frames)).reshape(X.shape[:-1])
    return (out, vn) if Tg is not None else out


def coherence(vn, spd, R):
    """Share of the systolic speed in the ROI that points along the vessel: about 1 for real flow, small for noise."""
    return float(abs(vn[R].sum()) / max(spd[R].sum(), 1e-12)) if R.any() else 0.0


def own_roi(spd, L, O, pix, cfg, wide=False):
    """ROI of ONE data set on ONE plane, from its own systolic speed (same rule for every data set).
    Returns (roi, status, reason): status 'ok', 'limited' (joined to flow outside the vessel: kept within the
    CFD wall + roi_tight_mm) or 'rejected' (roi empty or not usable)."""
    px = lambda mm: max(int(round(mm / pix)), 1)
    empty = np.zeros_like(L)
    if not L.any():
        return empty, "rejected", "no CFD lumen on the plane"
    excl = ndi.binary_dilation(O, iterations=max(px(cfg["roi_bound_mm"]) // 2, 1)) if O.any() else empty
    B = ndi.binary_dilation(L, iterations=px(cfg["roi_bound_mm"])) & ~excl
    W = ndi.binary_dilation(L, iterations=px(cfg["roi_window_mm"])) & ~excl
    p95 = float(np.percentile(spd[L], 95))
    if p95 < cfg["roi_min_speed"]:
        return empty, "rejected", f"no flow signal (95th-percentile speed {p95:.2f} m/s)"
    lab, n = ndi.label((spd > cfg["roi_threshold"] * p95) & W)
    ov = np.bincount(lab[L], minlength=n + 1)
    ov[0] = 0
    if n == 0 or ov.max() == 0:
        return empty, "rejected", "no flow signal in the vessel"
    comp = lab == ov.argmax()                       # the flow region, free to grow within the wide window
    beyond = (comp & ~B).sum() / L.sum()
    status, reason, bound = "ok", "", B
    if beyond > cfg["roi_leak_fraction"]:          # it continues well past the vessel: neighbouring vessel / noise
        status = "limited"
        reason = (f"joined to flow outside the vessel ({100 * beyond:.0f}% of the lumen area): ROI kept within the "
                  f"CFD wall + {cfg['roi_tight_mm']:g} mm")
        bound = ndi.binary_dilation(L, iterations=px(cfg["roi_tight_mm"])) & ~excl
    R = comp & bound
    lab2, n2 = ndi.label(R)
    if n2 > 1:
        ov2 = np.bincount(lab2[L], minlength=n2 + 1)
        ov2[0] = 0
        R = lab2 == ov2.argmax()
    R = ndi.binary_fill_holes(ndi.binary_closing(R, iterations=2))
    R = ndi.binary_dilation(R, iterations=px(cfg["roi_edge_mm"])) & bound
    ratio, inside = R.sum() / L.sum(), (R & L).sum() / max(R.sum(), 1)
    lo_, hi_ = cfg["roi_area_limits"]
    if ratio < lo_ and not wide:                   # in a sac (aneurysm) a jet through part of it is normal
        return R, "rejected", f"ROI too small ({ratio:.2f} x the CFD lumen)"
    if ratio > hi_:
        return R, "rejected", f"ROI too large ({ratio:.2f} x the CFD lumen)"
    if inside < 0.5:
        return R, "rejected", f"flow mostly outside the CFD lumen ({100 * inside:.0f}% inside)"
    return R, status, reason


def fallback_roi(L, O, pix, cfg):
    """Where a data set's own ROI is not reliable: the CFD lumen + roi_tight_mm (away from other vessels)."""
    if not L.any():
        return L.copy()
    px = max(int(round(cfg["roi_tight_mm"] / pix)), 1)
    excl = ndi.binary_dilation(O, iterations=max(int(round(cfg["roi_bound_mm"] / pix)) // 2, 1)) if O.any() else np.zeros_like(L)
    return ndi.binary_dilation(L, iterations=px) & ~excl


def checked_roi(spd, vn, L, O, pix, cfg, wide=False, P_mm=None, sp_mm=None, shape=None):
    """own_roi + the checks: flow running along the vessel (coherence) and inside the image. Every plane is measured:
    a ROI that fails a check is replaced by the CFD lumen + roi_tight_mm and marked 'unreliable' (with the reason)."""
    r, s_, w_ = own_roi(spd, L, O, pix, cfg, wide)
    if s_ != "rejected":
        c_ = coherence(vn, spd, r)
        if c_ < cfg["roi_min_coherence"]:
            s_, w_ = "rejected", f"no coherent flow along the vessel (coherence {c_:.2f}: noise)"
    if s_ != "rejected" and P_mm is not None and not in_image(P_mm[r], sp_mm, shape):
        return r, "unreliable", "the ROI reaches outside the image volume"
    if s_ == "rejected":
        return fallback_roi(L, O, pix, cfg), "unreliable", w_ + f"; measured on the CFD lumen + {cfg['roi_tight_mm']:g} mm"
    return r, s_, w_


def rois_on_planes(spd, vn, L, O, X, pix, sp_mm, shape, cfg, wide=None):
    """checked_roi on every plane."""
    R = np.zeros(L.shape, bool)
    st, why = [], []
    for q in range(len(L)):
        R[q], s_, w_ = checked_roi(spd[q], vn[q], L[q], O[q], pix, cfg, bool(wide[q]) if wide is not None else False,
                                   X[q], sp_mm, shape)
        st.append(s_)
        why.append(w_)
    return R, np.array(st), why


def end_planes(nref, s, rad, tol):
    """Planes at the two ends cut by the model's inlet / outlet cap: their CFD volume per cycle differs from that of
    the vessel just inside (median over one radius to one radius + 20 mm)."""
    bad = np.zeros(len(s), bool)
    for order in (np.arange(len(s)), np.arange(len(s))[::-1]):
        d = np.abs(s - s[order[0]])
        r0 = rad[order[0]]
        win = (d >= r0) & (d <= r0 + 20)
        if not win.any():
            continue
        ref = np.median(nref[win])
        for q in order:
            if d[q] > 2 * r0 or abs(nref[q] - ref) <= tol * max(abs(ref), 1e-9):
                break
            bad[q] = True
    return bad


def grid_on_plane(c, tvec, half, pix):
    """Points (a, a, 3) of a square plane through c, square to tvec."""
    o = np.arange(-half, half + 1e-9, pix)
    A, B = np.meshgrid(o, o, indexing="ij")
    e1, e2 = basis(tvec)
    return c + A[..., None] * e1 + B[..., None] * e2, o


def roi_series(V, P_mm, tvec, sp_mm, cfg, comps, pix):
    """Over the ROI points P_mm (n, 3), every frame: flow (cm3/s, through tvec), mean through-plane velocity, mean
    speed (m/s), mean of each stored component u, v, w (m/s)."""
    idx = (P_mm / sp_mm).T
    nt = V.shape[0]
    out = {"flow": np.zeros(nt), "through": np.zeros(nt), "speed": np.zeros(nt), **{c: np.zeros(nt) for c in comps}}
    if len(P_mm) == 0:
        for k_ in out:
            out[k_][:] = np.nan
        return out
    axes = list(cfg["array_axes"])
    for k in range(nt):
        g = [ndi.map_coordinates(V[k, c], idx, order=1, mode="constant") for c in range(3)]
        vn = sum(g[c] * tvec[c] for c in range(3))
        out["flow"][k] = vn.sum() * pix * pix
        out["through"][k] = vn.mean()
        out["speed"][k] = np.sqrt(g[0] ** 2 + g[1] ** 2 + g[2] ** 2).mean()
        for c in comps:
            sgn = -1.0 if cfg["velocity_axes"][c][0] == "-" else 1.0
            out[c][k] = sgn * g[axes.index(cfg["velocity_axes"][c][1])].mean()
    return out


def world_to_box(Xw_cm, T, o, lo, sp_mm, axes):
    """World coordinates (cm) -> mm in the vessel box, along the array axes."""
    ijk = np.linalg.solve(T, (np.atleast_2d(Xw_cm) - o).T).T
    return np.stack([(ijk[:, "ijk".index(a)] - lo[q]) * sp_mm[q] for q, a in enumerate(axes)], 1)


def cap_flow_like_part2(Vk, Pw_cm, tris, normals, areas, T, o, lo, axes):
    """Flow through a cap exactly as Part 2 (Patient_Specific_BC_Velocity_Application.py) computes it: u, v, w interpolated trilinearly at
    every cap node (cap nodes -> voxels with the image geometry), turned into the world frame, then for every triangle
    area x (mean velocity of its 3 nodes . outward normal), summed over the cap. cm³/s per frame, positive = out of
    the model (Part 2 / SimVascular sign). Vk: velocity box (t, 3, a0, a1, a2) in m/s along the array axes."""
    ijk = np.linalg.solve(T, (Pw_cm - o).T).T
    coords = np.array([ijk[:, "ijk".index(a)] - lo[q] for q, a in enumerate(axes)])
    Dm = T / np.linalg.norm(T, axis=0)                        # unit vectors of i, j, k in the world frame
    size = np.array(Vk.shape[2:])
    inside_box = bool(np.all((coords >= 0) & (coords <= size[:, None] - 1)))
    a0 = np.clip(np.floor(coords.min(1)).astype(int) - 2, 0, size - 1)
    a1 = np.clip(np.ceil(coords.max(1)).astype(int) + 3, 1, size)
    sub = tuple(slice(int(x), int(y)) for x, y in zip(a0, a1))
    c_sub = coords - a0[:, None]
    Q = np.zeros(Vk.shape[0])
    for f_ in range(Vk.shape[0]):
        v_img = np.zeros((len(Pw_cm), 3))
        for q, a in enumerate(axes):
            v_img[:, "ijk".index(a)] = ndi.map_coordinates(np.asarray(Vk[f_, q][sub], float), c_sub, order=1,
                                                           mode="nearest")
        vel = 100.0 * v_img @ Dm.T                            # cm/s, world frame
        Q[f_] = float((areas * np.sum(vel[tris].mean(axis=1) * normals, axis=1)).sum())
    return Q, inside_box


# =============================================================================
# 3. QUESTIONS AND GEOMETRY
# =============================================================================
def questions(cfg):
    cfg["patient_file"] = ask(cfg, "ORIGINAL patient 4D flow file (.h5/.npz)", cfg["patient_file"], check=exists)
    cfg["cfd_grid_file"] = ask(cfg, "CFD on the MRI grid (CFD_on_MRI_grid.h5)", cfg["cfd_grid_file"], check=exists)
    cfg["mock_mri_file"] = ask(cfg, "Mock MRI (CFD_MRI_like.h5)", cfg["mock_mri_file"], check=exists)
    cfg["period_s"] = ask(cfg, "Cardiac period T [s] (as in Parts 2 and 3)", cfg["period_s"], cast=float,
                          check=lambda x: None if x > 0 else "Must be positive.")
    cfg["vessel_name"] = ask(cfg, "Name of the main vessel", cfg["vessel_name"] or "vessel")
    br = ask(cfg, "Branch names, in the order they leave the main vessel (names separated by spaces / none = numbered)",
             cfg["branch_names"] or "none")
    cfg["branch_names"] = "" if br.strip().lower() == "none" else br
    seg = cfg["segment_names"]
    if isinstance(seg, (list, tuple)):
        seg = " ".join(seg)
    cfg["segment_names"] = ask(cfg, "Segment names: before the first branch, between the first and the last, after the "
                                    "last (3 names separated by spaces)", seg,
                               check=lambda x: None if len(x.split()) == 3 else "Give three names (no spaces inside a name).")
    txt = ask(cfg, "Slices (axial / coronal / sagittal, one or more / none)", cfg["slice_orientations"] or "none")
    cfg["slice_orientations"] = txt
    for w in ([] if txt.strip().lower() == "none" else txt.split()):
        if w not in ORIENT:
            raise ValueError(f"Unknown orientation '{w}': use axial, coronal or sagittal.")
        cfg["slice_indices"][w] = ask(cfg, f"  {w} slice index(es) (numbers as in the files / auto = the slice with the "
                                           f"most vessel)", cfg["slice_indices"].get(w, "auto"))
    caps, n = [], 0
    defaults = list(cfg["cap_files"] or [])
    while True:
        default = defaults[n] if n < len(defaults) else "none"
        p = ask(cfg, f"Cap / plane {n + 1} of the model (.vtp path / none = no more)", default,
                check=lambda x: None if x.lower() == "none" or os.path.isfile(x) else f"File not found: {x}")
        if p.lower() == "none":
            break
        caps.append(p)
        n += 1
        if not cfg["interactive"] and n >= len(defaults):
            break
    cfg["cap_files"] = caps
    cfg["figure_frames"] = ask(cfg, "Frames for the cross-section and slice figures (peak / all / frame numbers)",
                               cfg.get("figure_frames") or "peak",
                               check=lambda x: None if x.strip().lower() in ("peak", "all") or
                               all(v.isdigit() for v in x.replace(",", " ").split()) else "Use peak, all or frame numbers.")
    cfg["output_dir"] = ask(cfg, "Output folder", cfg["output_dir"] or os.path.join(HERE, "CFD_vs_MRI_comparison"))
    return cfg


def geometry(cfg, files):
    """Image matrix T (cm per voxel step, columns i, j, k), origin o (cm, or None), voxel size (mm) along the
    array axes, and a note if the axes are not orthogonal."""
    T = o = None
    for f in files.values():
        if "image_matrix" in f.keys():
            T = np.asarray(f["image_matrix"], float).reshape(3, 3)
            if "image_origin" in f.keys():
                o = np.asarray(f["image_origin"], float).ravel()[:3]
            break
    if T is None:
        vti = ask(cfg, "SimVascular image (.vti) for the image geometry", cfg["simvascular_vti"], check=exists)
        hdr = ask(cfg, "SimVascular image header (.vti.hdr)", cfg["simvascular_hdr"] or vti + ".hdr", check=exists)
        cfg["simvascular_vti"], cfg["simvascular_hdr"] = vti, hdr
        T, o = read_simvascular_geometry(vti, hdr)
    step_cm = np.linalg.norm(T, axis=0)
    cosang = (T / step_cm).T @ (T / step_cm)
    note = None
    if np.abs(cosang - np.eye(3)).max() > 0.02:
        note = "the image axes are not orthogonal: distances along the centreline are approximate"
    return T, o, np.array([10 * step_cm["ijk".index(a)] for a in cfg["array_axes"]]), note


# =============================================================================
# 4. MAIN
# =============================================================================
def main(cfg=None):
    cfg = dict(SETTINGS if cfg is None else cfg)
    cfg["slice_indices"] = dict(cfg.get("slice_indices") or {})
    t_start = time.time()
    print("=" * 76)
    print("  CFD vs patient 4D flow MRI: complete comparison")
    print("=" * 76)
    cfg = questions(cfg)
    out = cfg["output_dir"]
    os.makedirs(out, exist_ok=True)
    notes = []

    # ---------------- data ----------------
    paths = {"patient": cfg["patient_file"], "cfd": cfg["cfd_grid_file"], "mock": cfg["mock_mri_file"]}
    files = {k: open_data(p) for k, p in paths.items()}
    venc = None                                         # the scan's VENC (m/s), for the aliasing check
    for f_ in (files["patient"], files["mock"]):
        try:
            for key_ in ("venc_u", "venc_v", "venc_w", "venc", "VENC"):
                if key_ in f_.keys():
                    v_ = float(np.nanmax(np.asarray(f_[key_], float)))
                    venc = max(venc or 0.0, v_ / 100.0 if v_ > 10 else v_)
            if venc is None and hasattr(f_, "attrs") and "venc_m_s" in f_.attrs:
                venc = float(np.asarray(f_.attrs["venc_m_s"]).ravel()[0])
        except (KeyError, TypeError, ValueError):
            pass
        if venc:
            break
    keys0 = list(files["patient"].keys())
    comps = tuple(cfg["components"] or next((c for c in COMMON_NAMES if all(k in keys0 for k in c)), ()))
    if not comps:
        raise KeyError(f"No velocity components found in the patient file. Datasets: {keys0}")
    shape = tuple(files["patient"][comps[0]].shape)
    for k, f in files.items():
        if tuple(f[comps[0]].shape) != shape:
            raise ValueError(f"{paths[k]} has shape {tuple(f[comps[0]].shape)}, the patient {shape}: not the same grid.")
    t_ax = cfg["time_axis"] % 4
    nt = shape[t_ax]
    to_m_s = UNIT_TO_CM_S[cfg["velocity_unit"]] / 100.0
    T_img, o_img, sp_mm, gnote = geometry(cfg, files)
    if gnote:
        notes.append(gnote)
    ffile = next((files[k] for k in ("cfd", "mock") if "fluid_fraction" in files[k].keys()), None)
    if ffile is None:
        raise KeyError("No 'fluid_fraction' in the CFD files: make them with the mock MRI creation script (Part 3).")
    frac_full = np.asarray(ffile["fluid_fraction"], np.float32)
    idx = np.argwhere(frac_full >= 0.5)
    m_ = int(cfg["crop_margin_voxels"])
    lo = np.maximum(idx.min(0) - m_, 0)
    hi = np.minimum(idx.max(0) + m_ + 1, frac_full.shape)
    box = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
    frac = frac_full[box]
    del frac_full
    T = cfg["period_s"]
    t = np.linspace(0.0, T, nt)
    print(f"Grid {shape}, {nt} frames; voxel {np.round(sp_mm, 4)} mm along {tuple(cfg['array_axes'])}; "
          f"vessel box {tuple(int(b - a) for a, b in zip(lo, hi))} from {tuple(int(x) for x in lo)}")
    print("Reading the velocities in the vessel box ...")
    V = {}
    try:
        for k, f in files.items():
            V[k] = velocity_vector(cfg, comps, f, box, t_ax, to_m_s)
    except OSError as e:
        raise OSError(f"Could not read {paths[k]}: the operating system failed to read the file ({e}). This is not a "
                      "problem of the data or the script: check that the drive is connected and awake; in Jupyter "
                      "restart the kernel (an earlier run may hold a stale handle); or copy the file to a local "
                      "disk and use that copy.") from None
    finally:
        for f in files.values():                     # everything needed is in memory now: release the files
            if hasattr(f, "close"):
                try:
                    f.close()
                except Exception:
                    pass
    ref = "cfd"                                                # the CFD on the grid is the reference
    vessel = frac >= 0.5
    peak = int(np.argmax([np.sqrt((V["patient"][k][:, vessel] ** 2).sum(0)).mean() for k in range(nt)]))
    sysf = [k for k in (peak - 1, peak, peak + 1) if 0 <= k < nt]
    ff_ = str(cfg["figure_frames"]).strip().lower()
    fig_frames = [peak] if ff_ == "peak" else list(range(nt)) if ff_ == "all" else \
        sorted({int(v) for v in ff_.replace(",", " ").split() if 0 <= int(v) < nt})
    if not fig_frames:
        notes.append(f"No frame among {cfg['figure_frames']} exists (0-{nt - 1}): figures at peak systole.")
        fig_frames = [peak]
    print(f"Patient peak systole: frame {peak} (t = {t[peak]:.3f} s)")
    pix = cfg["plane_pixel_mm"]
    vname = cfg["vessel_name"]
    D = {k: os.path.join(out, x) for k, x in [("flow", "01_Flow"), ("vel", "02_Velocity"), ("xs", "03_Cross_sections"),
                                              ("vox", "05_Voxel_statistics"), ("chk", "07_Checks")]}
    for d in D.values():
        os.makedirs(d, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

    # ---------------- centreline, segments ----------------
    print("Centreline of the CFD vessel ...")
    names = cfg["branch_names"].split()
    cl, branches = model_centreline(frac, V[ref], peak, sp_mm, cfg, names)
    s = cl["s"]
    if cl["method"] == "wall_distance":
        notes.append(f"Very wide vessel (largest lumen radius {cl['radius_max_mm']:.0f} mm = {cl['radius_ratio']:.1f} x the "
                     f"median {cl['radius_median_mm']:.0f} mm): the centrelines follow the middle of the lumen "
                     "(wall-distance paths), the branches are traced from their ends to where they meet the main line.")
    dist_wall = ndi.distance_transform_edt(vessel, sampling=sp_mm)
    r_cl = sample(dist_wall, cl["Z"], sp_mm)
    need = (1.25 if cl["method"] == "wall_distance" else 1.0) * float(r_cl.max()) + cfg["roi_window_mm"] / 2 + 2
    if need > cfg["plane_half_size_mm"]:
        notes.append(f"Planes enlarged from {2 * cfg['plane_half_size_mm']:.0f} to {2 * np.ceil(need):.0f} mm to hold "
                     "the widest cross-section.")
        cfg["plane_half_size_mm"] = float(np.ceil(need))
    print(f"   {vname}: {s[-1]:.0f} mm, {len(s)} planes; branches (where their centrelines meet the {vname}'s): " +
          (", ".join(f"{b['name']} at {b['takeoff_mm']:.0f} mm ({b['length_mm']:.0f} mm long)" for b in branches) or "none"))
    if names and len(names) != len(branches):
        notes.append(f"{len(branches)} branches found but {len(names)} names given: the branches are numbered.")

    # =================================================================
    # 01 FLOW
    # =================================================================
    print("01 Flow through the planes (each data set on its own ROI) ...")
    X, o_pl = plane_points(cl["Z"], cl["Tg"], cfg)
    Lm, Om, Fpl = plane_lumens(X, frac, sp_mm)
    regs_ref, _, _ = plane_regions(X, frac, sp_mm, cfg["reference_margin_mm"], pix)
    Qref = flux(V[ref], X, cl["Tg"], regs_ref, sp_mm, pix)
    nref = np.array([trapz(q, t) for q in Qref])
    tol_end = cfg["end_plane_tolerance"]
    endp = end_planes(nref, s, r_cl, tol_end)
    area_l = Lm.sum((1, 2)) * pix * pix / 100.0
    roi, status, reason, Q = {}, {}, {}, {}
    a_loc = np.array([area_l[np.abs(s - s[q]) <= 40][area_l[np.abs(s - s[q]) <= 40] > 0].min() if area_l[q] > 0 else 0
                      for q in range(len(s))])
    wide = area_l > 1.5 * a_loc                 # planes in a sac (much wider than the vessel nearby): a jet is normal
    for k in ("patient", "cfd", "mock"):          # the mock MRI's own ROIs: the check of the method (07)
        spd, vns = plane_speed(V[k], X, sp_mm, sysf, cl["Tg"])
        roi[k], status[k], reason[k] = rois_on_planes(spd, vns, Lm, Om, X, pix, sp_mm, frac.shape, cfg, wide)
        for q in np.flatnonzero(endp):
            reason[k][q] = "plane cut by the model's inlet / outlet cap (CFD flow incomplete)" + (
                "; " + reason[k][q] if reason[k][q] else "")
        Q[k] = flux(V[k], X, cl["Tg"], roi[k], sp_mm, pix)
    # the noise band: the mock MRI on the CFD's own ROI minus the CFD = the scatter of one noisy measurement
    Qmock = flux(V["mock"], X, cl["Tg"], roi["cfd"], sp_mm, pix)   # the mock MRI on the CFD's ROI: the CFD + the noise
    dQn = Qmock - Q["cfd"]
    band = 1.96 * dQn.std(1)                                      # +/- cm3/s per plane, 95 % of single frames
    dtf = T / (nt - 1)
    band_net = 1.96 * dQn.std(1) * dtf * np.sqrt(nt - 1)          # +/- cm3 on the net volume per cycle
    valid = np.ones(len(s), bool)                                # every plane is measured and counted
    area_r = {k: roi[k].sum((1, 2)) * pix * pix / 100.0 for k in roi}
    lim = status["patient"] == "limited"
    unrel = status["patient"] == "unreliable"
    print(f"   patient ROI: {int((status['patient'] == 'ok').sum())} planes ok, {int(lim.sum())} limited (neighbouring "
          f"flow), {int(unrel.sum())} unreliable (measured on the CFD lumen); {int(endp.sum())} plane(s) cut by the "
          f"model's inlet / outlet (marked)")

    # branches
    br_rows, bp_rows = [], []
    for b in branches:
        Xb, _ = plane_points(b["Z"], b["Tg"], cfg)
        Lb, Ob, _ = plane_lumens(Xb, frac, sp_mm)
        rb_ref, _, _ = plane_regions(Xb, frac, sp_mm, cfg["reference_margin_mm"], pix)
        ab = Lb.sum((1, 2)) * pix * pix / 100
        ok = (ab > 0) & np.array([in_image(Xb[q][rb_ref[q]], sp_mm, frac.shape) for q in range(len(Xb))])
        if not ok.any():
            notes.append(f"{b['name']}: no plane of this branch lies fully inside the image; not analysed.")
            continue
        nb_ref = np.array([trapz(q, t) for q in flux(V[ref], Xb, b["Tg"], rb_ref, sp_mm, pix)])
        outer = ok & (b["s"] >= 0.5 * b["s"][-1])
        a_ref = np.median(ab[outer]) if outer.any() else np.median(ab[ok])
        cand = np.flatnonzero((b["s"] >= 5.0) & ok & (ab <= 1.5 * a_ref))
        tol = cfg["branch_volume_tolerance"]
        best = []
        for i0 in range(len(cand)):            # longest run of neighbouring planes with a constant CFD volume
            run = [cand[i0]]
            for j in cand[i0 + 1:]:
                if j != run[-1] + 1:
                    break
                vals = nb_ref[run + [j]]
                if vals.max() - vals.min() > tol * max(abs(np.median(vals)), 1e-9):
                    break
                run.append(j)
            if len(run) > len(best):
                best = run
        use = np.zeros(len(Xb), bool)
        if len(best) >= 2:
            use[best] = True
        else:
            use = (b["s"] >= 5.0) & ok & (ab <= 1.5 * ab[ok].min())
            if not use.any():
                use = ok & (ab == ab[ok].min())
            notes.append(f"{b['name']}: the CFD volume is not constant over any two neighbouring planes; see "
                         "07_Checks/branch_planes.csv.")
        sel = np.flatnonzero(use)
        b["sel"], b["X"] = sel, Xb
        row = {"branch": b["name"], "takeoff_mm": b["takeoff_mm"], "length_mm": b["length_mm"],
               "cfd_lumen_area_cm2": float(np.median(ab[use])), "planes": int(use.sum())}
        b["Q"], b["status"], b["roi"] = {}, {}, {}
        for k in ("patient", "cfd"):
            spd, vns = plane_speed(V[k], Xb[sel], sp_mm, sysf, b["Tg"][sel])
            r_, st_, why_ = rois_on_planes(spd, vns, Lb[sel], Ob[sel], Xb[sel], pix, sp_mm, frac.shape, cfg)
            qb = flux(V[k], Xb[sel], b["Tg"][sel], r_, sp_mm, pix)
            good = st_ != "unreliable"
            b["status"][k], b["roi"][k] = st_, r_
            b["Q"][k] = np.median(qb, axis=0)                      # every measuring plane, median
            if k == "cfd":                                         # noise band of this branch (mock on the CFD ROI)
                qm_ = np.median(flux(V["mock"], Xb[sel], b["Tg"][sel], r_, sp_mm, pix), axis=0)
                b["band"] = 1.96 * float(np.std(qm_ - b["Q"]["cfd"]))
                b["Qmock"] = qm_
            nv = np.array([trapz(q, t) for q in qb])
            row[f"{k}_planes_with_own_roi"] = f"{int(good.sum())} of {len(sel)}"
            row[f"{k}_roi_area_cm2"] = float(np.median(r_.sum((1, 2)) * pix * pix / 100))
            row[f"net_volume_{k}_cm3"] = float(np.median(nv))
            row[f"peak_flow_{k}_cm3_s"] = float(np.median(qb.max(1)))
            if k == "patient":
                b["reliable"] = bool(good.sum() >= max(1, int(np.ceil(0.5 * len(sel)))))   # at least half the planes
                bad_why = [w for w, g_ in zip(why_, good) if not g_]
                row["patient_data"] = "reliable" if b["reliable"] else \
                    (f"unreliable: {int(good.sum())} of {len(sel)} planes with an own ROI "
                     f"({bad_why[0].split(' (')[0] if bad_why else 'no flow'}); measured on the CFD lumen")
        row["noise_band_cm3_s"] = b["band"]
        row["net_volume_error_%"] = 100 * (row["net_volume_cfd_cm3"] - row["net_volume_patient_cm3"]) / abs(row["net_volume_patient_cm3"]) \
            if row["net_volume_patient_cm3"] else np.nan
        br_rows.append(row)
        pst = dict(zip(sel, b["status"]["patient"]))
        for q in range(len(Xb)):
            bp_rows.append({"branch": b["name"], "s_mm": b["s"][q], "cfd_lumen_area_cm2": ab[q], "inside_image": bool(ok[q]),
                            "used": bool(use[q]), f"net_volume_{ref}_cm3": nb_ref[q], "patient_roi": pst.get(q, "")})

    # where each branch's flow really leaves the main vessel: where the CFD's net volume through the main vessel's
    # planes steps down by that branch's own CFD volume. A branch centreline can run inside the main vessel for
    # some way before it leaves (it starts where the skeletons meet), so its geometric take-off lies downstream of
    # the opening. The segments are cut where the flow leaves: the first segment ends where the first branch's flow
    # starts to leave, the last starts where the last branch's flow has left.
    for b in branches:
        b["takeoff_geometric_mm"] = b["takeoff_mm"]
    good_p = ~endp
    vb_of = {r_["branch"]: r_["net_volume_cfd_cm3"] for r_ in br_rows}
    flow_br = [b for b in branches if b["name"] in vb_of]
    if flow_br:
        first = good_p & (s < flow_br[0]["takeoff_mm"])
        level = float(np.median(nref[first])) if first.any() else float(np.median(nref[good_p][:3]))
        s_from = 0.0
        for b in flow_br:
            vb = vb_of[b["name"]]
            win = good_p & (s >= s_from) & (s <= b["takeoff_geometric_mm"] + 30.0)
            drop = (level - nref) * np.sign(vb) if vb else np.zeros_like(nref)   # volume gone from the main vessel
            def first_s(frac_):
                hit = np.flatnonzero(win & (drop >= frac_ * abs(vb)))
                return float(s[hit[0]]) if hit.size else None
            st_, md_, en_ = first_s(0.1), first_s(0.5), first_s(0.9)
            if abs(vb) < max(0.02 * abs(level), 0.5) or None in (st_, md_, en_):
                notes.append(f"{b['name']}: no clear step of the CFD volume in the {vname} where its flow leaves; "
                             f"placed where its centreline meets the {vname}'s ({b['takeoff_mm']:.0f} mm).")
                b["leave_mm"] = (b["takeoff_mm"], b["takeoff_mm"])
            else:
                b["takeoff_mm"], b["leave_mm"] = md_, (st_, en_)
                s_from = en_
            level -= vb
        for r_ in br_rows:
            b = next(x for x in branches if x["name"] == r_["branch"])
            r_["takeoff_mm"] = b["takeoff_mm"]
            r_["flow_leaves_from_mm"], r_["flow_leaves_to_mm"] = b["leave_mm"]
            r_["takeoff_where_centrelines_meet_mm"] = b["takeoff_geometric_mm"]
        print("   branch flow leaves the " + vname + ": " + ", ".join(
            f"{b['name']} {b['leave_mm'][0]:.0f}-{b['leave_mm'][1]:.0f} mm (centrelines meet at "
            f"{b['takeoff_geometric_mm']:.0f} mm)" for b in flow_br))
    for b in branches:
        b.setdefault("leave_mm", (b["takeoff_mm"], b["takeoff_mm"]))
    sn = cfg["segment_names"].split()
    if branches:
        e0 = branches[0]["leave_mm"][0]
        e1 = branches[-1]["leave_mm"][1]
        segs = {f"{sn[0]} (0-{e0:.0f} mm)": (0, e0)}
        if len(branches) > 1 or e1 > e0:
            segs[f"{sn[1]} ({e0:.0f}-{e1:.0f} mm)"] = (e0, e1)
        segs[f"{sn[2]} ({e1:.0f}-{s[-1]:.0f} mm)"] = (e1 + 1e-6, s[-1])
    else:
        segs = {}
    segs[f"whole {vname}"] = (0, s[-1])
    seg_names = list(segs)
    seg_short = {k_: k_.split(" (")[0] for k_ in seg_names}
    tk = [b["leave_mm"][1] for b in branches]          # where each branch's flow has left (PWV fit, "first 50 mm")

    # errors per segment, pulse wave
    ef = waveform_errors(np.where(valid[:, None], Q["patient"], 0), np.where(valid[:, None], Q["cfd"], 0), t, flow=True)
    for k_ in ef:
        ef[k_] = np.where(valid, ef[k_], np.nan)
    flow_rows = []
    for nm_, (a_, b_) in segs.items():
        sel = (s >= a_) & (s <= b_)
        v = sel & valid
        if not v.any():
            continue
        flow_rows.append({"segment": nm_, "planes_used": int(v.sum()), "nRMSE_%": float(np.mean(ef["nrmse"][v])),
                          "nRMSE_systole_%": float(np.nanmean(ef["nrmse_sys"][v])),
                          "peak_patient": float(np.mean(ef["peak_patient"][v])), "peak_cfd": float(np.mean(ef["peak_cfd"][v])),
                          "peak_error_%": float(np.mean(ef["peak"][v])), "abs_peak_error_%": float(np.mean(np.abs(ef["peak"][v]))),
                          "net_volume_patient_cm3": float(np.mean(ef["net_patient"][v])),
                          "net_volume_cfd_cm3": float(np.mean(ef["net_cfd"][v])),
                          "net_volume_error_%": float(np.mean(ef["net"][v])), "r": float(np.mean(ef["r"][v])),
                          "patient_roi_area_cm2": float(np.median(area_r["patient"][v])),
                          "cfd_roi_area_cm2": float(np.median(area_r["cfd"][v])),
                          "patient_planes_ok": int((v & (status["patient"] == "ok")).sum()),
                          "patient_planes_limited": int((v & lim).sum()), "patient_planes_unreliable": int((v & unrel).sum()),
                          "model_end_planes": int((v & endp).sum()),
                          "noise_band_cm3_s": float(np.median(band[v])), "noise_band_net_cm3": float(np.median(band_net[v])),
                          "noise_band_peak_%": float(np.median(100 * band[v] / np.maximum(ef["peak_patient"][v], 1e-9)))})
    write_csv(os.path.join(D["flow"], "errors_flow.csv"), flow_rows)
    if br_rows:
        write_csv(os.path.join(D["flow"], "branches.csv"), br_rows)
    feet = {"patient": np.array([foot(q, t) if np.isfinite(q[0]) else np.nan for q in Q["patient"]])}
    feet["cfd"] = np.array([foot(q, t) for q in Qref])            # CFD timing (on the lumen + margin)
    fit = (s > (tk[-1] if tk and cfg["pwv_fit"] == "last" else -1)) & np.isfinite(feet["patient"])
    pwv = None
    if fit.sum() > 5:
        A1 = np.polyfit(s[fit], feet["patient"][fit], 1)
        pwv = dict(value=1e-3 / A1[0] if A1[0] > 0 else np.inf, r=float(np.corrcoef(s[fit], feet["patient"][fit])[0, 1]),
                   coef=A1, s0=float(s[fit].min()), s1=float(s[fit].max()))
    with open(os.path.join(D["flow"], "flow_vs_distance.csv"), "w") as fh:
        fh.write("s_mm,cfd_lumen_area_cm2,patient_roi_area_cm2,cfd_roi_area_cm2,patient_roi,frame,t_s,"
                 "Q_patient_cm3_s,Q_cfd_cm3_s,noise_band_cm3_s\n")
        for q in range(len(s)):
            for k in range(nt):
                fh.write(f"{s[q]:.2f},{area_l[q]:.3f},{area_r['patient'][q]:.3f},{area_r['cfd'][q]:.3f},{status['patient'][q]},"
                         f"{k},{t[k]:.6f},{Q['patient'][q, k]:.4f},{Q['cfd'][q, k]:.4f},{band[q]:.4f}\n")
    with open(os.path.join(D["flow"], "pulse_wave.csv"), "w") as fh:
        fh.write("s_mm,foot_patient_s,foot_cfd_s\n")
        for q in range(len(s)):
            fh.write(f"{s[q]:.2f},{feet['patient'][q]:.5f},{feet['cfd'][q]:.5f}\n")

    xlab = f"Distance along the {vname} from the inlet (mm)"

    def marks(ax, top=False):
        lvl, last = 0, None
        for b in branches:
            ax.axvline(b["takeoff_mm"], color="0.7", lw=0.6, ls=":")
            if top:                                   # names close together: stagger them so they do not overlap
                near = last is not None and b["takeoff_mm"] - last < 0.07 * max(s[-1], 1.0)
                lvl = (lvl + 1) % 2 if near else 0
                last = b["takeoff_mm"]
                ax.text(b["takeoff_mm"] + 1.5, 0.97 - 0.07 * lvl, b["name"], transform=ax.get_xaxis_transform(),
                        fontsize=7, color="0.4", va="top", zorder=5,
                        bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.85))

    def head(fig, axs, title, ncol, extra=None, bottom=0.0):
        fig.align_ylabels(axs)
        h, l = axs[0].get_legend_handles_labels()
        if extra:
            h, l = h + extra[0], l + extra[1]
        rows = int(np.ceil(len(l) / ncol))
        hgt = fig.get_size_inches()[1]
        top = 1 - (0.42 + 0.17 * rows) / hgt                  # room for the title and every legend row
        fig.tight_layout(rect=(0, bottom, 1, top))
        x0 = axs[0].get_position().x0
        fig.text(x0, 1 - 0.08 / hgt, title, ha="left", va="top", fontsize=10)
        fig.legend(h, l, loc="upper left", bbox_to_anchor=(x0, 1 - 0.36 / hgt), ncol=ncol, frameon=False, fontsize=7.5)

    fig, axs = plt.subplots(2, 1, figsize=(7.2, 5.4), sharex=True)
    for ax, fn, ylab, bd in [(axs[0], lambda Qx: Qx[:, peak], "Flow at peak systole (cm³/s)", band),
                             (axs[1], lambda Qx: np.array([trapz(q, t) for q in Qx]), "Net volume per cycle (cm³)", band_net)]:
        for k in ("patient", "cfd"):
            y = fn(Q[k])
            if k == "cfd":
                ax.fill_between(s, y - bd, y + bd, color=CC, alpha=0.15, lw=0,
                                label="Noise band of the CFD (±1.96 SD, from the mock MRI)")
            ax.plot(s, y, color=COL[k], lw=1.4, label=LAB[k])
            if k == "patient" and lim.any():
                ax.plot(s[lim], y[lim], "o", mfc="none", mec=CP, ms=3.2, mew=0.7,
                        label="Patient ROI limited (flow outside the vessel nearby)")
            if k == "patient" and unrel.any():
                ax.plot(s[unrel], y[unrel], "x", color="#c0392b", ms=4, mew=1.0,
                        label="Patient ROI unreliable (measured on the CFD lumen)")
        if endp.any():
            ax.plot(s[endp], np.full(endp.sum(), 0.03), "s", color="0.55", ms=3, transform=ax.get_xaxis_transform(),
                    label="Plane cut by the model's inlet / outlet")
        marks(ax, ax is axs[0])
        ax.set_ylabel(ylab)
        ax.margins(x=0.01)
    axs[1].set_xlabel(xlab)
    head(fig, axs, f"Flow rate through the {vname} vs distance: patient vs CFD", 2)
    fig.savefig(os.path.join(D["flow"], "flow_vs_distance.png"), dpi=200)
    plt.close(fig)

    def space_time(P, C, sgrid, unit, vmin, vmax, dmax, fname, cmap, folder, title):
        fig = plt.figure(figsize=(7.2, 3.2))
        gs = fig.add_gridspec(1, 6, width_ratios=[1, 1, 0.06, 0.55, 1, 0.06], wspace=0.08)
        a0, a1, c0, a2, c2 = (fig.add_subplot(gs[i]) for i in (0, 1, 2, 4, 5))
        ext = (t[0], t[-1], sgrid[0], sgrid[-1])
        cm1, cm2 = plt.get_cmap(cmap).copy(), plt.get_cmap("RdBu_r").copy()
        cm1.set_bad("0.85")
        cm2.set_bad("0.85")
        for ax, d_, ti in [(a0, P, "Patient"), (a1, C, LAB["cfd"])]:
            im = ax.imshow(np.ma.masked_invalid(d_), origin="lower", aspect="auto", extent=ext, cmap=cm1, vmin=vmin, vmax=vmax)
            ax.set_title(ti, loc="left", fontsize=8.5)
            ax.set_xlabel("t (s)")
        a1.tick_params(labelleft=False)
        fig.colorbar(im, cax=c0).set_label(unit)
        im2 = a2.imshow(np.ma.masked_invalid(C - P), origin="lower", aspect="auto", extent=ext, cmap=cm2, vmin=-dmax, vmax=dmax)
        a2.set_title("CFD − patient", loc="left", fontsize=8.5)
        a2.set_xlabel("t (s)")
        a2.tick_params(labelleft=False)
        fig.colorbar(im2, cax=c2).set_label("Difference, " + unit)
        a0.set_ylabel("Distance from the inlet (mm)")
        for ax in (a0, a1, a2):
            for b in branches:
                ax.axhline(b["takeoff_mm"], color="0.5", lw=0.5, ls=":")
        fig.suptitle(title, x=0.01, y=1.06, ha="left", fontsize=9.5)
        fig.savefig(os.path.join(folder, fname), dpi=200, bbox_inches="tight")
        plt.close(fig)

    qmax = float(np.nanpercentile(np.abs(Q["patient"]), 99))
    space_time(Q["patient"], Q["cfd"], s, "cm³/s", -qmax, qmax, 0.6 * qmax, "flow_space_time.png", "RdBu_r", D["flow"],
               f"Flow rate along the {vname} over the cycle")

    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ax.plot(s, 1000 * feet["patient"], "o", color=CP, ms=3, label=LAB["patient"])
    ax.plot(s, 1000 * feet["cfd"], "s", color=CC, ms=2.5, label=LAB["cfd"])
    if pwv is not None:
        xx = np.array([pwv["s0"], pwv["s1"]])
        ax.plot(xx, 1000 * np.polyval(pwv["coef"], xx), color=CP, lw=1.0)
        ax.text(0.98, 0.05, f"patient PWV ≈ {pwv['value']:.1f} m/s (r = {pwv['r']:.2f})", transform=ax.transAxes,
                ha="right", fontsize=8)
    marks(ax, True)
    ax.set_xlabel(xlab)
    ax.set_ylabel("Foot of the systolic upstroke (ms)")
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=8)   # above the plot
    fig.suptitle(f"Pulse wave travel along the {vname} (a rigid-wall CFD has none)", x=0.01, ha="left", fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(os.path.join(D["flow"], "pulse_wave.png"), dpi=200)
    plt.close(fig)

    # =================================================================
    # 02 VELOCITY ALONG EACH DATA SET'S OWN CENTRELINE
    # =================================================================
    print("02 Velocity along each data set's own centreline ...")
    sysf5 = [k for k in range(peak - 2, peak + 3) if 0 <= k < nt]
    search = ndi.distance_transform_edt(~vessel, sampling=sp_mm) <= cfg["lumen_search_mm"]
    own, bad = {}, []
    for k in ("patient", "cfd"):
        try:
            a = np.sqrt((V[k][sysf5] ** 2).sum(1)).mean(0)
            Lo = ndi.binary_opening((a > cfg["lumen_speed_threshold"]) & search)
            lab, nl = ndi.label(Lo)
            if nl == 0:
                raise RuntimeError(f"no voxels above {cfg['lumen_speed_threshold']} m/s")
            Lo = ndi.binary_fill_holes(lab == np.bincount(lab.ravel())[1:].argmax() + 1)
            own[k] = own_centreline(Lo, sp_mm, cfg, cl["root_mm"], cl["outlet_mm"], cl["method"])
            dd, ii = cKDTree(cl["Z"]).query(own[k]["Z"])
            cover = (s[ii].max() - s[ii].min()) / s[-1]
            if cover < 0.7 or np.median(dd) > np.median(r_cl):
                raise RuntimeError(f"it covers {100 * cover:.0f}% of the vessel, median {np.median(dd):.0f} mm from the model's line")
        except Exception as e:
            bad.append(f"{k}: {e}")
    if bad:
        notes.append("Own centrelines not usable (" + "; ".join(bad) + "): the velocity is compared on the model centreline.")
        own = {k: dict(Z=cl["Z"], Tg=cl["Tg"], s=s) for k in ("patient", "cfd")}
    own["mock"] = {k_: own["cfd"][k_] for k_ in ("Z", "Tg", "s")}     # the mock MRI on the CFD's own centreline
    for k in own:
        own[k]["vel"] = disk_velocity(cfg, V[k], comps, own[k]["Z"], own[k]["Tg"], sp_mm)
        dist, ix = cKDTree(cl["Z"]).query(own[k]["Z"])
        own[k]["s_model"], own[k]["dist"] = s[ix], dist
    inside = own["patient"]["s_model"] < s[-1] - 1
    cl_dist = (float(np.median(own["patient"]["dist"][inside])), float(np.percentile(own["patient"]["dist"][inside], 90)))
    sg = own["cfd"]["s_model"]
    mp = np.argsort(own["patient"]["s_model"])
    qty = list(comps) + ["speed", "along"]
    qlabel = {**{c: f"{c} (along {cfg['velocity_axes'][c]})" for c in comps}, "speed": "velocity magnitude",
              "along": "axial velocity (along the vessel)"}
    on_grid = {c: np.array([np.interp(sg, own["patient"]["s_model"][mp], own["patient"]["vel"][c][mp, k],
                                      left=np.nan, right=np.nan) for k in range(nt)]).T for c in qty}   # no extrapolation
    vel_rows = []
    have = np.isfinite(on_grid["speed"]).all(1)                  # points the patient's own centreline covers
    vsrc = {c: ("mock" if c == "speed" else "cfd") for c in qty}   # speed vs the mock MRI (noise inflates speed)
    for c in qty:
        for r in segment_rows(waveform_errors(on_grid[c][have], own[vsrc[c]]["vel"][c][have], t), sg[have], segs):
            vel_rows.append({"quantity": qlabel[c], "compared_with": LAB[vsrc[c]], **r})
    write_csv(os.path.join(D["vel"], "errors_centreline_velocity.csv"), vel_rows)
    with open(os.path.join(D["vel"], "centreline_velocity.csv"), "w") as fh:
        fh.write("dataset,s_on_model_mm,s_own_mm,distance_to_model_centreline_mm,frame,t_s," +
                 ",".join(f"{c}_m_s" for c in comps) + ",velocity_magnitude_m_s,axial_velocity_m_s\n")
        for k in own:
            for q in range(len(own[k]["s"])):
                for f_ in range(nt):
                    fh.write(f"{k},{own[k]['s_model'][q]:.2f},{own[k]['s'][q]:.2f},{own[k]['dist'][q]:.2f},{f_},{t[f_]:.6f}," +
                             ",".join(f"{own[k]['vel'][c][q, f_]:.5f}" for c in qty) + "\n")
    rows_ = [(c, f"{c}, along {cfg['velocity_axes'][c]} (m/s)") for c in comps] + \
            [("speed", "Velocity magnitude (m/s)"), ("along", "Axial velocity (m/s)")]
    fig, axs = plt.subplots(len(rows_), 1, figsize=(7.2, 1.75 * len(rows_)), sharex=True)
    for ax, (c, ylab) in zip(axs, rows_):
        ax.plot(own["patient"]["s_model"], own["patient"]["vel"][c][:, peak], color=CP, lw=1.3, label=LAB["patient"])
        ax.plot(sg, own[vsrc[c]]["vel"][c][:, peak], color=COL[vsrc[c]], lw=1.3, label=LAB[vsrc[c]])
        ax.axhline(0, color="0.6", lw=0.6)
        marks(ax, ax is axs[0])
        ax.set_ylabel(ylab)
        ax.margins(x=0.01, y=0.08)
    axs[-1].set_xlabel(xlab + ", model centreline")
    hm_, lm_ = axs[[c for c, _ in rows_].index("speed")].get_legend_handles_labels()
    head(fig, axs, "Velocity along each data set's own centreline at peak systole", 3, extra=(hm_[1:], lm_[1:]),
         bottom=0.32 / fig.get_size_inches()[1])
    fig.text(0.01, 0.003, "u, v, w, axial velocity: patient vs CFD. Velocity magnitude = √(u²+v²+w²) ≥ 0, so noise raises it:\n"
             "patient vs mock MRI (the CFD with the scan's noise).", fontsize=6.5, color="0.35")
    fig.savefig(os.path.join(D["vel"], "centreline_velocity_peak.png"), dpi=200)
    plt.close(fig)
    Pon = on_grid["along"]
    vmx = float(np.nanpercentile(np.abs(Pon), 99.5))
    space_time(Pon, own["cfd"]["vel"]["along"], sg, "m/s", -vmx, vmx, 0.5, "axial_velocity_space_time.png", "RdBu_r",
               D["vel"], "Axial velocity along each own centreline over the cycle")

    # =================================================================
    # 03 CROSS-SECTIONS AT STATIONS
    # =================================================================
    print("03 Cross-sections at stations ...")
    if str(cfg["stations_mm"]).strip().lower() == "auto":
        st = []
        for nm_, (a_, b_) in segs.items():
            if nm_.startswith("whole"):
                continue
            st += [0.5 * (a_ + b_)] if b_ - a_ < 80 else [a_ + 0.15 * (b_ - a_), a_ + 0.5 * (b_ - a_), a_ + 0.9 * (b_ - a_)]
        if not st:
            st = list(np.linspace(0.1, 0.9, 5) * s[-1])
    else:
        st = [float(x) for x in str(cfg["stations_mm"]).replace(",", " ").split()]
    # stations off the stretches where a branch's flow leaves (a plane there cuts the branch opening)
    free = ~endp
    for b in branches:
        lo_, hi_ = b.get("leave_mm", (b["takeoff_mm"], b["takeoff_mm"]))
        free &= ~((s >= lo_ - 2.0) & (s <= hi_ + 2.0))
    if not free.any():
        free = ~endp
    keep_q = np.flatnonzero(free)
    st_q = []
    for x in st:
        seg_ = next(((a_, b_) for nm_, (a_, b_) in segs.items() if not nm_.startswith("whole") and a_ <= x <= b_), None)
        inseg = keep_q[(s[keep_q] >= seg_[0]) & (s[keep_q] <= seg_[1])] if seg_ else keep_q
        if seg_ and inseg.size and seg_[1] - seg_[0] < 80 and str(cfg["stations_mm"]).strip().lower() == "auto":
            st_q.append(int(inseg[len(inseg) // 2]))      # short segment: the middle of its branch-free planes
        else:
            pool = inseg if inseg.size else keep_q
            st_q.append(int(pool[np.argmin(np.abs(s[pool] - x))]))
    st_q = list(dict.fromkeys(st_q))
    cols = []
    for q in st_q:
        cols.append(dict(title=f"{vname} {s[q]:.0f} mm", X=X[q], t=cl["Tg"][q], L=Lm[q], R={k: roi[k][q] for k in roi},
                         st={k: status[k][q] for k in roi}, Qd={k: Q[k][q] for k in Q},
                         rel=status["patient"][q] != "unreliable", band=float(band[q]), Qm=Qmock[q]))
    for b in branches:
        if "sel" in b and len(b["sel"]):
            j = len(b["sel"]) // 2
            q = b["sel"][j]
            Lb1, _, _ = plane_lumens(b["X"][q][None], frac, sp_mm)
            cols.append(dict(title=f"{b['name']} {b['s'][q]:.0f} mm", X=b["X"][q], t=b["Tg"][q], L=Lb1[0],
                             R={k: b["roi"][k][j] for k in b["roi"]}, st={k: b["status"][k][j] for k in b["status"]},
                             Qd=b["Q"], rel=b["reliable"], band=b["band"], Qm=b["Qmock"]))
    nc = len(cols)
    half = cfg["plane_half_size_mm"]
    ext = (-half, half, -half, half)
    vmax = float(np.nanpercentile(np.sqrt((V["patient"][peak][:, vessel] ** 2).sum(0)), 99))
    oo = np.arange(-half, half + 1e-9, pix)
    mxs = [np.max([np.sqrt(sum(sample(V["patient"][f_, cc], col["X"], sp_mm) ** 2 for cc in range(3))) for f_ in range(nt)], axis=0)
           for col in cols]
    for fr in fig_frames:
      fig, axs = plt.subplots(4, nc, figsize=(min(1.95 * nc, 16), 8.0), squeeze=False,
                              gridspec_kw=dict(height_ratios=[1, 1, 1, 0.8]))
      vmax = max(float(np.percentile(np.sqrt((V["patient"][fr][:, vessel] ** 2).sum(0)), 99)), 0.05)   # this frame's scale
      for c_, col in enumerate(cols):
        Xs = col["X"]
        mp_ = {k: np.sqrt(sum(sample(V[k][fr, cc], Xs, sp_mm) ** 2 for cc in range(3))) for k in ("patient", "mock")}
        vn = {k: sum(sample(V[k][fr, cc], Xs, sp_mm) * col["t"][cc] for cc in range(3)) for k in ("patient", "cfd")}
        mx = mxs[c_]
        for r_, (img, ti, cm, rk) in enumerate([(mp_["patient"], "patient", "jet", "patient"),
                                                (mp_["mock"], "mock MRI (CFD's ROI)", "jet", "cfd"),
                                                (mx, "patient, max over cycle", "magma", None)]):
            ax = axs[r_, c_]
            ax.imshow(img.T, origin="lower", extent=ext, cmap=cm, vmin=0, vmax=vmax * (1.2 if r_ == 2 else 1.0))
            ax.contour(oo, oo, col["L"].T.astype(float), levels=[0.5], colors="0.85" if r_ < 2 else "c", linewidths=0.7,
                       linestyles="--")
            if rk is not None and col["R"][rk].any():
                ax.contour(oo, oo, col["R"][rk].T.astype(float), levels=[0.5], colors="w", linewidths=1.1)
            ax.set_xticks([])
            ax.set_yticks([])
            sub = ti
            if rk is not None and col["st"][rk] != "ok":
                sub += f", ROI {col['st'][rk]}"
            ax.set_title(f"{col['title']}\n{sub}" if r_ == 0 else sub, fontsize=7,
                         color="#c0392b" if rk is not None and col["st"][rk] == "unreliable" else "k")
        ax = axs[3, c_]
        cen = np.argwhere(col["L"]).mean(0).round().astype(int) if col["L"].any() else (len(oo) // 2, len(oo) // 2)
        for k in ("patient", "cfd"):
            ax.plot(oo, vn[k][:, cen[1]], color=COL[k], lw=1.1, label=LAB[k])
        inside_ = np.flatnonzero(col["L"][:, cen[1]])
        if len(inside_):
            ax.axvspan(oo[inside_[0]], oo[inside_[-1]], color="0.92", lw=0)
        ax.axhline(0, color="0.6", lw=0.5)
        ax.set_xlabel("mm across", fontsize=7)
        ax.tick_params(labelsize=6.5)
        if c_ == 0:
            ax.set_ylabel("Through-plane\nvelocity (m/s)", fontsize=7)
      h_, l_ = axs[3, 0].get_legend_handles_labels()
      fig.legend(h_, l_, loc="lower right", ncol=2, frameon=False, fontsize=7.5)
      fig.suptitle(f"Planes across the vessel ({2 * half:.0f} mm square), frame {fr} (t = {t[fr]:.3f} s"
                   f"{', peak systole' if fr == peak else ''}); speed 0-{vmax:.2f} m/s, patient vs mock MRI (both with the "
                   f"scan's noise); white = ROI, dashed = CFD wall\nbottom: through-plane velocity across the centre, patient "
                   f"vs CFD (grey = CFD lumen)", fontsize=8.5, x=0.01, ha="left")
      fig.tight_layout(rect=(0, 0.03, 1, 0.95))
      snug_title(fig, axs[0])
      fig.savefig(os.path.join(D["xs"], f"cross_sections_frame{fr:02d}.png"), dpi=200, bbox_inches="tight", pad_inches=0.1)
      plt.close(fig)
    fig, axs = plt.subplots(1, nc, figsize=(min(2.2 * nc, 16), 2.9), squeeze=False)
    for c_, col in enumerate(cols):
        ax = axs[0, c_]
        ax.fill_between(t, col["Qd"]["cfd"] - col["band"], col["Qd"]["cfd"] + col["band"], color=CC, alpha=0.15, lw=0,
                        label="Noise band (±1.96 SD)")
        ax.plot(t, col["Qm"], color=CM, lw=0.9, label="Mock MRI (the CFD + the scan's noise)")
        for k in ("patient", "cfd"):
            ax.plot(t, col["Qd"][k], color=COL[k], lw=1.2, marker="o" if k == "patient" else None, ms=2.5, label=LAB[k],
                    ls="--" if k == "patient" and not col["rel"] else "-")
        ax.axhline(0, color="0.6", lw=0.6)
        ax.set_title(col["title"] + ("\n" if not col["rel"] else ""), fontsize=8, loc="left")
        if not col["rel"]:
            ax.text(0.0, 1.02, "patient data unreliable", transform=ax.transAxes, fontsize=6.5, color="#c0392b", va="bottom")
        ax.set_xlabel("t (s)")
    axs[0, 0].set_ylabel("Flow rate (cm³/s)")
    h_, l_ = axs[0, 0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.legend(h_, l_, loc="upper left", bbox_to_anchor=(axs[0, 0].get_position().x0, 0.995), ncol=4, frameon=False, fontsize=7.5)
    fig.savefig(os.path.join(D["flow"], "flow_waveforms_at_stations.png"), dpi=200)
    plt.close(fig)

    # =================================================================
    # 04 SLICES (optional)
    # =================================================================
    slice_rows = []
    orients = [] if str(cfg["slice_orientations"]).strip().lower() == "none" else str(cfg["slice_orientations"]).split()
    if orients:
        print("04 Slices ...")
        D["sl"] = os.path.join(out, "04_Slices")
        os.makedirs(D["sl"], exist_ok=True)
        axes = list(cfg["array_axes"])
        for w in orients:
            qa = axes.index(ORIENT[w])
            other = [a_ for a_ in range(3) if a_ != qa]
            txt = str(cfg["slice_indices"].get(w, "auto")).replace(",", " ").split()
            if txt == ["auto"]:
                count = vessel.sum(axis=tuple(other))
                wanted = [int(np.argmax(count)) + int(lo[qa])]
            else:
                wanted = [int(x) for x in txt]
            for n_full in wanted:
                n = n_full - int(lo[qa])
                if not (0 <= n < frac.shape[qa]):
                    print(f"   {w} {n_full}: outside the vessel box (no vessel there), skipped")
                    continue
                # the slice as a plane on a 0.5 mm grid in mm of the box
                ext_mm = [frac.shape[a_] * sp_mm[a_] for a_ in other]
                g0 = np.arange(0, ext_mm[0], pix)
                g1 = np.arange(0, ext_mm[1], pix)
                A_, B_ = np.meshgrid(g0, g1, indexing="ij")
                Xs = np.zeros(A_.shape + (3,))
                Xs[..., qa] = n * sp_mm[qa]
                Xs[..., other[0]] = A_
                Xs[..., other[1]] = B_
                tvec = np.zeros(3)
                tvec[qa] = 1.0
                Fs = sample(frac, Xs, sp_mm)
                lab, nl = ndi.label(Fs >= 0.5)
                sizes = np.bincount(lab.ravel())[1:] * pix * pix
                order = [int(i) + 1 for i in np.argsort(-sizes) if sizes[i] >= 20.0][:4]
                if not order:
                    print(f"   {w} {n_full}: no vessel on this slice, skipped")
                    continue
                spd = {k: plane_speed(V[k], Xs[None], sp_mm, sysf)[0] for k in V}
                Vsys = {k: np.stack([sample(V[k][sysf, c].mean(0), Xs, sp_mm) for c in range(3)], -1) for k in V}
                dloc = np.stack([ndi.gaussian_filter(Vsys["cfd"][..., c], 2) for c in range(3)], -1)
                dloc /= np.maximum(np.linalg.norm(dloc, axis=-1, keepdims=True), 1e-6)   # the CFD's local flow direction
                nr = len(order)
                regions = []
                for r_, lb_ in enumerate(order):
                    Lr = lab == lb_
                    Or = (lab > 0) & ~Lr
                    rr, stt, why, ser = {}, {}, {}, {}
                    for k in ("patient", "cfd", "mock"):
                        r0, s0, w0 = own_roi(spd[k], Lr, Or, pix, cfg)
                        if s0 != "rejected":
                            c_ = coherence((Vsys[k] * dloc).sum(-1), spd[k], r0)
                            if c_ < cfg["roi_min_coherence"]:
                                s0, w0 = "rejected", f"no coherent flow (coherence {c_:.2f}: noise)"
                        if s0 == "rejected":               # measured anyway, on the CFD lumen, and marked
                            r0, s0, w0 = fallback_roi(Lr, Or, pix, cfg), "unreliable", \
                                w0 + f"; measured on the CFD lumen + {cfg['roi_tight_mm']:g} mm"
                        rr[k], stt[k], why[k] = r0, s0, w0
                        ser[k] = roi_series(V[k], Xs[rr[k]], tvec, sp_mm, cfg, comps, pix)
                    # across or along: share of the CFD's mean velocity that crosses the slice at peak
                    ci = ser["cfd"]
                    across = float(abs(ci["through"][peak]) / ci["speed"][peak]) if ci["speed"][peak] > 0 else np.nan
                    is_across = across >= 0.7
                    cen = np.argwhere(Lr).mean(0) * pix
                    row = {"slice": f"{w} {ORIENT[w]}={n_full}", "vessel": r_ + 1, "centre_mm_on_slice": f"{cen[0]:.0f}/{cen[1]:.0f}",
                           "cut": "across" if is_across else "along (flow rate not meaningful)",
                           "across_%": 100 * across, "cfd_lumen_area_cm2": Lr.sum() * pix * pix / 100}
                    for k in ("patient", "cfd", "mock"):
                        row[f"{k}_roi"] = stt[k] + (f": {why[k]}" if why[k] else "")
                        row[f"{k}_roi_area_cm2"] = rr[k].sum() * pix * pix / 100
                        if k != "cfd":                     # speed: patient vs mock MRI
                            row[f"{k}_mean_speed_peak_m_s"] = ser[k]["speed"][peak]
                        if k != "mock":                    # signed velocities and flow: patient vs CFD
                            for c in comps:
                                row[f"{k}_mean_{c}_peak_m_s"] = ser[k][c][peak]
                            if is_across:
                                row[f"{k}_peak_flow_cm3_s"] = float(np.max(np.abs(ser[k]["flow"])))
                                row[f"{k}_net_volume_cm3"] = trapz(ser[k]["flow"], t)
                    row["mean_speed_peak_diff_%"] = 100 * (row["mock_mean_speed_peak_m_s"] / row["patient_mean_speed_peak_m_s"] - 1) \
                        if row["patient_mean_speed_peak_m_s"] else np.nan
                    if is_across:
                        row["peak_flow_diff_%"] = 100 * (row["cfd_peak_flow_cm3_s"] / row["patient_peak_flow_cm3_s"] - 1) \
                            if row["patient_peak_flow_cm3_s"] else np.nan
                        row["net_volume_diff_%"] = 100 * (row["cfd_net_volume_cm3"] / row["patient_net_volume_cm3"] - 1) \
                            if row["patient_net_volume_cm3"] else np.nan
                    slice_rows.append(row)
                    bb = np.argwhere(Lr)
                    pad = int(10 / pix)
                    crop = (max(bb[:, 0].min() - pad, 0), min(bb[:, 0].max() + pad, Lr.shape[0] - 1),
                            max(bb[:, 1].min() - pad, 0), min(bb[:, 1].max() + pad, Lr.shape[1] - 1))
                    regions.append(dict(L=Lr, rr=rr, stt=stt, why=why, ser=ser, across=is_across, crop=crop))
                for fr in fig_frames:                       # one figure per chosen frame
                    spd_f = {k: plane_speed(V[k], Xs[None], sp_mm, [fr])[0] for k in ("patient", "mock")}
                    fig, axs = plt.subplots(nr, 4, figsize=(12.0, 3.4 * nr), squeeze=False,
                                            gridspec_kw=dict(width_ratios=[1.5, 1.5, 1, 1]))
                    for r_, rg in enumerate(regions):
                        a0_, a1_, b0_, b1_ = rg["crop"]
                        ext_s = (g1[b0_], g1[b1_], g0[a1_], g0[a0_])
                        vm = max(float(np.percentile(spd_f["patient"][rg["L"]], 99)), float(np.percentile(spd_f["mock"][rg["L"]], 99)), 0.05)
                        for c_, k in enumerate(("patient", "mock")):
                            ax = axs[r_, c_]
                            ax.imshow(spd_f[k][a0_:a1_ + 1, b0_:b1_ + 1], cmap="jet", vmin=0, vmax=vm, extent=ext_s, aspect="equal")
                            ax.contour(g1[b0_:b1_ + 1], g0[a0_:a1_ + 1], rg["L"][a0_:a1_ + 1, b0_:b1_ + 1].astype(float), [0.5],
                                       colors="0.85", linewidths=0.7, linestyles="--")
                            if rg["rr"][k].any():
                                ax.contour(g1[b0_:b1_ + 1], g0[a0_:a1_ + 1], rg["rr"][k][a0_:a1_ + 1, b0_:b1_ + 1].astype(float),
                                           [0.5], colors="w", linewidths=1.1)
                            ax.set_xticks([])
                            ax.set_yticks([])
                            unr = rg["stt"][k] == "unreliable"
                            ax.set_title(f"{'Patient' if k == 'patient' else 'Mock MRI'}, speed 0-{vm:.2f} m/s" +
                                         (f", ROI {rg['stt'][k]}" if rg["stt"][k] != "ok" else ""), fontsize=7.5, loc="left",
                                         color="#c0392b" if unr else "k")
                            if c_ == 0:
                                ax.set_ylabel(f"vessel {r_ + 1}\n({'across' if rg['across'] else 'along'})", fontsize=8)
                        key, ylab = ("flow", "Flow rate (cm³/s)") if rg["across"] else ("through", "Mean through-slice\nvelocity (m/s)")
                        for c_, (kk, yl) in enumerate([("speed", "Mean velocity\nmagnitude (m/s)"), (key, ylab)]):
                            ax = axs[r_, 2 + c_]
                            for k in (("patient", "mock") if kk == "speed" else ("patient", "cfd")):
                                ax.plot(t, rg["ser"][k][kk], color=COL[k], lw=1.4, marker="o" if k == "patient" else None,
                                        ms=2.5, label=LAB[k], zorder=3,
                                        ls="--" if k == "patient" and rg["stt"]["patient"] == "unreliable" else "-")
                            thin = "cfd" if kk == "speed" else "mock"     # the third data set, as a thin line
                            ax.plot(t, rg["ser"][thin][kk], color=COL[thin], lw=0.8, alpha=0.9, zorder=2,
                                    label=("CFD (no noise)" if thin == "cfd" else "Mock MRI (CFD + noise)"))
                            ax.axvline(t[fr], color="0.6", lw=0.7, ls=":")
                            if kk != "speed":
                                ax.axhline(0, color="0.6", lw=0.5)
                            ax.set_ylabel(yl, fontsize=7.5)
                            ax.set_xlabel("t (s)", fontsize=7.5)
                        if rg["stt"]["patient"] == "unreliable":
                            axs[r_, 2].set_title("patient data unreliable: " + rg["why"]["patient"].split(";")[0][:48], fontsize=6.5,
                                                 loc="left", color="#c0392b")
                    for c_ in (2, 3):
                        axs[0, c_].legend(frameon=False, fontsize=6.3, loc="upper right")
                    fig.suptitle(f"{w.capitalize()} slice {ORIENT[w]} = {n_full}, frame {fr} (t = {t[fr]:.3f} s"
                                 f"{', peak systole' if fr == peak else ''})\n"
                                 f"Speed: patient vs mock MRI (both noisy; thin line = CFD without noise). Flow / through-slice "
                                 f"velocity: patient vs CFD (thin line = mock MRI).\n"
                                 f"Each data set on its own ROI (white, found at peak systole); dashed = CFD wall; dotted "
                                 f"line = this frame", x=0.01, ha="left", fontsize=8.5)
                    fig.tight_layout(rect=(0, 0, 1, 1 - 0.62 / fig.get_size_inches()[1]))
                    snug_title(fig, axs[0])
                    fig.savefig(os.path.join(D["sl"], f"slice_{w}_{ORIENT[w]}{n_full}_frame{fr:02d}.png"), dpi=180,
                                bbox_inches="tight", pad_inches=0.1)
                    plt.close(fig)
                print(f"   {w} {ORIENT[w]} = {n_full}: {nr} vessel(s)")
        if slice_rows:
            write_csv(os.path.join(D["sl"], "slices.csv"), slice_rows)

    # =================================================================
    # 05 VOXEL STATISTICS
    # =================================================================
    print("05 Voxel statistics ...")
    core = ndi.binary_erosion(vessel, iterations=cfg["erode_mask_voxels"]) if cfg["erode_mask_voxels"] else vessel
    pts_, lab_ = [], []
    for q, z in enumerate(cl["Z"]):
        pts_.append(z)
        lab_.append(next((nm_ for nm_, (a_, b_) in segs.items() if a_ <= s[q] <= b_ and not nm_.startswith("whole")),
                         seg_names[-1]))
    for b in branches:
        for q, z in enumerate(b["Z"]):
            if b["s"][q] > 10:
                pts_.append(z)
                lab_.append(b["name"])
    vox = np.argwhere(core)
    _, nn = cKDTree(np.array(pts_)).query(vox * sp_mm)
    vseg = np.array(lab_)[nn]
    frames = [k for k in (peak - 1, peak, peak + 1) if 0 <= k < nt]
    seg_list = [x for x in seg_names if not x.startswith("whole")] + [b["name"] for b in branches] + ["whole vessel"]
    reliable = {b["name"]: b.get("reliable", False) for b in branches}

    def stats_for(ref_k, cmp_k):
        rows = []
        for sname in seg_list:
            sel = vox if sname == "whole vessel" else vox[vseg == sname]   # whole vessel: every segment and branch
            if len(sel) < 10:
                continue
            A_ = V[ref_k][frames][:, :, sel[:, 0], sel[:, 1], sel[:, 2]]
            B_ = V[cmp_k][frames][:, :, sel[:, 0], sel[:, 1], sel[:, 2]]
            rows.append({"segment": sname, **voxel_stats(A_, B_, cfg),
                         "patient_data": "unreliable" if ref_k == "patient" and sname in reliable and not reliable[sname]
                         else "reliable"})
        return rows

    # Speed (always >= 0, raised by noise): patient vs mock MRI, both with the scan's noise.
    # Vector agreement (r of u, v, w; direction angle; spread of the speed differences): patient vs CFD, because a
    # second, independent noise in the mock MRI would only lower r and widen the angle. Next to it, the mock MRI vs
    # the CFD: what a CFD equal to the truth would score against data with this noise (the best possible).
    st_spd = {r["segment"]: r for r in stats_for("patient", "mock")}
    st_vec = {r["segment"]: r for r in stats_for("patient", "cfd")}
    st_best = {r["segment"]: r for r in stats_for("cfd", "mock")}
    seg_rows = []
    for sname, rs in st_spd.items():
        rv, rb = st_vec[sname], st_best.get(sname, {})
        seg_rows.append({
            "segment": sname, "voxels": rs["voxels"], "patient_data": rs["patient_data"],
            "speed_patient_m_s": rs["speed_ref_m_s"], "speed_mock_m_s": rs["speed_cmp_m_s"],
            "speed_ratio": rs["speed_ratio"], "mean_speed_diff_%": 100 * (rs["speed_ratio"] - 1),
            "speed_bias_m_s": rs["bias_m_s"], "speed_slope": rs["slope"],
            "r_uvw": rv["r_uvw"], "r_uvw_best_possible": rb.get("r_uvw", np.nan),
            "angle_deg": rv["angle_deg"], "angle_deg_best_possible": rb.get("angle_deg", np.nan),
            "loa_1.96sd_m_s": rv["loa_1.96sd_m_s"], "loa_1.96sd_best_possible_m_s": rb.get("loa_1.96sd_m_s", np.nan)})
    write_csv(os.path.join(D["vox"], "voxel_stats.csv"), seg_rows)
    fig, (ax, axr) = plt.subplots(1, 2, figsize=(10.5, 3.9), gridspec_kw=dict(width_ratios=[1.35, 1]))
    xs_, labs_ = [], []
    rel_v = [abs(r["mean_speed_diff_%"]) for r in seg_rows if r["patient_data"] == "reliable"] or [50]
    cap_v = max(60.0, 1.6 * max(rel_v))                     # bars beyond this are drawn to it, with their true value
    for q, r in enumerate(seg_rows):
        x_ = q + (0.6 if r["segment"] == "whole vessel" else 0)
        xs_.append(x_)
        labs_.append(seg_short.get(r["segment"], r["segment"]))
        v = r["mean_speed_diff_%"]
        col_ = "0.6" if r["segment"] == "whole vessel" else (CC if v >= 0 else "#c0392b")
        unr = r["patient_data"] != "reliable"
        vb = float(np.clip(v, -cap_v, cap_v))
        ax.bar(x_, vb, 0.6, color="white" if unr else col_, edgecolor=col_, hatch="////" if unr else None, lw=0.8)
        if vb != v:                                           # off the scale: mark the cut
            ax.plot([x_ - 0.3, x_ + 0.3], [vb * 0.97, vb * 0.97], color="white", lw=3)
        ax.text(x_, vb + (2 if v >= 0 else -2), f"{v:+.0f}%" + (" (off scale)" if vb != v else "") +
                ("\npatient data\nunreliable" if unr else ""), ha="center", va="bottom" if v >= 0 else "top",
                fontsize=7 if not unr else 6.3, color="k" if not unr else "#c0392b")
    ax.axhline(0, color="0.3", lw=0.8)
    ax.set_xticks(xs_, labs_, rotation=20, ha="right")
    ax.set_ylabel("Mean speed, mock MRI vs patient (%)")
    yl = ax.get_ylim()
    ax.set_ylim(min(yl[0], -10) * 1.25, max(yl[1], 10) * 1.3)
    ax.set_title("Mean speed: patient vs mock MRI (both noisy); + = mock MRI faster", loc="left", fontsize=8.5)
    ax.text(0.99, 0.02, "whole vessel: faster and slower segments can cancel", transform=ax.transAxes, ha="right",
            fontsize=6.5, color="0.4")
    # right: vector agreement, patient vs CFD, with the best possible score for this noise
    for q, r in enumerate(seg_rows):
        x_ = xs_[q]
        unr = r["patient_data"] != "reliable"
        col_ = "0.6" if r["segment"] == "whole vessel" else CC
        axr.bar(x_, r["r_uvw"], 0.6, color="white" if unr else col_, edgecolor=col_, hatch="////" if unr else None, lw=0.8,
                label="Patient vs CFD" if q == 0 else None)
        axr.plot([x_ - 0.36, x_ + 0.36], [r["r_uvw_best_possible"]] * 2, color=CM, lw=2,
                 label="Best possible with this noise (mock MRI vs CFD)" if q == 0 else None)
        axr.text(x_, max(r["r_uvw"], 0) + 0.02, f"{r['r_uvw']:.2f}", ha="center", va="bottom", fontsize=6.5,
                 color="#c0392b" if unr else "k")
    axr.set_xticks(xs_, labs_, rotation=20, ha="right")
    axr.set_ylim(min(0, min(r["r_uvw"] for r in seg_rows) - 0.05), 1.22)
    axr.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    axr.set_ylabel("r of u, v, w voxel by voxel")
    axr.set_title("Velocity vectors: patient vs CFD (hatched: patient data unreliable)", loc="left", fontsize=8.5)
    axr.legend(frameon=False, fontsize=6.5, loc="upper left", ncol=2)
    fig.suptitle(f"Voxel by voxel around peak systole (frames {frames[0]}-{frames[-1]})", x=0.01, ha="left", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(os.path.join(D["vox"], "speed_difference.png"), dpi=200)
    plt.close(fig)

    # =================================================================
    # 06 CAPS (optional)
    # =================================================================
    cap_rows = []
    if cfg["cap_files"]:
        print("06 Caps ...")
        D["cap"] = os.path.join(out, "06_Caps")
        os.makedirs(D["cap"], exist_ok=True)
        if o_img is None:
            notes.append("Caps skipped: the files hold no 'image_origin' and no SimVascular image was given.")
        else:
            cap_Q, cap_wave = [], []
            for cap in cfg["cap_files"]:
                cname = os.path.splitext(os.path.basename(cap))[0]
                Pw, tris, _, stored = read_cap(cap)
                Pw = Pw * UNIT_TO_CM[cfg["cap_unit"]]
                nrm, areas, _ = triangle_geometry(Pw, tris, stored)
                n_w = (nrm * areas[:, None]).sum(0)
                n_w /= np.linalg.norm(n_w)
                cb = world_to_box(Pw.mean(0), T_img, o_img, lo, sp_mm, cfg["array_axes"])[0]
                tip = world_to_box(Pw.mean(0) + 0.1 * n_w, T_img, o_img, lo, sp_mm, cfg["array_axes"])[0]
                nb_ = (tip - cb) / np.linalg.norm(tip - cb)
                r_cap = float(np.linalg.norm(world_to_box(Pw, T_img, o_img, lo, sp_mm, cfg["array_axes"]) - cb, axis=1).max())
                d_ = cfg["cap_offset_mm"]
                fin = [float(sample(frac, (cb + sg_ * d_ * nb_)[None], sp_mm)[0]) for sg_ in (-1, 1)]
                # into the model: against the outward cap normal (unless the CFD fluid lies on the other side)
                tin = -nb_ if fin[0] >= 0.5 or max(fin) < 0.5 else nb_
                into = -1.0 if np.dot(tin, nb_) < 0 else 1.0         # Part 2 flow (positive = out) -> flow into the model
                row = {"cap": cname, "cap_area_cm2": float(areas.sum())}
                Qc, Qout = {}, {}
                # patient: on the cap itself, exactly as Part 2 (the same waveform as Part 2 gives for this cap)
                Qout["patient"], inside_ = cap_flow_like_part2(V["patient"], Pw, tris, nrm, areas, T_img, o_img, lo,
                                                               cfg["array_axes"])
                if not inside_:
                    notes.append(f"Cap {cname}: part of the cap lies outside the vessel box read from the files; the nearest "
                                 "voxels are used there. Raise 'crop_margin_voxels' to read a larger box.")
                Qc["patient"] = into * Qout["patient"]
                # CFD: on the cap's plane moved cap_offset_mm into the model, on its own ROI (lumen + edge). On the cap
                # itself the CFD would read low: beyond the model's own inlet / outlet the voxels hold no flow.
                # Mock MRI on the same ROI: the noise band. Patient there: only the reliability note.
                st_, why_, band_c = "ok", "", np.nan
                if max(fin) >= 0.5:
                    Xc, oc = grid_on_plane(cb + d_ * tin, tin, r_cap * 1.5 + cfg["roi_window_mm"] / 2 + 2, pix)
                    Lc, Oc, _ = plane_lumens(Xc[None], frac, sp_mm)
                    spd, vns = plane_speed(V["patient"], Xc[None], sp_mm, sysf, tin[None])
                    rp_, st_, why_ = checked_roi(spd[0], vns[0], Lc[0], Oc[0], pix, cfg, False, Xc, sp_mm, frac.shape)
                    # the patient a second way: on the same plane and own ROI as the planes along the vessel (01_Flow)
                    Qc["patient_plane"] = roi_series(V["patient"], Xc[rp_], tin, sp_mm, cfg, comps, pix)["flow"]
                    spd, vns = plane_speed(V["cfd"], Xc[None], sp_mm, sysf, tin[None])
                    r_, _, _ = checked_roi(spd[0], vns[0], Lc[0], Oc[0], pix, cfg, False, Xc, sp_mm, frac.shape)
                    Qc["cfd"] = roi_series(V["cfd"], Xc[r_], tin, sp_mm, cfg, comps, pix)["flow"]
                    Qc["mock"] = roi_series(V["mock"], Xc[r_], tin, sp_mm, cfg, comps, pix)["flow"]
                    band_c = 1.96 * float(np.std(Qc["mock"] - Qc["cfd"]))
                else:                                  # no CFD fluid next to the cap: the cap triangles 5 mm inside
                    Pw_in = Pw + into * n_w * cfg["cap_offset_mm"] / 10.0
                    Qc["cfd"] = into * cap_flow_like_part2(V["cfd"], Pw_in, tris, nrm, areas, T_img, o_img, lo, cfg["array_axes"])[0]
                    notes.append(f"Cap {cname}: no CFD fluid {d_:g} mm from it on either side; the CFD is measured on the cap "
                                 "moved into the model.")
                for k in ("cfd", "mock", "patient_plane"):
                    if k in Qc:
                        Qout[k] = into * Qc[k]
                row["patient_roi"] = "unreliable" + (f": {why_}" if why_ else "") if st_ == "unreliable" else "reliable"
                for k in ("patient", "patient_plane", "cfd"):
                    if k not in Qc:
                        row[f"net_volume_into_model_{k}_cm3"] = row[f"peak_flow_{k}_cm3_s"] = np.nan
                        continue
                    row[f"net_volume_into_model_{k}_cm3"] = trapz(Qc[k], t)
                    row[f"peak_flow_{k}_cm3_s"] = float(Qc[k][np.argmax(np.abs(Qc[k]))])
                row["noise_band_cm3_s"] = band_c
                cap_wave.append((cname, Qout))
                e_ = waveform_errors(Qc["patient"][None], Qc["cfd"][None], t, flow=True)
                row.update({"nRMSE_%": e_["nrmse"][0], "nRMSE_systole_%": e_["nrmse_sys"][0], "peak_error_%": e_["peak"][0],
                            "net_volume_error_%": e_["net"][0], "r": e_["r"][0]})
                cap_rows.append(row)
                Qc["band"] = band_c
                cap_Q.append((cname, Qc, row["patient_roi"].startswith("unreliable")))
            if cap_rows:
                tot = {k: sum(r[f"net_volume_into_model_{k}_cm3"] for r in cap_rows
                              if np.isfinite(r[f"net_volume_into_model_{k}_cm3"]) and r[f"net_volume_into_model_{k}_cm3"] > 0)
                       for k in ("patient", "cfd")}
                for r in cap_rows:
                    for k in ("patient", "cfd"):
                        v = r[f"net_volume_into_model_{k}_cm3"]
                        r[f"share_of_inflow_{k}_%"] = 100 * abs(v) / tot[k] if tot[k] and np.isfinite(v) and v < 0 else np.nan
                write_csv(os.path.join(D["cap"], "caps.csv"), cap_rows)
                wrows = []
                for f_ in range(len(t)):
                    w_ = {"time_s": t[f_]}
                    for cname, Qout in cap_wave:
                        for k in Qout:
                            w_[f"{cname}_{k}_cm3_s"] = Qout[k][f_]
                    wrows.append(w_)
                write_csv(os.path.join(D["cap"], "caps_flow_waveforms_part2_sign.csv"), wrows)
                fw_ = min(max(2.6 * len(cap_Q), 4.6), 16)
                fig, axs = plt.subplots(1, len(cap_Q), figsize=(fw_, 3.3 if fw_ >= 8 else 3.9), squeeze=False)
                for c_, (cname, Qc, unr) in enumerate(cap_Q):
                    ax = axs[0, c_]
                    if np.isfinite(Qc["band"]):
                        ax.fill_between(t, Qc["cfd"] - Qc["band"], Qc["cfd"] + Qc["band"], color=CC, alpha=0.15, lw=0,
                                        label="Noise band (±1.96 SD)")
                    if "mock" in Qc:
                        ax.plot(t, Qc["mock"], color=CM, lw=0.9, label="Mock MRI (the CFD + the scan's noise)")
                    ax.plot(t, Qc["patient"], color=COL["patient"], lw=1.2, marker="o", ms=2.5,
                            label="Patient waveform on cap", ls="--" if unr else "-")
                    ax.plot(t, Qc["cfd"], color=COL["cfd"], lw=1.2, label=LAB["cfd"])
                    ax.axhline(0, color="0.6", lw=0.6)
                    ax.set_title(cname + ("\n" if unr else ""), fontsize=8, loc="left")
                    if unr:
                        ax.text(0.0, 1.02, "patient data unreliable", transform=ax.transAxes, fontsize=6.5, color="#c0392b",
                                va="bottom")
                    ax.set_xlabel("t (s)")
                axs[0, 0].set_ylabel("Flow into the model (cm³/s)")
                h_, l_ = [], []
                for ax in axs[0]:
                    for hh, ll in zip(*ax.get_legend_handles_labels()):
                        if ll not in l_:
                            h_.append(hh); l_.append(ll)
                fig.tight_layout(rect=(0, 0, 1, 0.78 if fw_ < 8 else 0.84))
                fig.legend(h_, l_, loc="upper left", bbox_to_anchor=(axs[0, 0].get_position().x0, 0.995),
                           ncol=3 if fw_ >= 8 else 1, frameon=False, fontsize=7.5)
                fig.savefig(os.path.join(D["cap"], "caps_flow.png"), dpi=200)
                plt.close(fig)

    # =================================================================
    # 07 CHECKS
    # =================================================================
    print("07 Checks ...")
    qc_rows = []
    for q in range(len(s)):
        qc_rows.append({"s_mm": s[q], "cfd_lumen_area_cm2": area_l[q], "cfd_reference_net_volume_cm3": nref[q],
                        "patient_roi": status["patient"][q], "patient_roi_area_cm2": area_r["patient"][q],
                        "patient_reason": reason["patient"][q], "cfd_roi_area_cm2": area_r["cfd"][q],
                        "mock_roi": status["mock"][q], "mock_roi_area_cm2": area_r["mock"][q], "mock_reason": reason["mock"][q],
                        "noise_band_cm3_s": band[q]})
    write_csv(os.path.join(D["chk"], "roi_quality.csv"), qc_rows)
    if bp_rows:
        write_csv(os.path.join(D["chk"], "branch_planes.csv"), bp_rows)
    din = ndi.distance_transform_edt(vessel, sampling=sp_mm)
    dout = ndi.distance_transform_edt(~vessel, sampling=sp_mm)
    sd = np.where(vessel, din, -dout)
    r0, r1 = cfg["noise_ring_voxels"]
    ring = ndi.binary_dilation(vessel, iterations=r1) & ~ndi.binary_dilation(vessel, iterations=r0)
    imit = {}
    for k in V:
        tsd = V[k][:, :, ring].std(0)
        imit[k] = {"noise_median_m_s": float(np.median(tsd)), "noise_p90_m_s": float(np.percentile(tsd, 90))}
    last = [x for x in seg_names if not x.startswith("whole")][-1] if tk else seg_names[-1]
    a_, b_ = segs[last]
    cand_ = np.argwhere(np.abs(sd) < 12)
    near_ix = cKDTree(cl["Z"]).query(cand_ * sp_mm)[1]
    near_mask = np.zeros(vessel.shape, bool)
    keep_ = (s[near_ix] >= a_) & (s[near_ix] <= b_)
    near_mask[tuple(cand_[keep_].T)] = True
    bins = np.arange(-8, 10.5, 1.0)
    xc = bins[:-1] + 0.5
    prof = {}
    for k in V:
        sp_ = np.sqrt((V[k][frames] ** 2).sum(1)).mean(0)
        prof[k] = np.array([sp_[near_mask & (sd >= p) & (sd < q)].mean() if (near_mask & (sd >= p) & (sd < q)).any()
                            else np.nan for p, q in zip(bins[:-1], bins[1:])])
        y = prof[k]
        ok_ = np.isfinite(y)
        core_v, bg = np.nanmean(y[xc > 6]), np.nanmean(y[xc < -5])
        yn = (y[ok_] - bg) / (core_v - bg) if core_v > bg else np.full(ok_.sum(), np.nan)
        xi = np.linspace(xc[ok_].min(), xc[ok_].max(), 2000)
        yi = np.interp(xi, xc[ok_], yn)
        imit[k]["edge_width_20_80_mm"] = float(xi[np.argmax(yi > 0.8)] - xi[np.argmax(yi > 0.2)]) if np.isfinite(yi).all() else np.nan
    okq = ~endp
    # 2. the method: the mock MRI's own ROIs (found on noisy data, like the patient's) must give back the CFD's flow
    net_m = np.array([trapz(q, t) for q in Q["mock"]])
    net_c = np.array([trapz(q, t) for q in Q["cfd"]])
    imit["method_mock_roi_vs_cfd_net_%"] = float(np.median((100 * (net_m - nref) / np.abs(nref))[okq]))
    imit["method_mock_roi_vs_cfd_peak_%"] = float(np.median((100 * (Q["mock"][:, peak] - Qref[:, peak]) / np.abs(Qref[:, peak]))[okq]))
    imit["cfd_roi_vs_cfd_reference_net_%"] = float(np.median((100 * (net_c - nref) / np.abs(nref))[okq]))
    # 3. the noise band
    imit["noise_band_flow_cm3_s_median"] = float(np.median(band[okq]))
    imit["noise_band_peak_%_median"] = float(np.median((100 * band / np.maximum(np.abs(Q["patient"][:, peak]), 1e-9))[okq]))
    imit["noise_band_net_cm3_median"] = float(np.median(band_net[okq]))
    # 1. speed: how much the noise raises the speed inside the vessel (mock MRI vs CFD, same voxels)
    imit_rows = list(st_best.values())              # the same table as the best-possible columns in 05
    write_csv(os.path.join(D["chk"], "mock_vs_cfd_voxel_stats.csv"), imit_rows)
    # 4. scanner effects: VENC and blur
    cfd_max = float(np.nanpercentile(np.sqrt((V["cfd"][:, :, vessel] ** 2).sum(1)), 99.9))
    imit["cfd_speed_p99_9_m_s"] = cfd_max
    imit["venc_m_s"] = venc
    with open(os.path.join(D["chk"], "mock_mri_checks.json"), "w") as fh:
        json.dump(imit, fh, indent=2)
    fig, ax = plt.subplots(figsize=(5.0, 3.2))
    for k in ("patient", "mock", "cfd"):
        ax.plot(xc, prof[k], color=COL[k], marker="o", ms=3, lw=1.2, ls="--" if k == "cfd" else "-",
                label=f"{LAB[k]}: edge {imit[k]['edge_width_20_80_mm']:.1f} mm")
    ax.axvline(0, color="0.6", lw=0.8)
    ax.set_xlabel("Distance from the CFD wall (mm, + inside)")
    ax.set_ylabel("Speed around peak (m/s)")
    ax.set_title(f"Vessel edge, {seg_short.get(last, last)} segment", loc="left", fontsize=9)
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(D["chk"], "edge_profile.png"), dpi=200)
    plt.close(fig)

    # =================================================================
    # SUMMARY
    # =================================================================
    print("Writing SUMMARY.md ...")
    for r in flow_rows:
        r["planes_txt"] = f"{r['patient_planes_ok']} / {r['patient_planes_limited']} / {r['patient_planes_unreliable']}"
    for r in cap_rows:
        r["patient_roi_short"] = r["patient_roi"].split(":")[0]
    for r in slice_rows:
        r["areas"] = f"{r['patient_roi_area_cm2']:.2f} / {r['cfd_roi_area_cm2']:.2f}"
        r["spd"] = (f"{r['patient_mean_speed_peak_m_s']:.2f} / {r['mock_mean_speed_peak_m_s']:.2f}"
                    if np.isfinite(r["patient_mean_speed_peak_m_s"]) else f"— / {r['mock_mean_speed_peak_m_s']:.2f}")
        r["patient_roi_short"] = r["patient_roi"].split(":")[0]
    nok, nlim, nunr = int((status["patient"] == "ok").sum()), int(lim.sum()), int(unrel.sum())
    L = ["# CFD vs patient 4D flow MRI: complete comparison", "",
         f"- Patient: `{paths['patient']}`", f"- CFD (on the patient grid): `{paths['cfd']}`",
         f"- Mock MRI (the CFD with the scan's noise): `{paths['mock']}`",
         f"- Period {T} s, {nt} frames (t_k = k·T/(N−1)); patient peak systole: frame {peak} (t = {t[peak]:.3f} s)",
         f"- Voxel {np.round(sp_mm, 4).tolist()} mm along {list(cfg['array_axes'])}",
         f"- {vname.capitalize()} centreline {s[-1]:.0f} mm ({cl['method'].replace('_', '-')}), planes every {cfg['plane_step_mm']} mm; "
         "branches (where the CFD's flow leaves the vessel): " + (", ".join(
             f"{b['name']} at {b['takeoff_mm']:.0f} mm ({b['leave_mm'][0]:.0f}-{b['leave_mm'][1]:.0f} mm; centrelines "
             f"meet at {b.get('takeoff_geometric_mm', b['takeoff_mm']):.0f} mm)" for b in branches) or "none") +
         ". Segments are cut there.",
         f"- Patient ROIs on the {len(s)} planes, all measured: {nok} ok, {nlim} limited (flow outside the vessel nearby), "
         f"{nunr} unreliable (measured on the CFD lumen); {int(endp.sum())} plane(s) cut by the model's inlet / outlet "
         "(CFD flow incomplete there)",
         f"- Run time {time.time() - t_start:.0f} s", ""]
    if notes:
        L += ["**Notes:** " + " ".join(notes), ""]
    # ---- key numbers ----
    wf = next((r for r in flow_rows if r["segment"].startswith("whole")), None)
    wv = {r["quantity"]: r for r in vel_rows if r["segment"].startswith("whole")}
    wx = next((r for r in seg_rows if r["segment"] == "whole vessel"), None)
    K = ["## Key numbers (whole vessel)", ""]
    if wf:
        K.append(f"- **Flow rate** (CFD): nRMSE {wf['nRMSE_%']:.1f}% over the cycle, {wf['nRMSE_systole_%']:.1f}% in systole; "
                 f"abs. peak error {wf['abs_peak_error_%']:.0f}%; r {wf['r']:.2f}; peak systolic flow {wf['peak_patient']:.0f} (patient) "
                 f"vs {wf['peak_cfd']:.0f} cm³/s (CFD), mean over the planes")
    for q_, nm_ in (("axial velocity (along the vessel)", "Axial velocity (CFD)"), ("velocity magnitude", "Velocity magnitude (mock MRI)")):
        if q_ in wv:
            K.append(f"- **{nm_}** along the centrelines: nRMSE {wv[q_]['nRMSE_%']:.1f}% over the cycle, "
                     f"{wv[q_]['nRMSE_systole_%']:.1f}% in systole; abs. peak error {wv[q_]['abs_peak_error_%']:.0f}%; r {wv[q_]['r']:.2f}")
    if wx:
        K.append(f"- **Voxel by voxel** at peak systole: mean speed {wx['speed_patient_m_s']:.3f} (patient) vs "
                 f"{wx['speed_mock_m_s']:.3f} m/s (mock MRI); patient vs CFD: r of u, v, w {wx['r_uvw']:.2f} "
                 f"(best possible with this noise {wx['r_uvw_best_possible']:.2f}), direction angle {wx['angle_deg']:.0f}° "
                 f"(best possible {wx['angle_deg_best_possible']:.0f}°)")
    segs_only = [r for r in flow_rows if not r["segment"].startswith("whole")]
    if segs_only:
        K.append("- **Net volume per cycle**, patient vs CFD: " + "; ".join(
            f"{r['segment'].split(' (')[0]} {r['net_volume_patient_cm3']:.1f} vs {r['net_volume_cfd_cm3']:.1f} cm³" for r in segs_only))
    if pwv is not None:
        K.append(f"- **Pulse wave velocity** (patient): {pwv['value']:.1f} m/s")
    for r in cap_rows:
        if str(r.get("patient_roi", "")).startswith("unreliable"):
            K.append(f"- **Cap {r['cap']}**: net volume into the model {r['net_volume_into_model_patient_cm3']:.1f} (patient) vs "
                     f"{r['net_volume_into_model_cfd_cm3']:.1f} cm³ (CFD), peak {r['peak_flow_patient_cm3_s']:.1f} vs "
                     f"{r['peak_flow_cfd_cm3_s']:.1f} cm³/s; *patient data unreliable here (no coherent flow): no errors given "
                     f"(they are in caps.csv)*")
        elif np.isfinite(r.get("nRMSE_%", np.nan)):
            K.append(f"- **Cap {r['cap']}**: net volume into the model {r['net_volume_into_model_patient_cm3']:.1f} (patient) vs "
                     f"{r['net_volume_into_model_cfd_cm3']:.1f} cm³ (CFD), peak {r['peak_flow_patient_cm3_s']:.1f} vs "
                     f"{r['peak_flow_cfd_cm3_s']:.1f} cm³/s, nRMSE {r['nRMSE_%']:.1f}% ({r['nRMSE_systole_%']:.1f}% in systole), "
                     f"r {r['r']:.2f}" + ("; *patient data unreliable here (no coherent flow), so these errors are not a CFD error*"
                                          if str(r.get("patient_roi", "")).startswith("unreliable") else ""))
    K.append(f"- **Noise band** (one noisy measurement, from the mock MRI): ±{imit['noise_band_flow_cm3_s_median']:.1f} cm³/s "
             f"per frame (±{imit['noise_band_peak_%_median']:.1f}% of the patient's peak), ±{imit['noise_band_net_cm3_median']:.1f} cm³ "
             "on the net volume (medians over the planes): smaller patient-CFD differences cannot be told from noise")
    K += ["", "nRMSE = RMSE / range of the patient waveform; over the cycle, or in systole only (frames where the patient "
          "waveform exceeds 20% of its peak: diastole, where both are near zero, no longer dilutes it). Whole vessel = mean "
          "over every plane (flow) or centreline point (velocity); the tables below give each segment.", ""]
    L += K
    L += ["## Which CFD file each comparison uses", "",
          "- **CFD** (`CFD_on_MRI_grid.h5`): the simulation on the patient's grid (same voxels, frames, layout, units and "
          "partial volume at the wall), nothing random added. Used for every **flow** and **signed velocity**: flow rates, "
          "waveforms, net volumes, branches, caps, pulse wave, u / v / w, axial velocity, through-plane profiles, and the "
          "voxel-by-voxel agreement of the velocity vectors (r, direction angle). Random noise would only add a ± error "
          "to these.",
          "- **Mock MRI** (`CFD_MRI_like.h5`): the CFD plus the scan's noise (measured from the patient) and phase wrapping "
          "at VENC. Used where noise changes the result systematically and for the checks:",
          "  1. **Speed** (velocity magnitude, mean speed voxel by voxel, speed images): speed is always ≥ 0, so noise "
          "raises it, in the patient too; only a noisy CFD is compared fairly. Also the **best possible** voxel-by-voxel "
          "score (mock MRI vs CFD): what a CFD equal to the truth would score against data with this noise.",
          "  2. **Checking the method**: the ROIs are found on noisy data; on the mock MRI, where the true flow is known, they "
          "must give it back.",
          "  3. **The noise band**: how much one noisy measurement scatters (mock MRI vs CFD on the same ROI). Patient-CFD "
          "differences inside it cannot be told from noise.",
          "  4. **Scanner effects**: VENC (aliasing) and blur, compared with the patient.", ""]
    L += ["## How to read the numbers", "",
          "- Each data set is measured on its **own ROI** (same rule for all). Every plane is measured and counted: where "
          "no reliable ROI is found, the plane is measured on the CFD lumen + 1 mm and marked **unreliable** (red × in the "
          "figures; every plane and its reason in 07_Checks/roi_quality.csv).",
          "- **nRMSE**: RMSE between the two waveforms over the cycle, in % of the range of the patient waveform. **Peak "
          "error**: (CFD − patient) / patient at the peak. **r**: correlation of the shapes (1 = same shape, ignores size).",
          "- **Net volume** per cycle: mass conservation holds for net volumes (Q_in = ΣQ_out + dV/dt; a rigid-wall CFD has "
          "dV/dt = 0, the patient's aorta stores blood in systole).",
          "- **Velocity magnitude** = √(u²+v²+w²) (always ≥ 0, includes swirl); **axial velocity** = the part along the "
          "vessel that carries the flow (negative = backflow).", ""]
    L += [f"## 1. Flow along the {vname} (01_Flow), patient vs CFD", "",
          md_table(flow_rows, [("Segment", "segment"), ("nRMSE %", "nRMSE_%"), ("nRMSE systole %", "nRMSE_systole_%"),
                               ("Peak patient", "peak_patient"), ("Peak CFD", "peak_cfd"), ("Peak error %", "peak_error_%"),
                               ("Abs. peak error %", "abs_peak_error_%"), ("Noise band ±% of peak", "noise_band_peak_%"),
                               ("Net patient cm³", "net_volume_patient_cm3"), ("Net CFD cm³", "net_volume_cfd_cm3"),
                               ("Net error %", "net_volume_error_%"), ("Noise band net ± cm³", "noise_band_net_cm3"), ("r", "r"),
                               ("Patient planes ok / limited / unreliable", "planes_txt")],
                   ["{}", "{:.1f}", "{:.1f}", "{:.0f}", "{:.0f}", "{:+.1f}", "{:.1f}", "{:.1f}", "{:.1f}", "{:.1f}", "{:+.1f}",
                    "{:.1f}", "{:.2f}", "{}"]),
          "Peaks in cm³/s (means over all planes of each segment). The signed peak error of a long stretch can cancel "
          "(CFD faster in one part, slower in another); the absolute peak error cannot. Noise band: ±1.96 SD of one noisy "
          "measurement (mock MRI vs CFD on the same ROI); errors smaller than it cannot be told from noise." +
          (f" The {int(endp.sum())} plane(s) cut by the model's inlet / outlet are included; there the CFD flow is incomplete."
           if endp.any() else ""), ""]
    cmp_rows = [r for r in flow_rows if not r["segment"].startswith("whole")]
    if tk and s[-1] - tk[-1] > 60:                                # the first 50 mm after the last branch
        a_, b_ = tk[-1], tk[-1] + 50
        m_ = (s >= a_) & (s <= b_)
        cmp_rows.append({"segment": f"{sn[2]}, first 50 mm ({a_:.0f}-{b_:.0f} mm)", "nRMSE_%": float(np.mean(ef["nrmse"][m_])),
                         "nRMSE_systole_%": float(np.nanmean(ef["nrmse_sys"][m_])),
                         "abs_peak_error_%": float(np.mean(np.abs(ef["peak"][m_])))})
    cmp_rows += [r for r in flow_rows if r["segment"].startswith("whole")]
    L += ["### Flow error over the whole cycle and in systole", "",
          md_table(cmp_rows, [("Segment", "segment"), ("nRMSE, whole cycle", "nRMSE_%"), ("nRMSE, systole only", "nRMSE_systole_%"),
                              ("Peak flow error (absolute)", "abs_peak_error_%")], ["{}", "{:.1f}%", "{:.1f}%", "{:.0f}%"]),
          "Over the whole cycle the many diastolic frames, where both waveforms are near zero and agree, lower the nRMSE; "
          "systole only = the frames where the patient flow exceeds 20% of its peak at that plane (same normalisation).", ""]
    if br_rows:
        def brtxt(r):
            return (f"| {r['branch']} | {r['takeoff_mm']:.0f} | {r['net_volume_patient_cm3']:.1f} | {r['peak_flow_patient_cm3_s']:.0f} | "
                    f"{r['net_volume_cfd_cm3']:.1f} | {r['peak_flow_cfd_cm3_s']:.0f} | ±{r['noise_band_cm3_s']:.1f} | {r['patient_data']} |")
        L += ["### Branches", "", "| Branch | Take-off mm | Net patient cm³ | Peak patient cm³/s | Net CFD cm³ | Peak CFD cm³/s | "
              "Noise band cm³/s | Patient data |", "|---|---|---|---|---|---|---|---|"] + [brtxt(r) for r in br_rows] + \
             ["", "Median over the planes that cut the whole branch (07_Checks/branch_planes.csv).", ""]
    if pwv is not None:
        L += [f"**Pulse wave**: patient PWV ≈ {pwv['value']:.1f} m/s (r = {pwv['r']:.2f}, fitted {pwv['s0']:.0f}-{pwv['s1']:.0f} mm); "
              "a rigid-wall CFD has no wave travel.", ""]
    L += [f"## 2. Velocity along each data set's own centreline (02_Velocity)", "",
          ("Both data sets on the model centreline (their own centrelines were not usable, see Notes)." if bad else
           f"Distance between the patient's and the model's centreline: median {cl_dist[0]:.1f} mm, 90th percentile {cl_dist[1]:.1f} mm."), "",
          md_table(vel_rows, [("Quantity", "quantity"), ("Compared with", "compared_with"), ("Segment", "segment"),
                              ("nRMSE %", "nRMSE_%"), ("nRMSE systole %", "nRMSE_systole_%"), ("Peak error %", "peak_error_%"),
                              ("Abs. peak error %", "abs_peak_error_%"), ("r", "r")],
                   ["{}", "{}", "{}", "{:.1f}", "{:.1f}", "{:+.1f}", "{:.1f}", "{:.2f}"]),
          "u, v, w: a % is only meaningful where that component carries the flow (a component near zero inflates it). "
          "Velocity magnitude vs the mock MRI, because noise raises it in the patient too.", ""]
    if slice_rows:
        L += ["## Slices (04_Slices)", "",
              md_table(slice_rows, [("Slice", "slice"), ("Vessel", "vessel"), ("Cut", "cut"), ("Patient ROI", "patient_roi_short"),
                                    ("Area patient / CFD cm²", "areas"), ("Mean speed patient / mock MRI m/s", "spd"),
                                    ("Speed diff % (mock MRI)", "mean_speed_peak_diff_%"), ("Peak flow diff % (CFD)", "peak_flow_diff_%"),
                                    ("Net volume diff % (CFD)", "net_volume_diff_%")],
                       ["{}", "{}", "{}", "{}", "{}", "{}", "{:+.1f}", "{:+.1f}", "{:+.1f}"]),
              "At peak systole; flow only where the slice cuts the vessel across.", ""]
    L += ["## 3. Voxel by voxel around peak systole (05_Voxel_statistics)", "",
          "**Speed**: patient vs mock MRI. Speed is never negative, so noise raises it; the mock MRI carries the same noise "
          "as the patient, so both are raised alike.", "",
          md_table(seg_rows,
                   [("Segment", "segment"), ("Voxels", "voxels"), ("Speed patient m/s", "speed_patient_m_s"),
                    ("Speed mock MRI m/s", "speed_mock_m_s"), ("Diff %", "mean_speed_diff_%"), ("Bias m/s", "speed_bias_m_s"),
                    ("Slope", "speed_slope"), ("Patient data", "patient_data")],
                   ["{}", "{:d}", "{:.3f}", "{:.3f}", "{:+.0f}", "{:+.3f}", "{:.2f}", "{}"]), "",
          "**Velocity vectors**: patient vs CFD. The patient's noise lowers r and widens the angle; a second noise "
          "(the mock MRI's) would lower them further. 'Best possible' = the mock MRI vs the CFD: what a CFD equal to "
          "the truth would score against data with this noise. The gap between the two is the real difference.", "",
          md_table(seg_rows,
                   [("Segment", "segment"), ("r uvw", "r_uvw"), ("r best possible", "r_uvw_best_possible"),
                    ("Angle °", "angle_deg"), ("Angle best possible °", "angle_deg_best_possible"),
                    ("±1.96SD of speed diff m/s", "loa_1.96sd_m_s"), ("±1.96SD best possible", "loa_1.96sd_best_possible_m_s"),
                    ("Patient data", "patient_data")],
                   ["{}", "{:.2f}", "{:.2f}", "{:.1f}", "{:.1f}", "{:.3f}", "{:.3f}", "{}"])]
    L += ["The same voxels in all data sets (voxel-by-voxel needs pairs), one voxel off the CFD wall. The whole-vessel row "
          "takes every segment and branch, and can hide opposite differences in them.", ""]
    if cap_rows:
        L += ["## Caps (06_Caps), patient vs CFD", "",
              md_table([{**r, **({k_: np.nan for k_ in ("nRMSE_%", "nRMSE_systole_%", "peak_error_%", "r")}
                                 if str(r.get("patient_roi", "")).startswith("unreliable") else {})} for r in cap_rows],
                       [("Cap", "cap"), ("Net into model patient cm³", "net_volume_into_model_patient_cm3"),
                                  ("Peak patient cm³/s", "peak_flow_patient_cm3_s"),
                                  ("Net into model CFD cm³", "net_volume_into_model_cfd_cm3"), ("Peak CFD cm³/s", "peak_flow_cfd_cm3_s"),
                                  ("Noise band ± cm³/s", "noise_band_cm3_s"), ("nRMSE %", "nRMSE_%"), ("nRMSE systole %", "nRMSE_systole_%"),
                                  ("Peak error %", "peak_error_%"), ("r", "r"), ("Patient data", "patient_roi_short")],
                       ["{}", "{:.1f}", "{:.1f}", "{:.1f}", "{:.1f}", "{:.1f}", "{:.1f}", "{:.1f}", "{:+.1f}", "{:.2f}", "{}"]), "",
              "— = not given: the patient data on that cap is unreliable (no coherent flow), so an error would describe the "
              "scan, not the CFD; the values are in caps.csv. "
              "The patient on each cap itself, exactly as Part 2 measures it (velocities interpolated trilinearly at the cap "
              "nodes, triangle area × mean node velocity · normal): the same waveform as Part 2 gives for that cap. The CFD on "
              f"the cap's plane moved {cfg['cap_offset_mm']:g} mm into the model, on its own ROI: on the cap itself the CFD "
              "would read low, because beyond the model's own inlet / outlet the voxels hold no flow. Check only, in caps.csv: the "
              "patient also on the CFD's plane with its own ROI (columns patient_plane), which also takes the flow that the "
              "scan's blur puts just outside the model wall. Peaks with sign: into the "
              "model > 0. `06_Caps/caps_flow_waveforms_part2_sign.csv` uses Part 2's sign (positive = out of the model) to "
              "compare directly with Part 2's `total_flowrate_waveform.txt`.", ""]
    L += ["## Checks with the mock MRI (07_Checks)", ""]
    sp_rows = {r["segment"]: r for r in imit_rows}
    wsp = sp_rows.get("whole vessel")
    L.append("1. **Speed**: inside the vessel the scan's noise raises the mean speed by " +
             (f"{100 * (wsp['speed_ratio'] - 1):+.1f}% (mock MRI vs CFD, same voxels; " if wsp else "— (") +
             ", ".join(f"{seg_short.get(r['segment'], r['segment'])} {100 * (r['speed_ratio'] - 1):+.0f}%" for r in imit_rows
                       if r["segment"] != "whole vessel") +
             f"); outside it the noise alone reads as {prof['mock'][xc < -5].mean():.3f} m/s of speed in the mock MRI and "
             f"{prof['patient'][xc < -5].mean():.3f} m/s in the patient (07_Checks/edge_profile.png). That is why speeds are "
             "compared with the mock MRI.")
    L.append(f"2. **The method**: the ROIs found on the noisy mock MRI give back the CFD's net volume within "
             f"{imit['method_mock_roi_vs_cfd_net_%']:+.1f}% and its peak flow within {imit['method_mock_roi_vs_cfd_peak_%']:+.1f}% "
             f"(medians over the planes; the CFD's own ROI: {imit['cfd_roi_vs_cfd_reference_net_%']:+.1f}%): the ROI method "
             "adds almost no error, so a patient-CFD difference is not a measuring artefact.")
    L.append(f"3. **The noise band**: one noisy measurement scatters by ±{imit['noise_band_flow_cm3_s_median']:.1f} cm³/s per "
             f"frame (±{imit['noise_band_peak_%_median']:.1f}% of the patient's peak) and ±{imit['noise_band_net_cm3_median']:.1f} cm³ "
             "on the net volume (95%, medians over the planes; per segment in the flow table, per plane in roi_quality.csv, "
             "shaded in the flow figures). Differences inside it cannot be told from noise.")
    vtxt = (f"the CFD's fastest voxels reach {imit['cfd_speed_p99_9_m_s']:.2f} m/s (99.9th percentile) against a VENC of "
            f"{venc:.2f} m/s: " + ("no aliasing expected." if imit["cfd_speed_p99_9_m_s"] < venc else
                                   "above the VENC, so the scan would wrap these voxels, and the mock MRI wraps them too.")
            if venc else "the files hold no VENC, so aliasing was not checked.")
    ew_p, ew_m = imit["patient"]["edge_width_20_80_mm"], imit["mock"]["edge_width_20_80_mm"]
    btxt = (f"the vessel edge (20→80% of the speed) is {ew_p:.1f} mm wide in the patient and {ew_m:.1f} mm in the mock MRI" +
            (": the scan is blurrier than the mock MRI (e.g. a coarser acquired resolution than the grid). Setting the acquired "
             "matrix in the mock MRI creation script so that the two edges match makes the speed comparisons near the wall fairer; flows are "
             "hardly affected." if np.isfinite(ew_p) and np.isfinite(ew_m) and ew_p - ew_m > float(min(sp_mm)) else
             f": within one voxel ({float(min(sp_mm)):.1f} mm), so the mock MRI's blur matches the scan's."))
    L.append(f"4. **Scanner effects**: {vtxt} Blur: {btxt}")
    for k in ("patient", "mock", "cfd"):
        L.append(f"- {LAB[k]}: noise (median temporal SD outside the vessel) {imit[k]['noise_median_m_s']:.3f} m/s, 90th "
                 f"percentile {imit[k]['noise_p90_m_s']:.3f} m/s; vessel edge 20→80% over {imit[k]['edge_width_20_80_mm']:.1f} mm")
    L += ["- A much larger patient 90th-percentile noise than the mock's means artefacts or neighbouring vessels in the scan.", "",
          "## Files", "",
          "- `01_Flow/`: `flow_vs_distance.png/.csv`, `flow_space_time.png`, `flow_waveforms_at_stations.png`, `pulse_wave.png/.csv`, "
          "`errors_flow.csv`, `branches.csv`",
          "- `02_Velocity/`: `centreline_velocity_peak.png`, `axial_velocity_space_time.png`, `centreline_velocity.csv`, "
          "`errors_centreline_velocity.csv`",
          "- `03_Cross_sections/`: `cross_sections_frameXX.png` (one per chosen frame)"]
    if slice_rows:
        L.append("- `04_Slices/`: one figure per slice and chosen frame, `slices.csv`")
    L.append("- `05_Voxel_statistics/`: `voxel_stats.csv`, `speed_difference.png`")
    if cap_rows:
        L.append("- `06_Caps/`: `caps.csv`, `caps_flow.png`, `caps_flow_waveforms_part2_sign.csv`")
    L += ["- `07_Checks/`: `roi_quality.csv`, `branch_planes.csv`, `edge_profile.png`, `mock_mri_checks.json`, "
          "`mock_vs_cfd_voxel_stats.csv`",
          "- `run_settings.json`: every setting of this run"]
    text = "\n".join(L) + "\n"
    open(os.path.join(out, "SUMMARY.md"), "w", encoding="utf-8").write(text)
    with open(os.path.join(out, "run_settings.json"), "w") as fh:
        json.dump({k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()}, fh, indent=2, default=str)
    print("\n" + text)
    print(f"Done in {time.time() - t_start:.0f} s. Output: {out}  (start with SUMMARY.md)")
    return dict(output=out, s=s, Q=Q, status=status, own=own, branches=branches, flow_rows=flow_rows, vel_rows=vel_rows,
                seg_rows=seg_rows, slice_rows=slice_rows, cap_rows=cap_rows, pwv=pwv, imitation=imit)


if __name__ == "__main__":
    main()
