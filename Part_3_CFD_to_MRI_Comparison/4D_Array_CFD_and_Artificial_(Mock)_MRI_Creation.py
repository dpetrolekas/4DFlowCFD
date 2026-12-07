import base64
import glob
import json
import os
import re
import sys
import time
import zlib

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from scipy import sparse

# =============================================================================
# SETTINGS: defaults for the questions asked at run time
# =============================================================================
SETTINGS = {
    "interactive": True,            # False = take every value below without asking
    "mri_file": r"Your path\mri_data.h5",          # ORIGINAL patient file (only read)
    "geometry_source": "dicom",     # if the MRI file has no geometry: "dicom" or "simvascular"
    "dicom_folder": r"Your path\Phase_RL_P_\0",     # DICOM slices of one frame (or a folder above them)
    "simvascular_vti": r"Your path\Images\4d_v3.vti",  # only if the MRI file has no geometry
    "simvascular_hdr": None,        # None = <vti path> + ".hdr"
    "cfd_folder": r"Your path\Results",            # folder with the .vtu files
    "cfd_pattern": "all_results_*.vtu",
    "cfd_first": None, "cfd_last": None,           # file numbers of the cycle (None = all)
    "period_s": None,               # cardiac period T [s]
    "cfd_dt_s": None,               # time between CFD files (None = T/(files-1))
    "cfd_t0_s": 0.0,                # cycle time of the first file
    "window_ms": 0,                 # time span of one MRI frame [ms]: None = automatic, T/(N-1) (the time
                                    # between two frames); a number = that span; 0 = an instant
    "venc_m_s": None,               # None = from the MRI file, else 1.8
    "make_mri_like": True,
    "acquired_matrix": "auto",      # "auto" = read from the DICOM without asking (asked only if no DICOM);
                                    # (k, j, i) = this matrix; "same" = as reconstructed (no loss)
    "noise_mode": "patient",        # "patient" | "sigma" | "snr_db"
    "noise_sigma_m_s": 0.05,        # for "sigma": velocity noise in blood [m/s]
    "noise_snr_db": 15.5,           # for "snr_db": as the previous downsampling script
    "output_dir": None,             # None = "<CFD folder name>_CFD_as_MRI" next to this script

    # ---- conventions and model parameters (normally left unchanged) ----------------
    "supersampling": 2,             # s: s^3 sample points per voxel (1 = voxel centre only)
    "mask_threshold": 0.5,          # mask = fluid fraction >= threshold
    "tissue_to_blood_signal": "measure",  # static tissue / blood magnitude (mock MRI): "measure" = from
                                    # the patient's magnitude images (mag_*); or a number, e.g. 0.3
    "magnitude_value": 120.0,       # magnitude of blood (as mag_values in the old script)
    "seed": 12345,                  # random seed of the noise (same seed = same mock data)
    "window_centred": True,         # frame time = centre of its window (False = start)
    "cfd_velocity_name": None,      # None = auto ("velocity", "Velocity", ...)
    "cfd_length_unit": "cm", "cfd_velocity_unit": "cm/s",
    "components": None,             # None = auto-detect, as Part 2
    "time_axis": 0,
    "velocity_unit": "m/s",         # unit of the MRI file
    "array_axes": ("k", "j", "i"),                       # as Part 2: [t, k, j, i]
    "velocity_axes": {"u": "+i", "v": "+j", "w": "-k"},  # as Part 2
}
UNIT_TO_CM_S = {"m/s": 100.0, "cm/s": 1.0, "mm/s": 0.1}
UNIT_TO_CM = {"cm": 1.0, "mm": 0.1, "m": 100.0}
COMMON_NAMES = [("u", "v", "w"), ("vx", "vy", "vz"), ("U", "V", "W")]
_VTK_DT = {"Float32": "<f4", "Float64": "<f8", "Int32": "<i4", "Int64": "<i8", "UInt8": "<u1",
           "UInt32": "<u4", "UInt64": "<u8", "Int8": "<i1", "Int16": "<i2", "UInt16": "<u2"}


# =============================================================================
# 1. INPUT HELPERS (as Part 2)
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


def is_dir(path):
    return None if os.path.isdir(path) else f"Folder not found: {path}"


def is_h5(path):
    return os.path.splitext(path)[1].lower() in (".h5", ".hdf5", ".hdf")


def open_data(path, mode="r"):
    if is_h5(path):
        import h5py
        return h5py.File(path, mode)
    if os.path.splitext(path)[1].lower() == ".npz":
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


def dicom_slice_geometry(iop, ipps, pixel_spacing):
    """
    Geometry of one series from its DICOM headers, with the slices in FILE order (the order in
    which Part 1 stacks them into the h5). Returns T (mm; columns = one step along i, j, k) and the
    origin (mm) = position of the first file.
    """
    iop = np.asarray(iop, float)
    r, c = iop[:3] / np.linalg.norm(iop[:3]), iop[3:] / np.linalg.norm(iop[3:])
    n = np.cross(r, c)                                     # slice normal
    ipps = np.asarray(ipps, float)
    steps = np.diff(ipps @ n)
    if len(steps) == 0 or not (np.all(steps > 0) or np.all(steps < 0)):
        raise ValueError("The DICOM files are not in slice order, so the slices in the h5 (stacked in file "
                         "order by Part 1) are not in space order. Fix Part 1 or use the SimVascular files.")
    spacing_k = float(np.median(np.abs(steps)))
    if np.max(np.abs(np.abs(steps) - spacing_k)) > 0.01 * spacing_k:
        print(f"  WARNING: the slice spacing is not uniform ({np.abs(steps).min():.4f}-{np.abs(steps).max():.4f} mm).")
    direction = 1.0 if steps[0] > 0 else -1.0
    T = np.column_stack([r * float(pixel_spacing[1]),     # +1 column (i): along the row direction
                         c * float(pixel_spacing[0]),     # +1 row (j): along the column direction
                         direction * n * spacing_k])      # +1 slice (k), in file order
    return T, ipps[0], spacing_k


def read_dicom_scan(folder, size_ijk):
    """
    Read the DICOM headers of one frame of the scan (the folder itself or the first folder below it
    holding DICOM files, read in the same order as Part 1). Returns the image geometry (cm), the
    acquired matrix (along i, j, k, expressed over the reconstructed field of view), the heart rate
    and a short report.
    """
    try:
        import pydicom
    except ImportError:
        raise ImportError("Reading DICOM needs pydicom (pip install pydicom), or choose the SimVascular files.")
    leaf, dsets = None, []
    for root, dirs, files in os.walk(folder):
        dirs.sort()
        if len(files) < 2:
            continue
        trial = []
        for f in files:                                    # same file order as Part 1 (os.walk listing)
            try:
                trial.append(pydicom.dcmread(os.path.join(root, f), stop_before_pixels=True))
            except Exception:
                trial = []
                break
        if trial and all(hasattr(d, "ImagePositionPatient") for d in trial):
            leaf, dsets = root, trial
            break
    if leaf is None:
        raise FileNotFoundError(f"No folder with DICOM slices found in {folder}")
    ni, nj, nk = size_ijk
    d0 = dsets[0]
    if (len(dsets), int(d0.Rows), int(d0.Columns)) != (nk, nj, ni):
        raise ValueError(f"The DICOM folder {leaf} holds {len(dsets)} slices of {d0.Rows} x {d0.Columns}, but the "
                         f"MRI file has {nk} slices of {nj} x {ni}. Give the folder of ONE frame of THIS scan.")
    T_mm, o_mm, spacing_k = dicom_slice_geometry(d0.ImageOrientationPatient,
                                                 [d.ImagePositionPatient for d in dsets], d0.PixelSpacing)
    rep = [f"DICOM folder: {leaf} ({len(dsets)} slices)",
           f"series: {getattr(d0, 'SeriesDescription', '?')}, {getattr(d0, 'Manufacturer', '?')} "
           f"{getattr(d0, 'ManufacturerModelName', '')}"]
    iop = np.asarray(d0.ImageOrientationPatient, float)
    tilt = np.degrees(np.arctan2(abs(iop[0]), abs(iop[1]))) if abs(iop[2]) < 1e-6 else None
    rep.append(f"ImageOrientationPatient: {np.round(iop, 5).tolist()}"
               + (f" (in-plane rotation {tilt:.2f} deg)" if tilt is not None else ""))
    rep.append(f"ImagePositionPatient of the first file (origin): {np.round(o_mm, 4).tolist()} mm")
    rep.append(f"PixelSpacing {list(map(float, d0.PixelSpacing))} mm, slice spacing {spacing_k:.4f} mm, "
               f"SliceThickness {getattr(d0, 'SliceThickness', '?')} mm")

    # ---- acquired resolution (what the scanner measured, before interpolation) ----
    acq, notes = {"i": None, "j": None, "k": None}, []
    try:
        thick = float(d0.SliceThickness)
        out_of_plane = None
        for el in d0.iterall():
            if el.tag == 0x00189232 and el.value:           # MR Acquisition Phase Encoding Steps Out Of Plane
                out_of_plane = int(el.value)
                break
        acq["k"] = int(round(nk * spacing_k / thick)) if thick > spacing_k * 1.01 else nk
        notes.append(f"k: {nk} slices {spacing_k:g} mm apart, {thick:g} mm thick -> {acq['k']} independent slices"
                     + (f" (out-of-plane phase-encoding steps in the header: {out_of_plane})" if out_of_plane else ""))
    except (AttributeError, TypeError, ValueError):
        notes.append("k: slice thickness not found")
    try:
        am = [int(x) for x in d0.AcquisitionMatrix]       # frequency rows, frequency cols, phase rows, phase cols
        n_freq, n_phase = max(am[0], am[1]), max(am[2], am[3])
        ped = str(d0.InPlanePhaseEncodingDirection).upper()
        pfov = float(getattr(d0, "PercentPhaseFieldOfView", 100) or 100) / 100.0
        fov_i = ni * float(d0.PixelSpacing[1])            # reconstructed field of view along i and j (mm)
        fov_j = nj * float(d0.PixelSpacing[0])
        if ped.startswith("ROW"):                         # phase encoding along the rows -> along i
            fov_freq = fov_j
            acq["j"] = int(round(n_freq * fov_j / fov_freq))
            acq["i"] = int(round(n_phase * fov_i / (pfov * fov_freq)))
            notes.append(f"i (phase encoding): {n_phase} steps over {pfov * fov_freq:g} mm ({pfov * 100:g}% phase "
                         f"FOV) = {pfov * fov_freq / n_phase:.3f} mm -> {acq['i']} over {fov_i:g} mm")
            notes.append(f"j (frequency encoding): {n_freq} samples over {fov_freq:g} mm = {fov_freq / n_freq:.3f} mm "
                         f"-> {acq['j']}")
        else:                                             # phase encoding along the columns -> along j
            fov_freq = fov_i
            acq["i"] = int(round(n_freq * fov_i / fov_freq))
            acq["j"] = int(round(n_phase * fov_j / (pfov * fov_freq)))
            notes.append(f"j (phase encoding): {n_phase} steps over {pfov * fov_freq:g} mm = "
                         f"{pfov * fov_freq / n_phase:.3f} mm -> {acq['j']} over {fov_j:g} mm")
            notes.append(f"i (frequency encoding): {n_freq} samples over {fov_freq:g} mm -> {acq['i']}")
        notes.append(f"AcquisitionMatrix {am}, InPlanePhaseEncodingDirection {ped}")
    except (AttributeError, TypeError, ValueError, IndexError):
        notes.append("in-plane: AcquisitionMatrix / phase-encoding direction not found")
    for a, n_ in (("i", ni), ("j", nj), ("k", nk)):
        if acq[a] is not None:
            acq[a] = int(min(max(acq[a], 1), n_))
    hr = None
    try:
        hr = float(d0.HeartRate) or None
    except (AttributeError, TypeError, ValueError):
        pass
    if hr:
        rep.append(f"HeartRate {hr:g} bpm -> RR {60.0 / hr:.4f} s")
    return {"T": T_mm / 10.0, "o": o_mm / 10.0, "acq": acq, "acq_notes": notes, "heart_rate": hr,
            "report": rep, "folder": leaf}


# =============================================================================
# 2. CFD READER (.vtu)
# =============================================================================
def _b64_chars(nbytes):
    return -(-nbytes // 3) * 4


def _decode_inline(text, dtype, hdr_t, compressed):
    """Base64 DataArray (VTK 'binary' format, or one array of a base64 appended block),
    with or without zlib compression. Only the characters of this array are used."""
    text = re.sub(r"\s+", "", text)
    hs = np.dtype(hdr_t).itemsize
    hc = _b64_chars(hs)
    first = np.frombuffer(base64.b64decode(text[:hc])[:hs], hdr_t)[0]
    if compressed:                       # header [nblocks, blocksize, lastsize, sizes...] encoded alone
        nb = int(first)
        nhc = _b64_chars(hs * (3 + nb))
        head = np.frombuffer(base64.b64decode(text[:nhc])[:hs * (3 + nb)], hdr_t)
        total = int(head[3:].sum())
        body = base64.b64decode(text[nhc:nhc + _b64_chars(total)])
        out, p = [], 0
        for size in head[3:]:
            out.append(zlib.decompress(body[p:p + int(size)]))
            p += int(size)
        return np.frombuffer(b"".join(out), dtype)
    nbytes = int(first)
    if text[hc - 1] == "=":              # header encoded separately (padded), then the data
        return np.frombuffer(base64.b64decode(text[hc:hc + _b64_chars(nbytes)])[:nbytes], dtype)
    raw = base64.b64decode(text[:_b64_chars(hs + nbytes)])  # header and data encoded together
    return np.frombuffer(raw[hs:hs + nbytes], dtype)


def _decode_appended(buf, offset, dtype, hdr_t, compressed, encoding):
    if encoding == "base64":
        return _decode_inline(buf[offset:].decode("latin-1"), dtype, hdr_t, compressed)
    hs = np.dtype(hdr_t).itemsize
    b = buf[offset:]
    if not compressed:
        n = int(np.frombuffer(b[:hs], hdr_t)[0])
        return np.frombuffer(b[hs:hs + n], dtype)
    nb = int(np.frombuffer(b[:hs], hdr_t)[0])
    sizes = np.frombuffer(b[:hs * (3 + nb)], hdr_t)[3:]
    p, out = hs * (3 + nb), []
    for size in sizes:
        out.append(zlib.decompress(b[p:p + int(size)]))
        p += int(size)
    return np.frombuffer(b"".join(out), dtype)


def _read_vtu_builtin(path):
    raw = open(path, "rb").read()
    cut = raw.find(b"<AppendedData")
    head = (raw[:cut] if cut >= 0 else raw).decode("latin-1")
    root = re.search(r"<VTKFile([^>]*)>", head).group(1)
    hdr_t = "<u8" if 'header_type="UInt64"' in root else "<u4"
    compressed = "vtkZLibDataCompressor" in root
    if "vtkLZ4" in root or "vtkLZMA" in root:
        raise NotImplementedError("LZ4/LZMA-compressed .vtu: install pyvista or meshio")
    app, app_enc = None, "raw"
    if cut >= 0:
        m = re.search(rb"<AppendedData[^>]*encoding=\"(\w+)\"[^>]*>\s*_", raw)
        app_enc = m.group(1).decode()
        app = raw[m.end():]
        if app_enc == "base64":                       # one base64 stream per array, back to back
            app = re.sub(rb"\s+", b"", app.split(b"</AppendedData>")[0])

    def arrays(section):
        block = re.search(rf"<{section}\b[^>]*>(.*?)</{section}>", head, re.S)
        out = {}
        if not block:
            return out
        body = block.group(1)
        for m in re.finditer(r"<DataArray\b([^>]*?)(/?)>", body):
            attrs = m.group(1)
            name = (re.search(r'Name="([^"]*)"', attrs) or [None, f"array{len(out)}"])[1]
            dtype = np.dtype(_VTK_DT[re.search(r'type="(\w+)"', attrs).group(1)])
            ncomp = int((re.search(r'NumberOfComponents="(\d+)"', attrs) or [None, "1"])[1])
            fmt = re.search(r'format="(\w+)"', attrs).group(1)
            content = "" if m.group(2) else body[m.end():body.find("</DataArray>", m.end())]
            if fmt == "ascii":
                a = np.array(content.split(), dtype)
            elif fmt == "binary":
                a = _decode_inline(content, dtype, hdr_t, compressed)
            else:
                off = int(re.search(r'offset="(\d+)"', attrs).group(1))
                a = _decode_appended(app, off, dtype, hdr_t, compressed, app_enc)
            out[name] = a.reshape(-1, ncomp) if ncomp > 1 else a
        return out

    pts = list(arrays("Points").values())[0].astype(float)
    cells = arrays("Cells")
    conn = cells["connectivity"].astype(np.int64)
    offs = cells["offsets"].astype(np.int64)
    types = cells["types"].astype(int)
    pdata = arrays("PointData")
    return pts, (conn, offs, types), pdata


def read_vtu(path, need_cells=True):
    """Points (n,3), tetrahedra (m,4) or None, point data {name: array}."""
    try:
        import pyvista as pv
        mesh = pv.read(path)
        tets = None
        if need_cells:
            cd = mesh.cells_dict
            tets = np.asarray(cd.get(10, np.zeros((0, 4))), np.int64)
            other = {k: len(v) for k, v in cd.items() if k != 10}
            if other:
                print(f"  note: non-tetrahedral cells ignored: {other}")
        return np.asarray(mesh.points, float), tets, {k: np.asarray(mesh.point_data[k]) for k in mesh.point_data}
    except ImportError:
        pass
    try:
        import meshio
        m = meshio.read(path)
        tets = None
        if need_cells:
            cd = m.cells_dict
            tets = np.asarray(cd.get("tetra", np.zeros((0, 4))), np.int64)
            other = {k: len(v) for k, v in cd.items() if k != "tetra"}
            if other:
                print(f"  note: non-tetrahedral cells ignored: {other}")
        return np.asarray(m.points, float), tets, {k: np.asarray(v) for k, v in m.point_data.items()}
    except ImportError:
        pass
    pts, (conn, offs, types), pdata = _read_vtu_builtin(path)
    tets = None
    if need_cells:
        starts = np.r_[0, offs[:-1]]
        is_tet = types == 10
        if (~is_tet).any():
            print(f"  note: {int((~is_tet).sum())} non-tetrahedral cells ignored "
                  f"(types {sorted(set(types[~is_tet].tolist()))})")
        tets = conn[starts[is_tet][:, None] + np.arange(4)]
    return pts, tets, pdata


def pick_velocity(pdata, name, path):
    if name:
        if name not in pdata:
            raise KeyError(f"No point array '{name}' in {path}. Arrays: {list(pdata)}")
        return name
    cand = [k for k, v in pdata.items() if "velocity" in k.lower() and np.ndim(v) == 2 and np.shape(v)[1] == 3]
    if not cand:
        raise KeyError(f"No 3-component velocity array found in {path}. Point arrays: {list(pdata)}. "
                       "Set 'cfd_velocity_name' in SETTINGS.")
    return sorted(cand, key=lambda k: (k.lower() != "velocity", len(k)))[0]


def file_number(path):
    nums = re.findall(r"(\d+)", os.path.basename(path))
    return int(nums[-1]) if nums else -1


# =============================================================================
# 3. VOXELISATION: MRI voxels inside the CFD mesh (done once)
# =============================================================================
def voxelise(P, tets, T, o, size_ijk, s, chunk=200000):
    """
    Sample every voxel at s^3 points (voxel index space, centred on the voxel centre),
    locate each point in its tetrahedron and keep the barycentric weights.
    Returns: fluid voxel indices (n,3) [i,j,k], fluid fraction (n,), sparse matrix W (n x nodes)
    with velocity_of_blood_part(voxel) = (W @ V_nodes) / fraction.
    """
    ni, nj, nk = size_ijk
    F = ((np.linalg.solve(T, (P - o).T).T) + 0.5) * s - 0.5      # node positions in fine index space
    fine = np.array([ni * s, nj * s, nk * s])
    rows, cols, vals, pts_all = [], [], [], []
    for a in range(0, len(tets), chunk):
        tt = tets[a:a + chunk]
        V = F[tt]                                                  # (m,4,3)
        lo = np.ceil(V.min(1) - 1e-9).astype(np.int64)
        hi = np.floor(V.max(1) + 1e-9).astype(np.int64)
        lo = np.maximum(lo, 0)
        hi = np.minimum(hi, fine - 1)
        ext = np.maximum(hi - lo + 1, 0)
        cnt = ext.prod(1)
        M = np.stack([V[:, 1] - V[:, 0], V[:, 2] - V[:, 0], V[:, 3] - V[:, 0]], axis=2)   # columns
        det = np.linalg.det(M)
        ok = (cnt > 0) & (np.abs(det) > 1e-14)
        if not ok.any():
            continue
        idx = np.nonzero(ok)[0]
        Minv = np.linalg.inv(M[idx])
        cnt_ok = cnt[idx]
        tid = np.repeat(np.arange(len(idx)), cnt_ok)
        local = np.arange(cnt_ok.sum()) - np.repeat(np.cumsum(cnt_ok) - cnt_ok, cnt_ok)
        e = ext[idx][tid]
        p = lo[idx][tid] + np.stack([local % e[:, 0], (local // e[:, 0]) % e[:, 1],
                                     local // (e[:, 0] * e[:, 1])], 1)
        lam = np.einsum("nab,nb->na", Minv[tid], p - V[idx][tid, 0])
        bary = np.column_stack([1 - lam.sum(1), lam])
        inside = np.all(bary >= -1e-9, axis=1)
        if not inside.any():
            continue
        pid = (p[inside, 2] * fine[1] + p[inside, 1]) * fine[0] + p[inside, 0]
        pts_all.append(pid)
        rows.append(np.repeat(pid, 4))
        cols.append(tt[idx[tid[inside]]].ravel())
        vals.append(np.clip(bary[inside], 0, 1).ravel())
    if not pts_all:
        raise ValueError("No MRI voxel lies inside the CFD mesh. Check the geometry and the CFD length unit.")
    pid_all = np.concatenate(pts_all)
    rows, cols, vals = np.concatenate(rows), np.concatenate(cols), np.concatenate(vals)
    # a point on a shared face is found in two tetrahedra: keep it once
    order = np.argsort(pid_all, kind="stable")
    keep_pt = np.ones(len(pid_all), bool)
    keep_pt[order[1:]] = pid_all[order[1:]] != pid_all[order[:-1]]
    keep = np.repeat(keep_pt, 4)
    pid_u = pid_all[keep_pt]
    rows, cols, vals = rows[keep], cols[keep], vals[keep]
    vals = vals / np.repeat(vals.reshape(-1, 4).sum(1), 4)                # weights sum to 1
    # fine point -> voxel
    fi, fj, fk = pid_u % fine[0], (pid_u // fine[0]) % fine[1], pid_u // (fine[0] * fine[1])
    vox_lin = ((fk // s) * nj + (fj // s)) * ni + (fi // s)
    vox_u, vox_of_pt = np.unique(vox_lin, return_inverse=True)
    frac = np.bincount(vox_of_pt, minlength=len(vox_u)) / s ** 3
    W = sparse.csr_matrix((vals / s ** 3, (np.repeat(vox_of_pt, 4), cols)), shape=(len(vox_u), len(P)))
    vox = np.column_stack([vox_u % ni, (vox_u // ni) % nj, vox_u // (ni * nj)])
    return vox, frac, W


def mesh_volume(P, tets):
    a, b, c, d = (P[tets[:, q]] for q in range(4))
    return float(np.abs(np.einsum("ij,ij->i", np.cross(b - a, c - a), d - a)).sum() / 6.0)


# =============================================================================
# 4. TIME: CFD steps -> MRI frames (window average)
# =============================================================================
def time_weights(cfd_t, period, frame_t, window, centred, n_sub=21):
    """Matrix A (frames x CFD steps): MRI frame = A @ CFD steps (periodic, linear in time)."""
    n = len(cfd_t)
    dt = np.median(np.diff(cfd_t)) if n > 1 else period
    span = cfd_t[-1] - cfd_t[0]
    if abs(span - period) <= 0.5 * dt:                  # last file at T: same phase as the first
        tt, cols, periodic = cfd_t, np.arange(n), True
    elif abs(span + dt - period) <= 0.5 * dt:            # last file at T - dt: close the cycle
        tt, cols, periodic = np.r_[cfd_t, cfd_t[0] + period], np.r_[np.arange(n), 0], True
    else:
        tt, cols, periodic = cfd_t, np.arange(n), False
    A = np.zeros((len(frame_t), n))
    for k, tk in enumerate(frame_t):
        if window > 0:
            start = tk - window / 2 if centred else tk
            sub = start + (np.arange(n_sub) + 0.5) * window / n_sub
        else:
            sub = np.array([tk])
        for ts in sub:
            ts = cfd_t[0] + ((ts - cfd_t[0]) % period) if periodic else np.clip(ts, tt[0], tt[-1])
            j = int(np.clip(np.searchsorted(tt, ts) - 1, 0, len(tt) - 2))
            f = (ts - tt[j]) / (tt[j + 1] - tt[j])
            f = min(max(f, 0.0), 1.0)
            A[k, cols[j]] += (1 - f) / len(sub)
            A[k, cols[j + 1]] += f / len(sub)
    return A, periodic


# =============================================================================
# 5. MRI IMITATION
# =============================================================================
def kspace_keep_mask(shape, acquired):
    """Boolean k-space mask (unshifted FFT order) keeping the central acquired frequencies."""
    keep = np.ones(shape, bool)
    for ax, (n, m) in enumerate(zip(shape, acquired)):
        if m is None or m >= n:
            continue
        f = np.fft.fftfreq(n) * n                                # integer frequencies
        k1 = (f >= -(m // 2)) & (f < m - m // 2)
        sh = [1] * len(shape)
        sh[ax] = n
        keep &= k1.reshape(sh)
    return keep


def mock_component(v_blood, frac, venc, bg, keep, sigma_k, snr_db, rng):
    """
    One velocity-encoded image. v_blood, frac: 3D arrays (array axis order).
    Signal = blood (magnitude frac, phase pi v/venc) + static tissue (magnitude bg (1-frac), phase 0).
    Returns velocity (m/s), magnitude (relative to blood = 1), sigma_k used.
    """
    S = frac * np.exp(1j * np.pi * v_blood / venc) + bg * (1.0 - frac)
    K = np.fft.fftn(S, norm="ortho")
    K[~keep] = 0.0
    if snr_db is not None:
        sigma_k = np.sqrt(np.mean(np.abs(K[keep]) ** 2) / 10 ** (snr_db / 10.0))
    if sigma_k > 0:
        noise = (rng.standard_normal(K.shape) + 1j * rng.standard_normal(K.shape)) * (sigma_k / np.sqrt(2))
        K += noise * keep
    S2 = np.fft.ifftn(K, norm="ortho")
    return np.angle(S2) * venc / np.pi, np.abs(S2), sigma_k


# =============================================================================
# 6. OUTPUT FILE WRITER (mirrors the patient file)
# =============================================================================
class Writer:
    """Writes a .h5 (frame by frame) or a .npz (in memory) with the patient's dataset layout."""

    def __init__(self, path):
        self.path, self.h5 = path, is_h5(path)
        if self.h5:
            import h5py
            self.f = h5py.File(path, "w")
        else:
            self.d = {}

    def create(self, name, shape, dtype, like=None):
        if self.h5:
            kw = {}
            if like is not None and getattr(like, "chunks", None):
                kw["chunks"] = like.chunks
                if like.compression:
                    kw["compression"], kw["compression_opts"] = like.compression, like.compression_opts
            elif len(shape) == 4:
                kw["chunks"] = (1,) + tuple(shape[1:])
            self.f.create_dataset(name, shape=shape, dtype=dtype, **kw)
            if like is not None:
                for k, v in like.attrs.items():
                    self.f[name].attrs[k] = v
        else:
            self.d[name] = np.zeros(shape, dtype)

    def put(self, name, index, value):
        if self.h5:
            self.f[name][index] = value
        else:
            self.d[name][index] = value

    def write(self, name, value, attrs=None):
        if self.h5:
            if name in self.f:
                del self.f[name]
            self.f.create_dataset(name, data=value)
            for k, v in (attrs or {}).items():
                self.f[name].attrs[k] = v
        else:
            self.d[name] = np.asarray(value)

    def copy_from(self, src, name):
        if self.h5 and hasattr(src, "copy"):
            src.copy(src[name], self.f, name)
        else:
            self.write(name, np.asarray(src[name]))

    def attrs(self, items):
        if self.h5:
            for k, v in items.items():
                self.f.attrs[k] = v

    def close(self):
        if self.h5:
            self.f.close()
        else:
            np.savez(self.path, **self.d)


# =============================================================================
# 7. MAIN
# =============================================================================
def main(cfg=None):
    cfg = dict(SETTINGS if cfg is None else cfg)
    t_start = time.time()
    print("=" * 76)
    print("  SCRIPT A: CFD results -> 'CFD as MRI' files in the patient 4D flow format")
    print("=" * 76)

    # ---------------- patient file: grid, frames, VENC ----------------
    cfg["mri_file"] = ask(cfg, "ORIGINAL patient 4D flow file (.h5/.npz, only read)", cfg["mri_file"], check=exists)
    src = open_data(cfg["mri_file"])
    keys = list(src.keys())
    comps = cfg["components"] or next((c for c in COMMON_NAMES if all(k in keys for k in c)), None)
    if comps is None:
        raise KeyError(f"No velocity components found in the MRI file. Datasets: {keys}")
    comps = tuple(comps)
    shape = tuple(src[comps[0]].shape)
    if len(shape) != 4:
        raise ValueError(f"'{comps[0]}' has shape {shape}; expected [time, 3 spatial axes].")
    t_ax = cfg["time_axis"] % 4
    spatial = [a for a in range(4) if a != t_ax]
    size = {cfg["array_axes"][q]: shape[spatial[q]] for q in range(3)}
    size_ijk = (size["i"], size["j"], size["k"])
    n_frames = shape[t_ax]
    vdtype = src[comps[0]].dtype
    to_arr = ["ijk".index(a) for a in cfg["array_axes"]]          # (i,j,k) volume -> stored order
    vol_shape = tuple(size[a] for a in cfg["array_axes"])

    size_ijk0 = (size["i"], size["j"], size["k"])
    dicom_info = None
    if "image_matrix" in keys and "image_origin" in keys:
        T = np.asarray(src["image_matrix"], float).reshape(3, 3)
        o = np.asarray(src["image_origin"], float).ravel()[:3]
        geo_src = "image_matrix / image_origin stored in the MRI file"
    else:
        print("\nThe MRI file has no image geometry (Part 1 does not store it). It can be read from:")
        print("  1 = the DICOM files of the scan (also gives the acquired resolution and the heart rate)")
        print("  2 = the SimVascular image files (.vti + .vti.hdr)")
        choice = ask(cfg, "Image geometry from (1 = DICOM, 2 = SimVascular)",
                     "2" if cfg["geometry_source"] == "simvascular" else "1",
                     check=lambda x: None if x in ("1", "2") else "Type 1 or 2.")
        cfg["geometry_source"] = "dicom" if choice == "1" else "simvascular"
        if choice == "1":
            folder = ask(cfg, "DICOM folder of the scan: the slices of ONE frame, e.g. ...\\Phase_RL_P_\\0 "
                              "(or a folder above it)", cfg["dicom_folder"], check=is_dir)
            dicom_info = read_dicom_scan(folder, size_ijk0)
            cfg["dicom_folder"] = folder
            T, o = dicom_info["T"], dicom_info["o"]
            geo_src = f"DICOM headers ({dicom_info['folder']})"
            for line in dicom_info["report"]:
                print("  " + line)
        else:
            vti = ask(cfg, "SimVascular image (.vti)", cfg["simvascular_vti"], check=exists)
            hdr = ask(cfg, "SimVascular image header (.vti.hdr)", cfg["simvascular_hdr"] or vti + ".hdr", check=exists)
            T, o = read_simvascular_geometry(vti, hdr)
            geo_src = f"SimVascular files ({os.path.basename(vti)}, {os.path.basename(hdr)})"
            cfg["simvascular_vti"], cfg["simvascular_hdr"] = vti, hdr
    D = T / np.linalg.norm(T, axis=0)
    spacing = np.linalg.norm(T, axis=0)
    voxel_volume = abs(np.linalg.det(T))
    print(f"\nMRI grid: {comps} with shape {shape} ({n_frames} frames), voxel "
          f"{spacing[0] * 10:.4f} x {spacing[1] * 10:.4f} x {spacing[2] * 10:.4f} mm (i, j, k). Geometry: {geo_src}")

    # ---------------- CFD files ----------------
    cfg["cfd_folder"] = ask(cfg, "Folder with the CFD results (.vtu)", cfg["cfd_folder"], check=is_dir)
    cfg["cfd_pattern"] = ask(cfg, "File name pattern", cfg["cfd_pattern"])
    files = sorted(glob.glob(os.path.join(cfg["cfd_folder"], cfg["cfd_pattern"])), key=file_number)
    if not files:
        raise FileNotFoundError(f"No files '{cfg['cfd_pattern']}' in {cfg['cfd_folder']}")
    if any(f.lower().endswith(".vtp") for f in files):
        raise ValueError("The pattern matches .vtp files. These hold only the SURFACE of the model (wall/caps); "
                         "the velocity inside the vessel is in the VOLUME results (.vtu, e.g. all_results_00000.vtu). "
                         "Use a pattern ending in .vtu.")
    nums = [file_number(f) for f in files]
    print(f"  {len(files)} files found: {os.path.basename(files[0])} ... {os.path.basename(files[-1])}")
    first = ask(cfg, "Number of the FIRST file of the cardiac cycle to use", cfg["cfd_first"] if cfg["cfd_first"]
                is not None else nums[0], cast=int, check=lambda x: None if x in nums else "No file with this number.")
    last = ask(cfg, "Number of the LAST file of the cardiac cycle to use", cfg["cfd_last"] if cfg["cfd_last"]
               is not None else nums[-1], cast=int,
               check=lambda x: None if x in nums and x > first else "No such file after the first one.")
    files = [f for f, n in zip(files, nums) if first <= n <= last]
    cfg["cfd_first"], cfg["cfd_last"] = first, last
    n_cfd = len(files)
    print(f"  {n_cfd} CFD files used.")

    # ---------------- time ----------------
    print(f"\nThe patient file has {n_frames} frames.")
    if "triggerTimes" in keys:
        tt = np.asarray(src["triggerTimes"], float).ravel()
        if len(tt) == n_frames and n_frames > 1:
            dtt = float((tt[-1] - tt[0]) / (n_frames - 1))          # mean spacing (trigger times are rounded)
            print(f"  trigger times {tt[0]:g} ... {tt[-1]:g} ms, on average every {dtt:.2f} ms "
                  f"({n_frames} frames x {dtt:.2f} ms = {n_frames * dtt / 1000:.4f} s)")
    if dicom_info and dicom_info["heart_rate"]:
        print(f"  DICOM heart rate {dicom_info['heart_rate']:g} bpm -> {60 / dicom_info['heart_rate']:.4f} s per beat")
    period = ask(cfg, "Cardiac period T [s] (the same as in Part 2)", cfg["period_s"], cast=float,
                 check=lambda x: None if x > 0 else "The period must be positive.")
    cfg["period_s"] = period
    frame_t = np.linspace(0.0, period, n_frames)                   # Part 2 convention
    dt_default = cfg["cfd_dt_s"] or period / (n_cfd - 1)
    cfd_dt = ask(cfg, f"Time between two CFD files [s] (Enter = T/(files-1) = {dt_default:.6g}, last file at T)",
                 f"{dt_default:.10g}", cast=float, check=lambda x: None if x > 0 else "Must be positive.")
    print("\n  The MRI cycle starts at frame 0 (t = 0). Where in the cycle is your FIRST CFD file?")
    print("    0     = it is the start of the cycle (the same moment as MRI frame 0)  <- the usual case")
    print("    0.03  = it was saved 0.03 s after the start of the cycle, and so on")
    cfd_t0 = ask(cfg, "Time of the first CFD file within the cycle [s]", cfg["cfd_t0_s"], cast=float)
    cfg["cfd_dt_s"], cfg["cfd_t0_s"] = cfd_dt, cfd_t0
    cfd_t = cfd_t0 + np.arange(n_cfd) * cfd_dt
    spacing_ms = frame_t[1] * 1000
    if cfg["window_ms"] is None:                                   # automatic: the time between two frames
        window_ms = spacing_ms
        print(f"\n  Time span of one MRI frame: {window_ms:.2f} ms = T/(N-1) = {period:g}/{n_frames - 1}, the time "
              f"between two frames.\n  Each mock frame averages the CFD over that span, like a camera's exposure time "
              f"(to change it, set 'window_ms' in SETTINGS).")
    else:
        window_ms = float(cfg["window_ms"])
        print(f"\n  Time span of one MRI frame from SETTINGS: {window_ms:g} ms")
    cfg["window_ms"] = window_ms
    A, periodic = time_weights(cfd_t, period, frame_t, window_ms / 1000.0, cfg["window_centred"])
    if not periodic:
        print(f"  WARNING: the CFD files span {cfd_t[-1] - cfd_t[0]:.4f} s, not one period ({period} s). "
              "Times outside are clamped to the first/last file.")

    # ---------------- VENC and MRI imitation ----------------
    venc_file = None
    for k in keys:
        if "venc" in k.lower():
            try:
                venc_file = float(np.max(np.asarray(src[k], float)))
                break
            except (TypeError, ValueError):
                pass
    for k, v in (getattr(src, "attrs", {}) or {}).items():
        if venc_file is None and "venc" in str(k).lower():
            try:
                venc_file = float(np.max(np.asarray(v, float)))
            except (TypeError, ValueError):
                pass
    venc_default = cfg["venc_m_s"] or (venc_file if venc_file and venc_file < 20 else 1.8)
    venc = ask(cfg, "VENC [m/s]" + (" (found in the MRI file)" if venc_file else ""), venc_default, cast=float,
               check=lambda x: None if x > 0 else "Must be positive.")
    cfg["venc_m_s"] = venc

    acquired = None
    if cfg["make_mri_like"]:
        if dicom_info is None:
            dtxt = ask(cfg, "DICOM folder of the scan to read the acquired resolution (optional; Enter = skip)",
                       "skip")
            if dtxt.strip().lower() not in ("skip", "") and os.path.isdir(dtxt):
                try:
                    dicom_info = read_dicom_scan(dtxt, size_ijk0)
                    dT = np.abs(dicom_info["T"] - T).max()
                    do = np.abs(dicom_info["o"] - o).max()
                    print(f"  DICOM geometry vs SimVascular: max difference T {dT:.2e} cm, origin {do:.2e} cm"
                          + ("   <- WARNING: not the same scan/geometry?" if max(dT, do) > 1e-3 else ""))
                except Exception as exc:
                    print(f"  (DICOM not read: {exc})")
        acq_found = None
        if dicom_info and all(dicom_info["acq"][a] for a in "ijk"):
            acq_found = tuple(dicom_info["acq"][a] for a in cfg["array_axes"])
            print(f"\n  Acquired resolution read from the DICOM ({' '.join(cfg['array_axes'])}): "
                  f"{' '.join(map(str, acq_found))}  (reconstructed: {' '.join(map(str, vol_shape))})")
            for line in dicom_info["acq_notes"]:
                print("    " + line)
        acq_set = cfg["acquired_matrix"]
        if acq_set is None or (isinstance(acq_set, str) and acq_set.strip().lower() == "auto"):
            if acq_found:
                txt = " ".join(map(str, acq_found))
                print("    -> used automatically (to change it, set 'acquired_matrix' in SETTINGS)")
            else:
                txt = ask(cfg, f"Acquired matrix of the scan as '{' '.join(cfg['array_axes'])}' (not found: no DICOM; "
                               f"reconstructed: {' '.join(str(x) for x in vol_shape)}; 'same' = no loss of resolution)",
                          "same")
        elif isinstance(acq_set, str):
            txt = acq_set                                          # "same" or "k j i" typed in SETTINGS
        else:
            txt = " ".join(str(x) for x in acq_set)                # a (k, j, i) tuple from SETTINGS
            print(f"\n  Acquired matrix from SETTINGS: {txt}")
        if txt.strip().lower() not in ("same", ""):
            acquired = tuple(int(x) for x in txt.replace(",", " ").split())
            if len(acquired) != 3 or any(a <= 0 or a > n for a, n in zip(acquired, vol_shape)):
                raise ValueError(f"Acquired matrix {acquired} must have 3 values <= {vol_shape}")
        cfg["acquired_matrix"] = acquired
        print("\n  Noise of the mock MRI:")
        print("    1 = measured from the patient (recommended): noise of the tissue around the vessel, carried into")
        print("        the blood with the blood/tissue brightness of the magnitude images")
        print("    2 = a velocity noise you type [m/s]: only if 1 is not possible (e.g. the patient background is")
        print("        masked to 0) or to test a chosen noise level")
        print("    3 = SNR in dB: only to reproduce the old 4DFlowNet downsampling script")
        mode_txt = ask(cfg, "Noise level (1, 2 or 3)",
                       {"patient": "1", "sigma": "2", "snr_db": "3"}[cfg["noise_mode"]],
                       check=lambda x: None if x in ("1", "2", "3") else "Type 1, 2 or 3.")
        cfg["noise_mode"] = {"1": "patient", "2": "sigma", "3": "snr_db"}[mode_txt]
        if cfg["noise_mode"] == "sigma":
            cfg["noise_sigma_m_s"] = ask(cfg, "Velocity noise in blood [m/s]", cfg["noise_sigma_m_s"], cast=float)
        if cfg["noise_mode"] == "snr_db":
            cfg["noise_snr_db"] = ask(cfg, "SNR [dB]", cfg["noise_snr_db"], cast=float)

    sim_name = os.path.basename(os.path.normpath(cfg["cfd_folder"]))
    here = os.getcwd() if "ipykernel" in sys.modules else os.path.dirname(os.path.abspath(sys.argv[0] or "."))
    out_root = cfg["output_dir"] or os.path.join(here, f"{sim_name}_CFD_as_MRI")
    out_root = ask(cfg, "Output folder", out_root)
    cfg["output_dir"] = out_root
    dirs = {k: os.path.join(out_root, k) for k in ("01_Voxelisation", "02_Time", "03_MRI_imitation", "04_Figures")}
    if not cfg["make_mri_like"]:
        dirs.pop("03_MRI_imitation")
    for d in dirs.values():
        os.makedirs(d, exist_ok=True)
    ext = os.path.splitext(cfg["mri_file"])[1]

    # =====================================================================
    # STEP 1 - VOXELISATION
    # =====================================================================
    print("\nSTEP 1 - reading the CFD mesh and locating the MRI voxels inside it ...")
    P, tets, pdata = read_vtu(files[0], need_cells=True)
    vname = pick_velocity(pdata, cfg["cfd_velocity_name"], files[0])
    cfg["cfd_velocity_name"] = vname
    if tets is None or len(tets) == 0:
        raise ValueError("The .vtu file has no tetrahedral cells.")
    P = P * UNIT_TO_CM[cfg["cfd_length_unit"]]
    ijk_nodes = np.linalg.solve(T, (P - o).T).T
    lim = np.array(size_ijk) - 1
    inside_vol = np.all((ijk_nodes >= -0.5) & (ijk_nodes <= lim + 0.5), axis=1)
    if inside_vol.mean() < 0.5:
        raise ValueError(f"Only {inside_vol.mean() * 100:.1f}% of the CFD nodes lie inside the MRI volume "
                         f"(voxel range {ijk_nodes.min(0).round(1)} to {ijk_nodes.max(0).round(1)}). "
                         "Check the geometry files and 'cfd_length_unit'.")
    s = int(cfg["supersampling"])
    t0 = time.time()
    vox, frac, W = voxelise(P, tets, T, o, size_ijk, s)
    vol_mesh = mesh_volume(P, tets)
    vol_vox = frac.sum() * voxel_volume
    mask_vox = frac >= cfg["mask_threshold"]
    print(f"  {len(P)} nodes, {len(tets)} tetrahedra, velocity array '{vname}'.")
    print(f"  {len(frac)} voxels touch the fluid, {int(mask_vox.sum())} in the mask (fraction >= "
          f"{cfg['mask_threshold']}). Fluid volume: mesh {vol_mesh:.3f} cm3, voxels {vol_vox:.3f} cm3 "
          f"({(vol_vox / vol_mesh - 1) * 100:+.2f}%). [{time.time() - t0:.1f} s]")
    if inside_vol.mean() < 0.999:
        print(f"  WARNING: {(~inside_vol).sum()} CFD nodes lie outside the MRI volume (that part is not sampled).")
    with open(os.path.join(dirs["01_Voxelisation"], "voxelisation_report.txt"), "w") as fh:
        fh.write(f"CFD mesh: {files[0]}\nnodes: {len(P)}\ntetrahedra: {len(tets)}\nvelocity array: {vname}\n")
        fh.write(f"mesh bounds (cm): {P.min(0).round(4).tolist()} to {P.max(0).round(4).tolist()}\n")
        fh.write(f"mesh in voxel coordinates (i,j,k): {ijk_nodes.min(0).round(2).tolist()} to "
                 f"{ijk_nodes.max(0).round(2).tolist()}\n")
        fh.write(f"MRI grid (i,j,k): {size_ijk}, voxel {spacing.round(6).tolist()} cm, volume {voxel_volume:.6g} cm3\n")
        fh.write(f"image geometry: {geo_src}\nT (columns = voxel steps along i,j,k, cm):\n{T}\norigin (cm): {o}\n")
        if dicom_info:
            fh.write("DICOM:\n" + "".join(f"  {x}\n" for x in dicom_info["report"]))
        fh.write(f"supersampling: {s}^3 = {s ** 3} points per voxel\n")
        fh.write(f"voxels touching the fluid: {len(frac)}\nvoxels in the mask (fraction >= {cfg['mask_threshold']}): "
                 f"{int(mask_vox.sum())}\nfully fluid voxels: {int((frac >= 1 - 1e-9).sum())}\n")
        fh.write(f"fluid volume, mesh: {vol_mesh:.6f} cm3\nfluid volume, sum of voxel fractions: {vol_vox:.6f} cm3 "
                 f"({(vol_vox / vol_mesh - 1) * 100:+.3f}%)\n")
        fh.write(f"CFD nodes outside the MRI volume: {int((~inside_vol).sum())}\n")

    # =====================================================================
    # STEP 2 - VELOCITY OF EVERY CFD FILE ON THE FLUID VOXELS (MRI components, m/s)
    # =====================================================================
    print(f"\nSTEP 2 - interpolating the velocity of the {n_cfd} CFD files on the fluid voxels ...")
    to_unit = UNIT_TO_CM_S[cfg["cfd_velocity_unit"]] / UNIT_TO_CM_S[cfg["velocity_unit"]]
    sgn = np.array([1.0 if cfg["velocity_axes"][c][0] == "+" else -1.0 for c in comps])
    axis = np.array(["ijk".index(cfg["velocity_axes"][c][1]) for c in comps])
    vb = np.zeros((n_cfd, len(frac), 3), np.float32)              # blood velocity per voxel, MRI comps
    t0 = time.time()
    for n, path in enumerate(files):
        if n == 0:
            Vn = np.asarray(pdata[vname], float)
        else:
            Pn, _, pd = read_vtu(path, need_cells=False)
            if len(Pn) != len(P):
                raise ValueError(f"{os.path.basename(path)} has {len(Pn)} nodes, the first file {len(P)}.")
            Vn = np.asarray(pd[vname], float)
        img = (W @ Vn) / frac[:, None] @ D                         # world -> along i, j, k  (c = D^T V)
        vb[n] = sgn * img[:, axis] * to_unit
        if (n + 1) % 10 == 0 or n + 1 == n_cfd:
            print(f"  {n + 1}/{n_cfd} files [{time.time() - t0:.1f} s]")
    del pdata

    # ---------------- MRI frames ----------------
    vb_frames = np.einsum("kn,nvc->kvc", A, vb)                  # (frames, voxels, comps)
    over = np.abs(vb_frames[:, mask_vox]) > venc
    with open(os.path.join(dirs["02_Time"], "time_report.txt"), "w") as fh:
        fh.write(f"Cardiac period T (s): {period}\nCFD files: {n_cfd} (numbers {first} to {last}), every {cfd_dt} s, "
                 f"first at {cfd_t0} s\nperiodic closure: {'yes' if periodic else 'NO (clamped)'}\n")
        fh.write(f"MRI frames: {n_frames}, t_k = k*T/(N-1) (Part 2 convention), spacing {spacing_ms:.4f} ms\n")
        fh.write(f"acquisition window per frame: {window_ms} ms ({'centred on' if cfg['window_centred'] else 'starting at'}"
                 " the frame time; 0 = instantaneous)\n\nCFD files and times:\n")
        for f_, t_ in zip(files, cfd_t):
            fh.write(f"  {os.path.basename(f_)}\t{t_:.6f}\n")
        fh.write("\nMRI frame times and the CFD files contributing (weight):\n")
        for k in range(n_frames):
            nz = np.nonzero(A[k] > 1e-6)[0]
            fh.write(f"  frame {k:2d}  t = {frame_t[k]:.6f} s : " +
                     ", ".join(f"{os.path.basename(files[j])}({A[k, j]:.3f})" for j in nz) + "\n")

    # ---------------- patient data for checks and the noise level ----------------
    vox_arr = [vox[:, q] for q in to_arr]                           # voxel indices in stored order
    lo = np.maximum(np.array([v.min() for v in vox_arr]) - 12, 0)
    hi = np.minimum(np.array([v.max() for v in vox_arr]) + 12, np.array(vol_shape) - 1)
    index = [slice(None)] * 4
    for q in range(3):
        index[spatial[q]] = slice(lo[q], hi[q] + 1)
    to_m_s = UNIT_TO_CM_S[cfg["velocity_unit"]] / 100.0
    pat = np.stack([np.moveaxis(np.asarray(src[c][tuple(index)], np.float32), t_ax, 0) for c in comps], -1)
    loc = tuple(vox_arr[q] - lo[q] for q in range(3))
    mask_blk = np.zeros(pat.shape[1:4], bool)
    mask_blk[tuple(v[mask_vox] for v in loc)] = True

    sigma_v_blood = 0.0
    noise_note = ""
    # ---------------- tissue / blood signal ratio ----------------
    ring = ndi.binary_dilation(mask_blk, iterations=6) & ~ndi.binary_dilation(mask_blk, iterations=2)
    core_blk = ndi.binary_erosion(mask_blk, iterations=1)
    mag_in_file = [k for k in keys if "mag" in k.lower() and hasattr(src[k], "shape") and tuple(src[k].shape) == shape]
    bg_set = cfg["tissue_to_blood_signal"]
    if bg_set is None or (isinstance(bg_set, str) and bg_set.strip().lower() == "measure"):
        if mag_in_file and ring.any() and core_blk.any():
            ratios, tis_all, blood_all = [], [], []
            for mname in mag_in_file:
                m = np.moveaxis(np.asarray(src[mname][tuple(index)], np.float32), t_ax, 0).mean(axis=0)  # time mean
                tis = m[ring]
                tis = tis[tis > 0]                                 # ignore masked (zero) background
                blood = m[core_blk]
                if len(tis) >= 50 and np.median(blood) > 0:
                    ratios.append(float(np.median(tis) / np.median(blood)))
                    tis_all.append(float(np.median(tis)))
                    blood_all.append(float(np.median(blood)))
            if ratios:
                bg = float(np.median(ratios))
                ratio_note = (f"measured from the patient magnitude images ({', '.join(mag_in_file)}): median "
                              f"time-averaged magnitude in tissue 2-6 voxels outside the CFD wall "
                              f"{np.median(tis_all):.4g} / inside the vessel (1 voxel off the wall) "
                              f"{np.median(blood_all):.4g} = {bg:.3f} (per image: "
                              + ", ".join(f"{r:.3f}" for r in ratios) + ")")
                if not 0.02 <= bg <= 2.0:
                    print(f"  WARNING: measured tissue/blood signal ratio {bg:.3f} is unusual; check the magnitude images.")
                    bg = float(np.clip(bg, 0.02, 2.0))
            else:
                bg = 0.3
                ratio_note = "could not be measured (no usable magnitude in tissue/vessel) -> assumed 0.3"
        else:
            bg = 0.3
            ratio_note = "no magnitude images in the patient file -> assumed 0.3"
    else:
        bg = float(bg_set)
        ratio_note = f"set in SETTINGS: {bg}"
    cfg["tissue_to_blood_signal_used"] = bg
    print(f"\n  Tissue/blood signal ratio: {ratio_note}")
    keep = kspace_keep_mask(vol_shape, acquired if acquired else (None, None, None))
    keep_frac = keep.mean()
    if cfg["make_mri_like"]:
        if cfg["noise_mode"] == "patient":
            shell = ring
            sd = np.sqrt(np.mean(np.var(pat[:, shell, :], axis=0), axis=1)) * to_m_s   # temporal std per voxel
            zero = np.all(pat[:, shell, :] == 0, axis=(0, 2))
            sd = sd[~zero]
            if len(sd) < 50 or bg <= 0:
                print("  The patient noise could not be measured (background masked to 0, or no tissue signal "
                      "assumed). Using the velocity noise from SETTINGS instead.")
                cfg["noise_mode"] = "sigma"
                noise_note = "patient measurement not possible -> sigma from SETTINGS"
            else:
                sigma_tissue = float(np.median(sd))
                sigma_v_blood = sigma_tissue * bg
                noise_note = (f"measured from the patient: median temporal std of the velocity in static tissue "
                              f"around the vessel (2-6 voxels from the CFD wall, {len(sd)} voxels) = "
                              f"{sigma_tissue:.4f} m/s (25-75%: {np.percentile(sd, 25):.4f}-"
                              f"{np.percentile(sd, 75):.4f}); tissue/blood signal {bg:.3f} -> "
                              f"noise in blood {sigma_v_blood:.4f} m/s")
                if sigma_tissue > 0.3 * venc:
                    print(f"  WARNING: measured tissue noise {sigma_tissue:.3f} m/s is very high (lung/air or other "
                          "vessels around the aorta?). Consider noise mode 2.")
        if cfg["noise_mode"] == "sigma":
            sigma_v_blood = float(cfg["noise_sigma_m_s"])
            noise_note = noise_note or f"velocity noise in blood typed: {sigma_v_blood} m/s"
        # phase noise sigma_phi = sigma_img / (sqrt2 * M);  sigma_v = venc/pi * sigma_phi;  M(blood) = 1
        sigma_img = np.sqrt(2.0) * np.pi * sigma_v_blood / venc
        sigma_k = sigma_img / np.sqrt(keep_frac)
        snr_db = cfg["noise_snr_db"] if cfg["noise_mode"] == "snr_db" else None
        if snr_db is not None:
            noise_note = f"SNR {snr_db} dB of the mean k-space signal power (as the previous script, complex noise)"
        print(f"\n  Noise: {noise_note}")

    # =====================================================================
    # STEP 3 - WRITE THE TWO FILES IN THE PATIENT FORMAT
    # =====================================================================
    print("\nSTEP 3 - writing the files in the patient format ...")
    frac_vol = np.zeros(vol_shape, np.float32)
    frac_vol[tuple(vox_arr)] = frac
    mask_vol = (frac_vol >= cfg["mask_threshold"])
    w_eff = (frac / (frac + bg * (1 - frac))).astype(np.float32)   # clean partial-volume weight
    outputs = {"clean": os.path.join(out_root, "CFD_on_MRI_grid" + ext)}
    if cfg["make_mri_like"]:
        outputs["mock"] = os.path.join(out_root, "CFD_MRI_like" + ext)
    rng = np.random.default_rng(cfg["seed"])
    maxima = {kind: {c: np.zeros(n_frames) for c in comps} for kind in outputs}
    mean_speed = {kind: np.zeros(n_frames) for kind in outputs}
    mean_speed["patient"] = np.array([np.mean(np.linalg.norm(pat[k][mask_blk], axis=1)) * to_m_s
                                      for k in range(n_frames)])
    peak = int(np.argmax(np.mean(np.linalg.norm(vb_frames[:, mask_vox], axis=2), axis=1)))
    k_slice = int(np.bincount(vox_arr[0][mask_vox]).argmax())       # first stored axis slice with most fluid
    check = {}
    noise_measured = []

    writers = {kind: Writer(p) for kind, p in outputs.items()}
    skipped = []
    mag_names = [k for k in keys if "mag" in k.lower() and hasattr(src[k], "shape") and tuple(src[k].shape) == shape]
    mag_comp = {}                                                  # magnitude dataset -> component
    for mname in mag_names:
        hit = [c for c in comps if mname.lower().endswith(c.lower())]
        mag_comp[mname] = hit[0] if len(hit) == 1 else comps[0]
    for kind, wr in writers.items():
        for c in comps:
            wr.create(c, shape, vdtype, like=src[c] if is_h5(cfg["mri_file"]) else None)
        if True:                                                   # magnitude images, if the patient has them
            for mname in mag_names:
                wr.create(mname, tuple(src[mname].shape), src[mname].dtype,
                          like=src[mname] if is_h5(cfg["mri_file"]) else None)

    for k in range(n_frames):
        for ci, c in enumerate(comps):
            vblood = np.zeros(vol_shape, np.float32)
            vblood[tuple(vox_arr)] = vb_frames[k, :, ci]
            idx = [slice(None)] * 4
            idx[t_ax] = k
            clean = np.zeros(vol_shape, np.float32)
            clean[tuple(vox_arr)] = vb_frames[k, :, ci] * w_eff
            writers["clean"].put(c, tuple(idx), (clean / to_m_s).astype(vdtype))
            maxima["clean"][c][k] = clean.max() / to_m_s
            for mname in mag_names:
                if mag_comp[mname] == c:
                    writers["clean"].put(mname, tuple(idx), ((frac_vol + bg * (1 - frac_vol)) *
                                                             cfg["magnitude_value"]).astype(src[mname].dtype))
            if k == peak:
                check.setdefault("clean", []).append(clean[k_slice])
            if "mock" in writers:
                v, mag, _ = mock_component(vblood, frac_vol, venc, bg, keep, sigma_k,
                                           cfg["noise_snr_db"] if cfg["noise_mode"] == "snr_db" else None, rng)
                writers["mock"].put(c, tuple(idx), (v / to_m_s).astype(vdtype))
                maxima["mock"][c][k] = v.max() / to_m_s
                for mname in mag_names:
                    if mag_comp[mname] == c:
                        writers["mock"].put(mname, tuple(idx), (mag * cfg["magnitude_value"]).astype(src[mname].dtype))
                full = mask_vol & (frac_vol >= 1 - 1e-9)
                if full.any():
                    noise_measured.append(float(np.std(v[full] - vblood[full] * 1.0)))
                if k == peak:
                    check.setdefault("mock", []).append(v[k_slice])
        if (k + 1) % 6 == 0 or k + 1 == n_frames:
            print(f"  frame {k + 1}/{n_frames}")
    # mean speed in the vessel for both files (read back the masked voxels)
    for kind, wr in writers.items():
        sp = np.zeros(n_frames)
        for k in range(n_frames):
            idx = [slice(None)] * 4
            idx[t_ax] = k
            vals = []
            for c in comps:
                arr = wr.f[c][tuple(idx)] if wr.h5 else wr.d[c][tuple(idx)]
                vals.append(np.asarray(arr)[tuple(v[mask_vox] for v in vox_arr)])
            sp[k] = np.mean(np.linalg.norm(np.stack(vals, 1), axis=1)) * to_m_s
        mean_speed[kind] = sp

    # ---------------- other datasets: mirror the patient file ----------------
    attrs_common = {"source": "CFD results converted to the patient 4D flow format (4DFlowCFD Part 3, Script A)",
                    "cfd_folder": os.path.abspath(cfg["cfd_folder"]), "cfd_files": f"{first} to {last}",
                    "patient_file": os.path.abspath(cfg["mri_file"]), "period_s": period,
                    "window_ms": window_ms, "venc_m_s": venc}
    for kind, wr in writers.items():
        for name in keys:
            if name in comps or name in mag_names:
                continue
            obj = src[name]
            if not hasattr(obj, "shape"):                          # h5 group: copy as is
                wr.copy_from(src, name)
                continue
            base = name.lower()
            if base == "mask":
                ms = tuple(obj.shape)
                if ms == vol_shape:
                    val = mask_vol
                elif len(ms) == 4 and ms[1:] == vol_shape:
                    val = np.broadcast_to(mask_vol, ms)
                else:
                    skipped.append(f"{name} {ms} (shape not understood, not written)")
                    continue
                wr.write(name, np.asarray(val, obj.dtype),
                         attrs={"description": f"CFD fluid fraction >= {cfg['mask_threshold']}"})
            elif any(base == f"{c.lower()}_max" for c in comps):
                c = comps[[f"{x.lower()}_max" for x in comps].index(base)]
                m = maxima[kind][c]
                val = m if tuple(obj.shape) == (n_frames,) else np.array([m.max()]).reshape(obj.shape)
                wr.write(name, np.asarray(val, obj.dtype))
            elif np.prod(obj.shape) <= 1_000_000:
                wr.copy_from(src, name)                            # dx, trigger times, venc, geometry, ...
            else:
                skipped.append(f"{name} {tuple(obj.shape)} (patient image data, not reproduced)")
        if "mask" not in [k.lower() for k in keys]:
            wr.write("mask", mask_vol.astype(np.float32)[None], attrs={"description": "CFD fluid fraction >= "
                                                                                      f"{cfg['mask_threshold']}"})
        wr.write("fluid_fraction", frac_vol, attrs={"description": "fraction of each voxel inside the CFD fluid"})
        if "image_matrix" not in keys:
            wr.write("image_matrix", T, attrs={"description": "columns = one voxel step along i, j, k [cm]"})
            wr.write("image_origin", o, attrs={"description": "world position of voxel (0,0,0) [cm]"})
        wr.attrs({k: v for k, v in (getattr(src, "attrs", {}) or {}).items()})     # patient file attributes
        wr.attrs(dict(attrs_common, kind="clean partial-volume CFD velocity" if kind == "clean" else
                      "mock MRI (phase, VENC, tissue signal, resolution, noise)"))
        wr.close()
    if hasattr(src, "close"):
        src.close()

    # ---------------- imitation report ----------------
    n_alias = int(over.any(axis=2).sum())
    if cfg["make_mri_like"]:
        with open(os.path.join(dirs["03_MRI_imitation"], "imitation_report.txt"), "w") as fh:
            fh.write(f"VENC: {venc} m/s (velocities are phases v/VENC*pi: values within +-VENC, aliasing above)\n")
            fh.write(f"blood voxel-frames above VENC in a component (will alias): {n_alias}"
                     f" of {over.shape[0] * over.shape[1]}\n")
            fh.write(f"max |CFD velocity component| in the mask: {np.abs(vb_frames[:, mask_vox]).max():.4f} m/s\n")
            if dicom_info:
                fh.write("acquired resolution from the DICOM:\n" + "".join(f"  {x}\n" for x in dicom_info["acq_notes"]))
            fh.write(f"acquired matrix ({' '.join(cfg['array_axes'])}): {acquired or 'same as reconstructed'}; "
                     f"k-space kept: {keep_frac * 100:.2f}% (zero-filled back to {vol_shape})\n")
            fh.write(f"tissue/blood signal ratio: {ratio_note}\n")
            fh.write(f"signal model: blood magnitude 1 (x{cfg['magnitude_value']}), static tissue {bg:.3f}, "
                     f"partial volume from the fluid fraction\n")
            fh.write(f"noise: {noise_note}\n")
            if noise_measured:
                fh.write(f"check: std(mock - clean blood velocity) in fully fluid voxels: "
                         f"{np.median(noise_measured):.4f} m/s (median over frames and components; includes "
                         f"resolution loss if any)\n")
            fh.write(f"random seed: {cfg['seed']}\n")
            if skipped:
                fh.write("patient datasets not reproduced:\n" + "".join(f"  {x}\n" for x in skipped))

    # ---------------- figures ----------------
    try:
        names = ["patient", "clean"] + (["mock"] if "mock" in writers else [])
        titles = {"patient": "Patient MRI", "clean": "CFD on MRI grid (clean)", "mock": "CFD mock MRI"}
        pat_sl = np.linalg.norm(pat[peak, k_slice - lo[0]], axis=-1) * to_m_s
        sl = {"patient": pat_sl}
        for kind in ("clean", "mock"):
            if kind in check:
                full = np.linalg.norm(np.stack(check[kind], -1), axis=-1)
                sl[kind] = full[lo[1]:hi[1] + 1, lo[2]:hi[2] + 1]
        msk = mask_vol[k_slice, lo[1]:hi[1] + 1, lo[2]:hi[2] + 1]
        vmax = max(np.percentile(sl["patient"][msk], 99) if msk.any() else 1, 0.1)
        fig, axs = plt.subplots(1, len(names), figsize=(5 * len(names), 5))
        for ax, nm in zip(np.atleast_1d(axs), names):
            im = ax.imshow(sl[nm], cmap="jet", vmin=0, vmax=vmax, origin="lower")
            ax.contour(msk.astype(float), levels=[0.5], colors="w", linewidths=1)
            ax.set_title(f"{titles[nm]}\nframe {peak}, {cfg['array_axes'][0]} = {k_slice}")
            ax.set_xlabel(f"{cfg['array_axes'][2]} (from {lo[2]})")
            ax.set_ylabel(f"{cfg['array_axes'][1]} (from {lo[1]})")
        fig.colorbar(im, ax=axs, label="speed (m/s)", shrink=0.8)
        fig.suptitle("Same slice, same voxels. White line = CFD wall (mask)")
        fig.savefig(os.path.join(dirs["04_Figures"], "slice_check_peak.png"), dpi=150)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(8, 4.5))
        for nm, st in (("patient", "o-"), ("clean", "s--"), ("mock", "x:")):
            if nm in mean_speed and mean_speed[nm] is not None:
                ax.plot(frame_t, mean_speed[nm], st, label=titles[nm])
        ax.set_xlabel("t (s)")
        ax.set_ylabel("mean speed in the CFD mask (m/s)")
        ax.grid(True)
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(dirs["04_Figures"], "mean_speed_in_vessel.png"), dpi=150)
        plt.close(fig)
    except Exception as exc:                                       # figures must never stop the run
        print(f"  (figure skipped: {exc})")

    # ---------------- checks printed ----------------
    a, b = mean_speed["patient"], mean_speed["clean"]
    lags = range(-(n_frames // 4), n_frames // 4 + 1)
    corr = [np.corrcoef(np.roll(b, L), a)[0, 1] for L in lags]
    best = list(lags)[int(np.nanargmax(corr))]
    inside_sp = np.mean(np.linalg.norm(pat[peak][mask_blk], axis=1)) * to_m_s
    ring = ndi.binary_dilation(mask_blk, iterations=4) & ~ndi.binary_dilation(mask_blk, iterations=1)
    ring_sp = np.mean(np.linalg.norm(pat[peak][ring], axis=1)) * to_m_s if ring.any() else np.nan
    print("\nCHECKS")
    print(f"  patient speed at the peak frame: inside the CFD vessel {inside_sp:.3f} m/s, just outside {ring_sp:.3f} m/s"
          + ("   <- WARNING: not higher inside; the CFD and MRI may not overlap" if not inside_sp > 1.5 * ring_sp else ""))
    print(f"  mean speed in the vessel, patient vs CFD: correlation {np.corrcoef(a, b)[0, 1]:.3f}; best time shift "
          f"{best} frame(s)" + ("" if best == 0 else "   <- WARNING: check the CFD file times / first file"))
    if n_alias:
        print(f"  {n_alias} blood voxel-frames exceed the VENC and alias in the mock MRI (as they would in a scan).")
    if noise_measured:
        print(f"  noise in the mock MRI (fully fluid voxels): {np.median(noise_measured):.4f} m/s")

    cfg_out = dict(cfg)
    cfg_out["array_axes"] = list(cfg["array_axes"])
    cfg_out["outputs"] = outputs
    cfg_out["checks"] = {"fluid_volume_mesh_cm3": vol_mesh, "fluid_volume_voxels_cm3": vol_vox,
                         "best_time_shift_frames": best, "patient_speed_inside_vs_outside": [inside_sp, ring_sp],
                         "aliased_voxel_frames": n_alias}
    with open(os.path.join(out_root, "run_settings.json"), "w") as fh:
        json.dump(cfg_out, fh, indent=2, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))
    with open(os.path.join(out_root, "README.txt"), "w") as fh:
        fh.write("""CFD results in the patient 4D flow format (4DFlowCFD Part 3, Script A)

CFD_on_MRI_grid : clean CFD velocity on the patient voxels (partial volume at the wall)
CFD_MRI_like    : mock MRI of the CFD (phase within +-VENC, tissue signal, resolution, noise)
Both files have the datasets, shapes, axis order [t, k, j, i], components, signs, units and
time frames of the patient file, plus fluid_fraction (and image_matrix/image_origin).
Use them exactly like the patient file (e.g. in the Part 2 cap pipeline) for a 1-to-1 comparison.

01_Voxelisation/   which voxels lie in the CFD fluid; mesh volume vs voxel volume
02_Time/           CFD file times, MRI frame times and which CFD files make each frame
03_MRI_imitation/  VENC, aliasing, resolution, noise level and its source
04_Figures/        slice_check_peak.png: patient / CFD / mock on the same slice with the CFD wall
                   mean_speed_in_vessel.png: mean speed inside the CFD vessel over the cycle
run_settings.json  every setting of this run (rerun with the same settings = the same files)
""")
    print(f"\nDone in {time.time() - t_start:.0f} s. Output: {out_root}")
    for kind, p in outputs.items():
        print(f"  {kind:5s}: {p}")
    return out_root


if __name__ == "__main__":
    main()