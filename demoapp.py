import os
import tempfile
import numpy as np
import pandas as pd
import streamlit as st
from stl import mesh
import plotly.graph_objects as go

# --- Page Setup ---
st.set_page_config(page_title="3D STL Surface & Piston Array Controller", layout="wide")
st.title("🚗⚙️ 3D STL Surface Inspector & Piston Machine Controller")

# Unit conversion factors relative to 1 meter
UNIT_TO_METERS = {
    "nm": 1e-9,
    "mm": 1e-3,
    "cm": 1e-2,
    "m": 1.0,
}


def convert_units(values, from_unit: str, to_unit: str):
    """Converts scalar or numpy array values between nm, mm, cm, and m."""
    if from_unit == to_unit:
        return values
    factor = UNIT_TO_METERS[from_unit] / UNIT_TO_METERS[to_unit]
    return values * factor


def generate_demo_wavy_stl() -> mesh.Mesh:
    """Generates a wavy 3D surface STL in memory for instant testing."""
    x = np.linspace(0, 20, 50)
    y = np.linspace(0, 20, 50)
    xv, yv = np.meshgrid(x, y)
    zv = 10.0 + 3.5 * np.sin(0.45 * xv) * np.cos(0.45 * yv) + 1.8 * np.sin(0.8 * xv + 0.3 * yv)

    triangles = []
    rows, cols = xv.shape
    for r in range(rows - 1):
        for c in range(cols - 1):
            p1 = [xv[r, c], yv[r, c], zv[r, c]]
            p2 = [xv[r + 1, c], yv[r + 1, c], zv[r + 1, c]]
            p3 = [xv[r, c + 1], yv[r, c + 1], zv[r, c + 1]]
            p4 = [xv[r + 1, c + 1], yv[r + 1, c + 1], zv[r + 1, c + 1]]
            triangles.append([p1, p2, p3])
            triangles.append([p2, p4, p3])

    data = np.zeros(len(triangles), dtype=mesh.Mesh.dtype)
    data["vectors"] = np.array(triangles)
    return mesh.Mesh(data)


def transform_axes_and_rotation(
    vectors: np.ndarray,
    axis_map: tuple[str, str, str],
    flips: tuple[bool, bool, bool],
    rot_deg: tuple[float, float, float],
) -> np.ndarray:
    """Remaps/inverts coordinate axes (محاور) and rotates the STL mesh in 3D."""
    idx_lookup = {"X": 0, "Y": 1, "Z": 2}
    out = np.empty_like(vectors)

    for out_i, (src_axis, do_flip) in enumerate(zip(axis_map, flips)):
        comp = vectors[:, :, idx_lookup[src_axis]]
        out[:, :, out_i] = -comp if do_flip else comp

    rx, ry, rz = np.deg2rad(rot_deg)
    if abs(rx) > 1e-9 or abs(ry) > 1e-9 or abs(rz) > 1e-9:
        center = out.reshape(-1, 3).mean(axis=0)
        shifted = out - center

        cx, sx = np.cos(rx), np.sin(rx)
        cy, sy = np.cos(ry), np.sin(ry)
        cz, sz = np.cos(rz), np.sin(rz)

        mat_x = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
        mat_y = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
        mat_z = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])

        rot_mat = mat_z @ mat_y @ mat_x
        out = (shifted @ rot_mat.T) + center

    return out


def compute_unit_normals(vectors: np.ndarray) -> np.ndarray:
    """Recomputes unit face normals after any axis swap, flip, or rotation."""
    v1 = vectors[:, 1] - vectors[:, 0]
    v2 = vectors[:, 2] - vectors[:, 0]
    cross_prod = np.cross(v1, v2)
    norms = np.linalg.norm(cross_prod, axis=1, keepdims=True)
    return np.divide(cross_prod, norms, out=np.zeros_like(cross_prod), where=norms > 1e-12)


def compute_realistic_vertex_colors(
    vectors: np.ndarray,
    normals: np.ndarray,
    finish_mode: str,
    body_hex: str = "#F4F6F9",
    accent_hex: str = "#16181D",
) -> np.ndarray:
    """
    Assigns realistic automotive/CAD colors to vertices without any heatmap:
    - Detects recessed grilles/air intakes and outer side flanks -> painted black/accent
    - Main sculpted exterior body -> painted crisp pearl white (or chosen body color)
    """
    n_tris = len(vectors)
    verts = vectors.reshape(-1, 3)

    if finish_mode == "Solid Pearl White":
        return np.full(len(verts), "#F4F6F9", dtype=object)
    if finish_mode == "Matte Black / Carbon":
        return np.full(len(verts), "#1E2128", dtype=object)

    vx, vy, vz = verts[:, 0], verts[:, 1], verts[:, 2]
    min_x, max_x = float(np.min(vx)), float(np.max(vx))
    min_y, max_y = float(np.min(vy)), float(np.max(vy))
    min_z, max_z = float(np.min(vz)), float(np.max(vz))

    span_x = max(max_x - min_x, 1e-9)
    span_y = max(max_y - min_y, 1e-9)
    span_z = max(max_z - min_z, 1e-9)
    mid_x = 0.5 * (min_x + max_x)

    # 1. Detect outer side flanks / wing tips & steep side-facing walls
    tri_nx = np.repeat(np.abs(normals[:, 0]), 3)
    outer_side_mask = (np.abs(vx - mid_x) > 0.435 * span_x) | (tri_nx > 0.68)

    # 2. Detect recessed pockets (such as front lower grille and side air intakes)
    grid_n = 28
    gx_idx = np.clip(((vx - min_x) / span_x * (grid_n - 1)).astype(int), 0, grid_n - 1)
    gy_idx = np.clip(((vy - min_y) / span_y * (grid_n - 1)).astype(int), 0, grid_n - 1)

    cell_max_z = np.full((grid_n, grid_n), -np.inf)
    np.maximum.at(cell_max_z, (gy_idx, gx_idx), vz)

    # Smooth local upper envelope across 3x3 neighbor cells
    padded = np.pad(cell_max_z, 1, mode="edge")
    local_env = np.maximum.reduce([
        padded[:-2, :-2], padded[:-2, 1:-1], padded[:-2, 2:],
        padded[1:-1, :-2], padded[1:-1, 1:-1], padded[1:-1, 2:],
        padded[2:, :-2], padded[2:, 1:-1], padded[2:, 2:],
    ])
    recess_depth = local_env[gy_idx, gx_idx] - vz
    recess_mask = recess_depth > (0.065 * span_z)

    dark_mask = outer_side_mask | recess_mask
    colors = np.where(dark_mask, accent_hex, body_hex)
    return colors


def calculate_surface_area(vectors: np.ndarray, normals: np.ndarray, top_surface_only: bool = False) -> float:
    """Calculates true 3D surface area from triangle vectors."""
    if top_surface_only:
        upward_mask = normals[:, 2] > 0.01
        vectors = vectors[upward_mask]

    if len(vectors) == 0:
        return 0.0

    v1 = vectors[:, 1] - vectors[:, 0]
    v2 = vectors[:, 2] - vectors[:, 0]
    cross_prod = np.cross(v1, v2)
    return float(np.sum(0.5 * np.linalg.norm(cross_prod, axis=1)))


def sample_surface_z(vectors: np.ndarray, query_xy: np.ndarray, grid_res: int = 45) -> np.ndarray:
    """
    Fast spatial-bucketed barycentric interpolation to find exact top surface Z
    at arbitrary (X, Y) coordinates (handles 500,000+ pistons in milliseconds).
    Returns NaN where (X, Y) lies outside the STL footprint.
    """
    n_queries = len(query_xy)
    z_out = np.full(n_queries, np.nan, dtype=float)
    if len(vectors) == 0 or n_queries == 0:
        return z_out

    tri_x = vectors[:, :, 0]
    tri_y = vectors[:, :, 1]
    tri_z = vectors[:, :, 2]

    min_x, max_x = float(np.min(tri_x)), float(np.max(tri_x))
    min_y, max_y = float(np.min(tri_y)), float(np.max(tri_y))

    qx = query_xy[:, 0]
    qy = query_xy[:, 1]
    in_bounds = (qx >= min_x - 1e-7) & (qx <= max_x + 1e-7) & (qy >= min_y - 1e-7) & (qy <= max_y + 1e-7)
    active_q_indices = np.where(in_bounds)[0]
    if len(active_q_indices) == 0:
        return z_out

    span_x = max(max_x - min_x, 1e-12)
    span_y = max(max_y - min_y, 1e-12)

    tri_min_x = np.min(tri_x, axis=1)
    tri_max_x = np.max(tri_x, axis=1)
    tri_min_y = np.min(tri_y, axis=1)
    tri_max_y = np.max(tri_y, axis=1)

    c0 = np.clip(((tri_min_x - min_x) / span_x * grid_res).astype(int), 0, grid_res - 1)
    c1 = np.clip(((tri_max_x - min_x) / span_x * grid_res).astype(int), 0, grid_res - 1)
    r0 = np.clip(((tri_min_y - min_y) / span_y * grid_res).astype(int), 0, grid_res - 1)
    r1 = np.clip(((tri_max_y - min_y) / span_y * grid_res).astype(int), 0, grid_res - 1)

    buckets = {}
    for t_idx in range(len(vectors)):
        for r in range(r0[t_idx], r1[t_idx] + 1):
            for c in range(c0[t_idx], c1[t_idx] + 1):
                buckets.setdefault((r, c), []).append(t_idx)

    qc = np.clip(((qx[active_q_indices] - min_x) / span_x * grid_res).astype(int), 0, grid_res - 1)
    qr = np.clip(((qy[active_q_indices] - min_y) / span_y * grid_res).astype(int), 0, grid_res - 1)

    q_buckets = {}
    for local_i, q_idx in enumerate(active_q_indices):
        q_buckets.setdefault((int(qr[local_i]), int(qc[local_i])), []).append(q_idx)

    eps = 1e-5
    for cell, q_indices in q_buckets.items():
        t_indices = buckets.get(cell)
        if not t_indices:
            continue

        t_arr = np.array(t_indices, dtype=int)
        q_arr = np.array(q_indices, dtype=int)

        x0, y0, z0 = tri_x[t_arr, 0], tri_y[t_arr, 0], tri_z[t_arr, 0]
        x1, y1, z1 = tri_x[t_arr, 1], tri_y[t_arr, 1], tri_z[t_arr, 1]
        x2, y2, z2 = tri_x[t_arr, 2], tri_y[t_arr, 2], tri_z[t_arr, 2]

        denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        valid_tri = np.abs(denom) > 1e-14
        if not np.any(valid_tri):
            continue

        x0, y0, z0 = x0[valid_tri], y0[valid_tri], z0[valid_tri]
        x1, y1, z1 = x1[valid_tri], y1[valid_tri], z1[valid_tri]
        x2, y2, z2 = x2[valid_tri], y2[valid_tri], z2[valid_tri]
        denom = denom[valid_tri]

        px = qx[q_arr][:, None]
        py = qy[q_arr][:, None]

        w0 = ((y1 - y2) * (px - x2) + (x2 - x1) * (py - y2)) / denom
        w1 = ((y2 - y0) * (px - x2) + (x0 - x2) * (py - y2)) / denom
        w2 = 1.0 - w0 - w1

        inside = (w0 >= -eps) & (w1 >= -eps) & (w2 >= -eps)
        z_vals = np.where(inside, w0 * z0 + w1 * z1 + w2 * z2, -np.inf)
        max_z_per_q = np.max(z_vals, axis=1)

        hit_mask = np.isfinite(max_z_per_q)
        z_out[q_arr[hit_mask]] = max_z_per_q[hit_mask]

    return z_out


def parse_piston_search(search_str: str) -> set:
    """Parses queries like '10', '10, 25, 400', or '100-150' into a set of integer IDs."""
    ids = set()
    for part in search_str.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            bounds = part.split("-", 1)
            if bounds[0].strip().isdigit() and bounds[1].strip().isdigit():
                start_i, end_i = int(bounds[0].strip()), int(bounds[1].strip())
                lo, hi = min(start_i, end_i), max(start_i, end_i)
                if hi - lo <= 100000:
                    ids.update(range(lo, hi + 1))
        elif part.isdigit():
            ids.add(int(part))
    return ids


# --- Session State Init ---
DEFAULT_STATES = {
    "custom_points": [],
    "selected_point": None,
    "ax_x": "X",
    "ax_y": "Y",
    "ax_z": "Z",
    "flip_x": False,
    "flip_y": False,
    "flip_z": False,
    "rot_x": 0.0,
    "rot_y": 0.0,
    "rot_z": 0.0,
    "shift_x": 0.0,
    "shift_y": 0.0,
    "shift_z": 0.0,
    "cam_preset": "3D Isometric",
    "cam_trigger": 0,
}
for k, v in DEFAULT_STATES.items():
    if k not in st.session_state:
        st.session_state[k] = v


# --- Callbacks for Axes & Position Snapping ---
def reset_axes_cb():
    st.session_state["ax_x"] = "X"
    st.session_state["ax_y"] = "Y"
    st.session_state["ax_z"] = "Z"
    st.session_state["flip_x"] = False
    st.session_state["flip_y"] = False
    st.session_state["flip_z"] = False
    st.session_state["rot_x"] = 0.0
    st.session_state["rot_y"] = 0.0
    st.session_state["rot_z"] = 0.0


def swap_yz_cb():
    st.session_state["ax_x"] = "X"
    st.session_state["ax_y"] = "Z"
    st.session_state["ax_z"] = "Y"


def flip_z_cb():
    st.session_state["flip_z"] = not st.session_state["flip_z"]


def snap_min_axis_cb(axis_key: str, current_min: float):
    st.session_state[axis_key] = round(-current_min, 5)


def zero_all_axes_cb(cur_min_x: float, cur_min_y: float, cur_min_z: float):
    st.session_state["shift_x"] = round(-cur_min_x, 5)
    st.session_state["shift_y"] = round(-cur_min_y, 5)
    st.session_state["shift_z"] = round(-cur_min_z, 5)


def reset_shift_cb():
    st.session_state["shift_x"] = 0.0
    st.session_state["shift_y"] = 0.0
    st.session_state["shift_z"] = 0.0


def set_camera_cb(preset_name: str):
    st.session_state["cam_preset"] = preset_name
    st.session_state["cam_trigger"] += 1


# --- Sidebar Controls ---
with st.sidebar:
    st.header("📂 1. Load Part / Surface (.STL)")
    uploaded_file = st.file_uploader("Upload an .STL file (e.g. car bumper)", type=["stl"])

    st.header("📏 2. Units")
    unit_options = ["nm", "mm", "cm", "m"]
    stl_unit = st.selectbox("STL File Units (Input)", unit_options, index=1)
    work_unit = st.selectbox("Display & Machine Units (Output)", unit_options, index=1)

    # --- 3. Part Finish / Actual Surface Colors (No Heatmap) ---
    with st.expander("🎨 3. Part Finish & Colors (No Heatmap)", expanded=True):
        finish_mode = st.selectbox(
            "Surface Finish",
            [
                "White Body + Black Grilles & Sides",
                "Solid Pearl White",
                "Matte Black / Carbon",
                "Custom Two-Tone",
            ],
        )
        if finish_mode == "Custom Two-Tone":
            cc1, cc2 = st.columns(2)
            body_color = cc1.color_picker("Main Body", "#F4F6F9")
            accent_color = cc2.color_picker("Sides / Grilles", "#16181D")
        else:
            body_color = "#F4F6F9"
            accent_color = "#16181D"

    # --- 4. Axes Orientation (محاور) ---
    with st.expander("🧭 4. Axes Orientation (تغيير المحاور)", expanded=False):
        st.caption("Remap, flip, or rotate which STL axis acts as X, Y, and Z (Height):")
        a1, a2, a3 = st.columns(3)
        ax_x = a1.selectbox("New X", ["X", "Y", "Z"], key="ax_x")
        ax_y = a2.selectbox("New Y", ["X", "Y", "Z"], key="ax_y")
        ax_z = a3.selectbox("New Z (Up)", ["X", "Y", "Z"], key="ax_z")

        f1, f2, f3 = st.columns(3)
        flip_x = f1.checkbox("Flip -X", key="flip_x")
        flip_y = f2.checkbox("Flip -Y", key="flip_y")
        flip_z = f3.checkbox("Flip -Z", key="flip_z")

        q1, q2, q3 = st.columns(3)
        q1.button("Swap Y↔Z", on_click=swap_yz_cb, use_container_width=True)
        q2.button("Flip ±Z", on_click=flip_z_cb, use_container_width=True)
        q3.button("Reset", on_click=reset_axes_cb, use_container_width=True)

        r1, r2, r3 = st.columns(3)
        rot_x = r1.number_input("Rot X°", step=15.0, format="%.1f", key="rot_x")
        rot_y = r2.number_input("Rot Y°", step=15.0, format="%.1f", key="rot_y")
        rot_z = r3.number_input("Rot Z°", step=15.0, format="%.1f", key="rot_z")

        if len({ax_x, ax_y, ax_z}) < 3:
            st.warning("⚠️ Two axes point to the same source axis—the model will look flat!")

    # --- 5. Scale / Resize Dimensions ---
    with st.expander("📐 5. Resize Part Dimensions", expanded=False):
        custom_scale_on = st.checkbox(
            "Enable Custom X / Y / Z Size",
            value=False,
            help="Stretch the STL object to fit exact physical X, Y, Z dimensions.",
        )

# --- Load Mesh & Convert Units ---
if uploaded_file is not None:
    if st.session_state.get("last_file") != uploaded_file.name:
        st.session_state["last_file"] = uploaded_file.name
        st.session_state["selected_point"] = None
        st.session_state["custom_points"] = []

    with tempfile.NamedTemporaryFile(delete=False, suffix=".stl") as tmp:
        tmp.write(uploaded_file.getvalue())
        tmp_path = tmp.name

    try:
        raw_mesh = mesh.Mesh.from_file(tmp_path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
else:
    st.info("👋 Showing built-in **wavy demo surface**. Upload your `camry_2024_front_bumper.stl` in the sidebar!")
    raw_mesh = generate_demo_wavy_stl()

# Step A: Convert to work_unit + Apply Axes (محاور) & Rotation
vectors_unit = convert_units(raw_mesh.vectors.astype(float), stl_unit, work_unit)
vectors_unit = transform_axes_and_rotation(
    vectors_unit,
    axis_map=(ax_x, ax_y, ax_z),
    flips=(flip_x, flip_y, flip_z),
    rot_deg=(rot_x, rot_y, rot_z),
)

# Step B: Optional Dimension Resize
raw_min_x, raw_max_x = float(np.min(vectors_unit[:, :, 0])), float(np.max(vectors_unit[:, :, 0]))
raw_min_y, raw_max_y = float(np.min(vectors_unit[:, :, 1])), float(np.max(vectors_unit[:, :, 1]))
raw_min_z, raw_max_z = float(np.min(vectors_unit[:, :, 2])), float(np.max(vectors_unit[:, :, 2]))

if custom_scale_on:
    with st.sidebar:
        target_len_x = st.number_input(
            f"Part Width X ({work_unit})", min_value=0.0001, value=max(raw_max_x - raw_min_x, 1.0), format="%.4f"
        )
        target_len_y = st.number_input(
            f"Part Depth Y ({work_unit})", min_value=0.0001, value=max(raw_max_y - raw_min_y, 1.0), format="%.4f"
        )
        target_span_z = st.number_input(
            f"Part Height Span Z ({work_unit})", min_value=0.0001, value=max(raw_max_z - raw_min_z, 1.0), format="%.4f"
        )

    sx = target_len_x / max(raw_max_x - raw_min_x, 1e-12)
    sy = target_len_y / max(raw_max_y - raw_min_y, 1e-12)
    sz = target_span_z / max(raw_max_z - raw_min_z, 1e-12)

    vectors_unit[:, :, 0] = raw_min_x + (vectors_unit[:, :, 0] - raw_min_x) * sx
    vectors_unit[:, :, 1] = raw_min_y + (vectors_unit[:, :, 1] - raw_min_y) * sy
    vectors_unit[:, :, 2] = raw_min_z + (vectors_unit[:, :, 2] - raw_min_z) * sz

pre_min_x, pre_max_x = float(np.min(vectors_unit[:, :, 0])), float(np.max(vectors_unit[:, :, 0]))
pre_min_y, pre_max_y = float(np.min(vectors_unit[:, :, 1])), float(np.max(vectors_unit[:, :, 1]))
pre_min_z, pre_max_z = float(np.min(vectors_unit[:, :, 2])), float(np.max(vectors_unit[:, :, 2]))

# --- 6. Move / Shift STL Position (e.g. Move tip from X=9 to X=0) ---
with st.sidebar:
    with st.expander("🚚 6. Move STL Position (ΔX, ΔY, ΔZ)", expanded=True):
        st.caption(
            f"Before move: X starts at `{pre_min_x:.3f}`, Y at `{pre_min_y:.3f}`, Z at `{pre_min_z:.3f}` {work_unit}"
        )
        s1, s2, s3 = st.columns(3)
        shift_x = s1.number_input("Move ΔX", step=1.0, format="%.4f", key="shift_x")
        shift_y = s2.number_input("Move ΔY", step=1.0, format="%.4f", key="shift_y")
        shift_z = s3.number_input("Move ΔZ", step=1.0, format="%.4f", key="shift_z")

        b_x, b_y, b_z = st.columns(3)
        b_x.button(
            "Min X → 0",
            on_click=snap_min_axis_cb,
            args=("shift_x", pre_min_x),
            use_container_width=True,
        )
        b_y.button(
            "Min Y → 0",
            on_click=snap_min_axis_cb,
            args=("shift_y", pre_min_y),
            use_container_width=True,
        )
        b_z.button(
            "Min Z → 0",
            on_click=snap_min_axis_cb,
            args=("shift_z", pre_min_z),
            use_container_width=True,
        )

        z1, z2 = st.columns(2)
        z1.button(
            "🎯 Zero All (0,0,0)",
            on_click=zero_all_axes_cb,
            args=(pre_min_x, pre_min_y, pre_min_z),
            use_container_width=True,
        )
        z2.button("Reset Move", on_click=reset_shift_cb, use_container_width=True)

    st.header("👁️ 7. View, Area & Ground")
    true_aspect = st.checkbox(
        "True 1:1 physical 3D proportions",
        value=True,
        help="Shows true physical proportions of your bumper. Uncheck if extreme dimensions look thin.",
    )
    show_axes_triad = st.checkbox("Show 3D Axes Arrows (محاور X, Y, Z)", value=True)
    top_only = st.checkbox(
        "Top surface area only (+Z faces)",
        value=False,
        help="Turn ON if your STL is a solid block and you only want upward-facing triangles.",
    )
    ground_mode = st.radio(
        "Where is the ground?",
        ["Z = 0 (Standard origin)", "Lowest point of STL", "Custom Z height"],
    )

# Step C: Apply Translation Shift (ΔX, ΔY, ΔZ)
vectors_unit[:, :, 0] += shift_x
vectors_unit[:, :, 1] += shift_y
vectors_unit[:, :, 2] += shift_z

normals = compute_unit_normals(vectors_unit)
vertex_colors = compute_realistic_vertex_colors(
    vectors_unit, normals, finish_mode=finish_mode, body_hex=body_color, accent_hex=accent_color
)

min_x, max_x = float(np.min(vectors_unit[:, :, 0])), float(np.max(vectors_unit[:, :, 0]))
min_y, max_y = float(np.min(vectors_unit[:, :, 1])), float(np.max(vectors_unit[:, :, 1]))
min_z, max_z = float(np.min(vectors_unit[:, :, 2])), float(np.max(vectors_unit[:, :, 2]))
part_size_x = max_x - min_x
part_size_y = max_y - min_y

if ground_mode == "Z = 0 (Standard origin)":
    ground_z = 0.0
elif ground_mode == "Lowest point of STL":
    ground_z = min_z
else:
    ground_z = st.sidebar.number_input(f"Custom Ground Z ({work_unit})", value=0.0, step=1.0, format="%.4f")

total_area = calculate_surface_area(vectors_unit, normals, top_surface_only=top_only)

# --- Two Main Tabs ---
tab_inspector, tab_pistons = st.tabs(["🚗 3D Surface, Inside View & Custom X/Y/Z", "🏭 Room-Sized Piston Machine & Code"])

# ==============================================================================
# TAB 1: 3D SURFACE, CAMERA POSITIONS & CUSTOM X, Y, Z POINTS
# ==============================================================================
with tab_inspector:
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Surface Area", f"{total_area:,.3f} {work_unit}²")
    col2.metric("X Bounds (Tip → Tip)", f"{min_x:,.2f} → {max_x:,.2f} {work_unit}")
    col3.metric("Y / Z Bounds", f"Y: {min_y:,.1f}→{max_y:,.1f} | Z: {min_z:,.1f}→{max_z:,.1f}")

    selected_pt = st.session_state.get("selected_point")
    if selected_pt is not None:
        px, py, pz = selected_pt
        col4.metric(
            "🎯 Height to Ground",
            f"{abs(pz - ground_z):,.4f} {work_unit}",
            delta=f"Z = {pz:,.3f} {work_unit}",
        )
    else:
        col4.metric("🎯 Height to Ground", "Hover anywhere on 3D model 👇")

    # --- Camera Quick-Snap Buttons (One-Shot so they never lock your mouse!) ---
    st.caption("🎥 **Quick Camera Angles** (or drag freely in 3D with left mouse button, right-click drag to pan, scroll to zoom):")
    cam_cols = st.columns(6)
    cam_buttons = [
        ("🎥 3D Isometric", "3D Isometric"),
        ("🔍 Inside Cavity", "Inside / Concave View"),
        ("⬇️ Underside", "Bottom / Underside"),
        ("⬆️ Top View", "Top View"),
        ("🚗 Front View", "Front View"),
        ("📐 Side View", "Side View"),
    ]
    for b_col, (b_label, b_key) in zip(cam_cols, cam_buttons):
        b_col.button(b_label, on_click=set_camera_cb, args=(b_key,), use_container_width=True)

    opt_c1, opt_c2, opt_c3 = st.columns([1.4, 1.0, 0.8])
    interaction_mode = opt_c1.radio(
        "Mouse Mode",
        [
            "🔄 3D Free Orbit (Smooth Rotate & Zoom)",
            "🎯 Click-to-Pin Laser Height",
        ],
        horizontal=True,
    )
    surface_opacity = opt_c2.slider("Opacity (X-Ray Inside View)", min_value=0.20, max_value=1.0, value=1.0, step=0.05)
    show_wireframe = opt_c3.checkbox("Wireframe", value=False)

    CAMERA_VIEWS = {
        "3D Isometric": dict(eye=dict(x=1.45, y=-1.55, z=1.15), up=dict(x=0, y=0, z=1)),
        "Inside / Concave View": dict(eye=dict(x=0.0, y=-1.25, z=-1.45), up=dict(x=0, y=0, z=1)),
        "Bottom / Underside": dict(eye=dict(x=0.0, y=0.01, z=-2.2), up=dict(x=0, y=1, z=0)),
        "Top View": dict(eye=dict(x=0.0, y=-0.01, z=2.2), up=dict(x=0, y=1, z=0)),
        "Front View": dict(eye=dict(x=0.0, y=-2.2, z=0.2), up=dict(x=0, y=0, z=1)),
        "Side View": dict(eye=dict(x=2.2, y=0.0, z=0.2), up=dict(x=0, y=0, z=1)),
    }

    # --- Custom X, Y, Z Point Input Section ---
    with st.expander("📍 Add Custom (X, Y, Z) Points & Measure Height to Ground", expanded=False):
        c1, c2, c3, c4, c5 = st.columns([1.2, 1.2, 1.2, 1.6, 1.2])
        in_x = c1.number_input(f"Custom X ({work_unit})", value=round((min_x + max_x) / 2, 4), format="%.4f")
        in_y = c2.number_input(f"Custom Y ({work_unit})", value=round((min_y + max_y) / 2, 4), format="%.4f")
        snap_to_stl = c4.checkbox(
            "Snap Z to STL surface at (X, Y)",
            value=True,
            help="Uncheck if you want to type your own custom Z height manually.",
        )

        if snap_to_stl:
            sampled = sample_surface_z(vectors_unit, np.array([[in_x, in_y]]))[0]
            if np.isnan(sampled):
                c3.warning("Outside STL X/Y")
                in_z = ground_z
            else:
                in_z = float(sampled)
                c3.number_input(f"Surface Z ({work_unit})", value=round(in_z, 5), format="%.5f", disabled=True)
        else:
            in_z = c3.number_input(f"Custom Z ({work_unit})", value=round(max_z, 4), format="%.4f")

        with c5:
            st.write("")
            st.write("")
            if st.button("➕ Plot Point", use_container_width=True):
                st.session_state["custom_points"].append(
                    {
                        "X": round(in_x, 5),
                        "Y": round(in_y, 5),
                        "Z": round(in_z, 5),
                        "Height to Ground": round(abs(in_z - ground_z), 5),
                        "Unit": work_unit,
                        "Mode": "STL Surface" if snap_to_stl else "Manual X,Y,Z",
                    }
                )
                st.session_state["selected_point"] = (in_x, in_y, in_z)

        if st.session_state["custom_points"]:
            for pt in st.session_state["custom_points"]:
                pt["Height to Ground"] = round(abs(pt["Z"] - ground_z), 5)
                pt["Unit"] = work_unit

            cp_col1, cp_col2 = st.columns([5, 1])
            cp_col1.dataframe(pd.DataFrame(st.session_state["custom_points"]), use_container_width=True, hide_index=True)
            if cp_col2.button("🗑️ Clear Points", use_container_width=True):
                st.session_state["custom_points"] = []
                st.rerun()

    # --- Build Realistic 3D Mesh Plot (Zero Heatmap, Zero Dot Clutter) ---
    verts = vectors_unit.reshape(-1, 3)
    vert_heights = np.abs(verts[:, 2] - ground_z)
    i_idx = np.arange(0, len(verts), 3)
    j_idx = i_idx + 1
    k_idx = i_idx + 2

    fig = go.Figure()

    # 1. Realistic White & Black Shaded Surface Mesh (with direct hover height readout)
    fig.add_trace(
        go.Mesh3d(
            x=verts[:, 0],
            y=verts[:, 1],
            z=verts[:, 2],
            i=i_idx,
            j=j_idx,
            k=k_idx,
            vertexcolor=vertex_colors,
            opacity=surface_opacity,
            flatshading=False,
            lighting=dict(ambient=0.52, diffuse=0.88, specular=0.35, roughness=0.45, fresnel=0.2),
            lightposition=dict(x=100, y=-200, z=300),
            customdata=vert_heights,
            hovertemplate=(
                f"<b>X:</b> %{{x:.3f}} {work_unit}<br>"
                f"<b>Y:</b> %{{y:.3f}} {work_unit}<br>"
                f"<b>Z:</b> %{{z:.3f}} {work_unit}<br>"
                f"<b>Height to Ground:</b> %{{customdata:.3f}} {work_unit}<extra></extra>"
            ),
            name="STL Part",
        )
    )

    # Optional Wireframe Overlay
    if show_wireframe:
        step_tri = max(1, len(vectors_unit) // 4500)
        sub_tris = vectors_unit[::step_tri]
        wx = np.column_stack([sub_tris[:, 0, 0], sub_tris[:, 1, 0], sub_tris[:, 2, 0], sub_tris[:, 0, 0], np.full(len(sub_tris), np.nan)]).ravel()
        wy = np.column_stack([sub_tris[:, 0, 1], sub_tris[:, 1, 1], sub_tris[:, 2, 1], sub_tris[:, 0, 1], np.full(len(sub_tris), np.nan)]).ravel()
        wz = np.column_stack([sub_tris[:, 0, 2], sub_tris[:, 1, 2], sub_tris[:, 2, 2], sub_tris[:, 0, 2], np.full(len(sub_tris), np.nan)]).ravel()
        fig.add_trace(
            go.Scatter3d(
                x=wx,
                y=wy,
                z=wz,
                mode="lines",
                line=dict(color="rgba(120, 130, 145, 0.35)", width=1),
                hoverinfo="skip",
                name="Wireframe",
            )
        )

    # 2. Visual 3D Coordinate Axes Triad (محاور) at Origin (0,0,0)
    if show_axes_triad:
        axis_len = max(part_size_x, part_size_y, max_z - min_z, 1.0) * 0.22
        axes_specs = [
            ("X Axis", [0, axis_len], [0, 0], [0, 0], "#EF4444"),
            ("Y Axis", [0, 0], [0, axis_len], [0, 0], "#22C55E"),
            ("Z Axis", [0, 0], [0, 0], [0, axis_len], "#3B82F6"),
        ]
        for ax_label, ax_xs, ax_ys, ax_zs, ax_color in axes_specs:
            fig.add_trace(
                go.Scatter3d(
                    x=ax_xs,
                    y=ax_ys,
                    z=ax_zs,
                    mode="lines+text",
                    line=dict(color=ax_color, width=6),
                    text=["", f"+{ax_label[0]}"],
                    textposition="top center",
                    textfont=dict(color=ax_color, size=13),
                    hoverinfo="skip",
                    name=ax_label,
                )
            )

    # 3. Plot All Custom X, Y, Z Points + Drop Lines
    for idx_cp, cp in enumerate(st.session_state["custom_points"], start=1):
        cx, cy, cz = cp["X"], cp["Y"], cp["Z"]
        fig.add_trace(
            go.Scatter3d(
                x=[cx, cx],
                y=[cy, cy],
                z=[cz, ground_z],
                mode="lines+markers",
                line=dict(color="#F97316", width=5),
                marker=dict(size=6, color="#F97316", symbol="circle"),
                name=f"Custom #{idx_cp} (H={abs(cz - ground_z):.3f} {work_unit})",
            )
        )

    # 4. Highlight Active Pinned Point
    if selected_pt is not None:
        px, py, pz = selected_pt
        fig.add_trace(
            go.Scatter3d(
                x=[px],
                y=[py],
                z=[pz],
                mode="markers",
                marker=dict(size=8, color="#EF4444", symbol="diamond"),
                name="Pinned Point",
            )
        )
        fig.add_trace(
            go.Scatter3d(
                x=[px, px],
                y=[py, py],
                z=[pz, ground_z],
                mode="lines+markers",
                line=dict(color="#EF4444", width=6),
                marker=dict(size=4, color="#EF4444"),
                name=f"Height = {abs(pz - ground_z):.4f} {work_unit}",
            )
        )

    # Apply preset camera only when a camera button was clicked (never fights manual rotation!)
    active_cam = CAMERA_VIEWS[st.session_state["cam_preset"]]
    fig.update_layout(
        height=650,
        margin=dict(l=0, r=0, t=20, b=0),
        uirevision=f"cam_v_{st.session_state['cam_trigger']}",
        scene=dict(
            dragmode="orbit",
            xaxis_title=f"X ({work_unit})",
            yaxis_title=f"Y ({work_unit})",
            zaxis_title=f"Z ({work_unit})",
            aspectmode="data" if true_aspect else "cube",
            camera=active_cam,
        ),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0),
    )

    plot_cfg = {"scrollZoom": True, "displayModeBar": True}

    if interaction_mode.startswith("🎯"):
        event = st.plotly_chart(
            fig,
            use_container_width=True,
            config=plot_cfg,
            on_select="rerun",
            selection_mode="points",
            key="stl_3d_pin_viewer",
        )
        if event and event.selection and event.selection.points:
            pt_info = event.selection.points[0]
            if "x" in pt_info and "y" in pt_info and "z" in pt_info:
                new_pt = (float(pt_info["x"]), float(pt_info["y"]), float(pt_info["z"]))
                if st.session_state.get("selected_point") != new_pt:
                    st.session_state["selected_point"] = new_pt
                    st.rerun()
    else:
        st.plotly_chart(
            fig,
            use_container_width=True,
            config=plot_cfg,
            key="stl_3d_orbit_viewer",
        )

# ==============================================================================
# TAB 2: ROOM-SIZED PISTON MACHINE & CAR BUMPER FORMING (NO HEATMAP)
# ==============================================================================
with tab_pistons:
    st.subheader("🏭 Room-Sized Machine Bed & Part Forming Setup")
    st.caption(
        f"Uses your current transformed/moved STL coordinates (`X: {min_x:.2f}→{max_x:.2f}`, `Y: {min_y:.2f}→{max_y:.2f} {work_unit}`)."
    )

    bed_col1, bed_col2 = st.columns([1.4, 2.6])
    bed_mode = bed_col1.radio(
        "Machine Bed Footprint",
        [
            "Room-Sized / Custom Machine Bed",
            "Auto-Fit Bed to STL Part",
        ],
    )

    if bed_mode == "Room-Sized / Custom Machine Bed":
        default_bed_x = round(max(float(convert_units(4000.0, "mm", work_unit)), max_x + 200.0, part_size_x * 1.5), 4)
        default_bed_y = round(max(float(convert_units(3000.0, "mm", work_unit)), max_y + 200.0, part_size_y * 1.5), 4)

        b1, b2, b3 = bed_col2.columns(3)
        bed_width_x = b1.number_input(
            f"Machine Bed Width X ({work_unit})",
            min_value=0.0001,
            value=default_bed_x,
            format="%.3f",
            key=f"bed_x_{work_unit}",
        )
        bed_depth_y = b2.number_input(
            f"Machine Bed Depth Y ({work_unit})",
            min_value=0.0001,
            value=default_bed_y,
            format="%.3f",
            key=f"bed_y_{work_unit}",
        )
        place_mode = b3.selectbox(
            "Part Position on Bed",
            [
                "Keep STL's Exact (X, Y) Coordinates",
                "Center on Bed",
                "Custom X / Y Offset",
            ],
        )

        bed_min_x, bed_max_x = 0.0, bed_width_x
        bed_min_y, bed_max_y = 0.0, bed_depth_y

        if place_mode == "Keep STL's Exact (X, Y) Coordinates":
            bed_shift_x, bed_shift_y = 0.0, 0.0
        elif place_mode == "Center on Bed":
            bed_shift_x = ((bed_width_x - part_size_x) / 2.0) - min_x
            bed_shift_y = ((bed_depth_y - part_size_y) / 2.0) - min_y
        else:
            o1, o2 = bed_col2.columns(2)
            offset_x = o1.number_input(f"Part Start X on Bed ({work_unit})", value=round(max((bed_width_x - part_size_x) / 2.0, 0.0), 3))
            offset_y = o2.number_input(f"Part Start Y on Bed ({work_unit})", value=round(max((bed_depth_y - part_size_y) / 2.0, 0.0), 3))
            bed_shift_x = offset_x - min_x
            bed_shift_y = offset_y - min_y
    else:
        bed_min_x, bed_max_x = min_x, max_x
        bed_min_y, bed_max_y = min_y, max_y
        bed_width_x = part_size_x
        bed_depth_y = part_size_y
        bed_shift_x, bed_shift_y = 0.0, 0.0
        bed_col2.info(f"Machine bed matches STL part exactly: **{bed_width_x:,.3f} × {bed_depth_y:,.3f} {work_unit}**")

    bed_vectors = vectors_unit.copy()
    bed_vectors[:, :, 0] += bed_shift_x
    bed_vectors[:, :, 1] += bed_shift_y
    part_bed_min_x, part_bed_max_x = min_x + bed_shift_x, max_x + bed_shift_x
    part_bed_min_y, part_bed_max_y = min_y + bed_shift_y, max_y + bed_shift_y

    st.markdown("#### 🔩 Piston Density & Stroke Limits")
    d_mode_col, d_cfg_col = st.columns([1.4, 2.6])
    density_mode = d_mode_col.radio(
        "How to Define Pistons?",
        [
            "By Piston Spacing / Pitch (Real Machine)",
            "By Total Number of Pistons",
        ],
    )

    if density_mode == "By Piston Spacing / Pitch (Real Machine)":
        default_pitch = round(max(bed_width_x / 120.0, float(convert_units(10.0, "mm", work_unit))), 4)
        sp1, sp2 = d_cfg_col.columns(2)
        pitch_val = sp1.number_input(
            f"Piston Center-to-Center Spacing ({work_unit})",
            min_value=0.0001,
            value=default_pitch,
            format="%.4f",
            key=f"pitch_{work_unit}_{bed_mode}",
        )
        cols_count = max(2, int(np.floor(bed_width_x / pitch_val)) + 1)
        rows_count = max(2, int(np.floor(bed_depth_y / pitch_val)) + 1)
        num_pistons = rows_count * cols_count
        sp2.info(
            f"Auto-calculated grid for this room:\n\n"
            f"**{rows_count:,} rows × {cols_count:,} cols = {num_pistons:,} pistons**"
        )
    else:
        tc1, tc2 = d_cfg_col.columns(2)
        num_pistons = int(
            tc1.number_input(
                "Total Number of Pistons",
                min_value=1,
                max_value=5000000,
                value=50000,
                step=5000,
            )
        )
        cols_count = int(np.ceil(np.sqrt(num_pistons * (bed_width_x / max(bed_depth_y, 1e-9)))))
        cols_count = max(1, min(cols_count, num_pistons))
        rows_count = int(np.ceil(num_pistons / cols_count))
        pitch_x = bed_width_x / max(cols_count - 1, 1)
        pitch_y = bed_depth_y / max(rows_count - 1, 1)
        tc2.info(
            f"Grid: **{rows_count:,} rows × {cols_count:,} cols**\n\n"
            f"Spacing: **{pitch_x:.3f} × {pitch_y:.3f} {work_unit}**"
        )

    if num_pistons > 1000000:
        st.error("⚠️ Over 1,000,000 pistons will slow down your browser! Increase spacing or lower the piston count under 1,000,000.")
        st.stop()

    p1, p2, p3, p4 = st.columns(4)
    start_id = int(p1.number_input("Starting Piston ID", min_value=0, max_value=10000000, value=1, step=1))
    piston_min_h = p2.number_input(
        f"Piston Lowest Height ({work_unit})",
        value=round(min_z, 4),
        format="%.4f",
        key=f"pmin_{work_unit}_{custom_scale_on}_{flip_z}",
    )
    piston_max_h = p3.number_input(
        f"Piston Max Stroke Height ({work_unit})",
        value=round(max_z, 4),
        format="%.4f",
        key=f"pmax_{work_unit}_{custom_scale_on}_{flip_z}",
    )
    step_resolution = p4.number_input(
        f"Motor Step Resolution ({work_unit}, 0 = exact)",
        min_value=0.0,
        value=0.0,
        format="%.5f",
    )

    e1, e2, e3 = st.columns([1.2, 1.5, 1.5])
    piston_speed = e1.number_input(
        f"Piston Lift Speed ({work_unit}/sec)",
        min_value=0.0001,
        value=25.0,
        format="%.3f",
    )
    code_style = e2.selectbox(
        "Machine Code Format",
        [
            "P<id>: <up> <unit>   (e.g. P10: 4.2500 mm)",
            "G0 P<id> Z<up>       (G-Code style)",
            "PISTON_<id> = <up>   (Variable assignment)",
            "<id>,<up>            (Raw CSV pairs)",
        ],
    )
    only_moving_code = e3.checkbox(
        "Only export moving pistons (Go Up > 0)",
        value=True,
    )

    if piston_max_h < piston_min_h:
        st.error("⚠️ Piston Max Stroke Height must be greater than or equal to Piston Lowest Height!")
    else:
        gx = np.linspace(bed_min_x, bed_max_x, cols_count)
        gy = np.linspace(bed_min_y, bed_max_y, rows_count)
        grid_x, grid_y = np.meshgrid(gx, gy)

        flat_x = grid_x.ravel()[:num_pistons]
        flat_y = grid_y.ravel()[:num_pistons]
        grid_rows_idx = (np.arange(num_pistons) // cols_count) + 1
        grid_cols_idx = (np.arange(num_pistons) % cols_count) + 1
        piston_ids = np.arange(start_id, start_id + num_pistons)

        raw_surface_z = sample_surface_z(bed_vectors, np.column_stack([flat_x, flat_y]))
        outside_mask = np.isnan(raw_surface_z)
        surface_z_filled = np.where(outside_mask, piston_min_h, raw_surface_z)

        clamped_z = np.clip(surface_z_filled, piston_min_h, piston_max_h)
        piston_go_up = clamped_z - piston_min_h

        if step_resolution > 0:
            piston_go_up = np.round(piston_go_up / step_resolution) * step_resolution
            piston_go_up = np.clip(piston_go_up, 0.0, piston_max_h - piston_min_h)

        under_part_count = int(np.sum(~outside_mask))
        clipped_high = surface_z_filled > piston_max_h
        clipped_low = (~outside_mask) & (surface_z_filled < piston_min_h)

        actual_tip_z = piston_min_h + piston_go_up
        rms_error = float(np.sqrt(np.mean((actual_tip_z[~outside_mask] - surface_z_filled[~outside_mask]) ** 2))) if under_part_count > 0 else 0.0
        est_form_time = float(np.max(piston_go_up)) / piston_speed

        full_grid_up = np.full(rows_count * cols_count, np.nan)
        full_grid_up[:num_pistons] = piston_go_up
        full_grid_up = full_grid_up.reshape(rows_count, cols_count)
        dy_jump = float(np.nanmax(np.abs(np.diff(full_grid_up, axis=0)))) if rows_count > 1 else 0.0
        dx_jump = float(np.nanmax(np.abs(np.diff(full_grid_up, axis=1)))) if cols_count > 1 else 0.0
        max_neighbor_jump = max(dx_jump, dy_jump)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Room Pistons", f"{num_pistons:,}")
        m2.metric("Active Forming Pistons", f"{under_part_count:,}", delta=f"{(under_part_count / num_pistons * 100):.1f}% of bed")
        m3.metric("Highest Lift Needed", f"{float(np.max(piston_go_up)):,.4f} {work_unit}")
        m4.metric("Max-Height Clipped", f"{int(np.sum(clipped_high)):,} pistons")

        e_kpi1, e_kpi2, e_kpi3 = st.columns(3)
        e_kpi1.metric("Est. Forming Time", f"{est_form_time:.2f} sec")
        e_kpi2.metric("Surface RMS Error", f"{rms_error:.5f} {work_unit}")
        e_kpi3.metric("Steepest Neighbor Jump", f"{max_neighbor_jump:.4f} {work_unit}")

        status_arr = np.where(
            outside_mask,
            "Idle (Outside Part)",
            np.where(clipped_high, "Capped at Max Height", np.where(clipped_low, "At Min Height", "Forming Part")),
        )

        df_pistons = pd.DataFrame(
            {
                "Piston ID": piston_ids,
                "Row": grid_rows_idx,
                "Col": grid_cols_idx,
                f"X ({work_unit})": np.round(flat_x, 4),
                f"Y ({work_unit})": np.round(flat_y, 4),
                f"Surface Z ({work_unit})": np.round(surface_z_filled, 5),
                f"Go Up ({work_unit})": np.round(piston_go_up, 5),
                "Status": status_arr,
            }
        )

        def format_machine_lines(sub_df: pd.DataFrame) -> str:
            ids_s = sub_df["Piston ID"].values
            ups_s = sub_df[f"Go Up ({work_unit})"].values
            if code_style.startswith("P<id>"):
                return "\n".join(f"P{pid}: {up:.5f} {work_unit}" for pid, up in zip(ids_s, ups_s))
            elif code_style.startswith("G0"):
                return "\n".join(f"G0 P{pid} Z{up:.5f}" for pid, up in zip(ids_s, ups_s))
            elif code_style.startswith("PISTON_"):
                return "\n".join(f"PISTON_{pid} = {up:.5f}" for pid, up in zip(ids_s, ups_s))
            else:
                return "\n".join(f"{pid},{up:.5f}" for pid, up in zip(ids_s, ups_s))

        # --- Visual Simulators (2D CAD Footprint + 3D Piston Pin-Bed, NO Heatmap) ---
        v_col1, v_col2 = st.columns(2)
        with v_col1:
            with st.expander("📐 2D Machine Bed & Active Piston Layout", expanded=True):
                step_2d_r = max(1, rows_count // 55)
                step_2d_c = max(1, cols_count // 55)
                sub_2d_up = full_grid_up[::step_2d_r, ::step_2d_c]
                sub_2d_gx = gx[::step_2d_c]
                sub_2d_gy = gy[::step_2d_r]
                sx_2d, sy_2d = np.meshgrid(sub_2d_gx, sub_2d_gy)

                active_2d = (~np.isnan(sub_2d_up)) & (sub_2d_up > 1e-9)
                idle_2d = (~np.isnan(sub_2d_up)) & (~active_2d)

                fig_layout = go.Figure()
                fig_layout.add_trace(
                    go.Scatter(
                        x=sx_2d[idle_2d],
                        y=sy_2d[idle_2d],
                        mode="markers",
                        marker=dict(size=3, color="#CBD5E1"),
                        name="Idle Pistons (0)",
                        hoverinfo="skip",
                    )
                )
                fig_layout.add_trace(
                    go.Scatter(
                        x=sx_2d[active_2d],
                        y=sy_2d[active_2d],
                        mode="markers",
                        marker=dict(size=4.5, color="#111827"),
                        customdata=sub_2d_up[active_2d],
                        hovertemplate=f"X: %{{x:.2f}}<br>Y: %{{y:.2f}}<br>Go Up: %{{customdata:.3f}} {work_unit}<extra></extra>",
                        name="Active Forming Pistons",
                    )
                )
                fig_layout.add_shape(
                    type="rect",
                    x0=part_bed_min_x,
                    y0=part_bed_min_y,
                    x1=part_bed_max_x,
                    y1=part_bed_max_y,
                    line=dict(color="#EF4444", width=2, dash="dash"),
                )
                fig_layout.update_layout(
                    height=390,
                    margin=dict(l=10, r=10, t=20, b=10),
                    xaxis_title=f"Bed X ({work_unit})",
                    yaxis_title=f"Bed Y ({work_unit})",
                    yaxis_scaleanchor="x",
                    legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0),
                )
                st.plotly_chart(fig_layout, use_container_width=True)

        with v_col2:
            with st.expander("🦾 3D Virtual Piston Pin-Bed (Free Orbit)", expanded=True):
                step_r = max(1, rows_count // 45)
                step_c = max(1, cols_count // 45)
                sub_up = full_grid_up[::step_r, ::step_c]
                sub_gx = gx[::step_c]
                sub_gy = gy[::step_r]
                sx_m, sy_m = np.meshgrid(sub_gx, sub_gy)

                valid_3d = ~np.isnan(sub_up)
                px_3d = sx_m[valid_3d]
                py_3d = sy_m[valid_3d]
                pz_top = piston_min_h + sub_up[valid_3d]
                pz_bot = np.full_like(pz_top, piston_min_h)

                line_x = np.column_stack([px_3d, px_3d, np.full_like(px_3d, np.nan)]).ravel()
                line_y = np.column_stack([py_3d, py_3d, np.full_like(py_3d, np.nan)]).ravel()
                line_z = np.column_stack([pz_bot, pz_top, np.full_like(pz_top, np.nan)]).ravel()

                pin_colors = np.where(sub_up[valid_3d] > 1e-9, "#F8FAFC", "#334155")

                fig_pins = go.Figure()
                fig_pins.add_trace(
                    go.Scatter3d(
                        x=line_x,
                        y=line_y,
                        z=line_z,
                        mode="lines",
                        line=dict(color="rgba(148, 163, 184, 0.5)", width=2),
                        hoverinfo="skip",
                        name="Piston Shafts",
                    )
                )
                fig_pins.add_trace(
                    go.Scatter3d(
                        x=px_3d,
                        y=py_3d,
                        z=pz_top,
                        mode="markers",
                        marker=dict(
                            size=4,
                            symbol="square",
                            color=pin_colors,
                            line=dict(color="#0F172A", width=0.5),
                        ),
                        customdata=sub_up[valid_3d],
                        hovertemplate=f"X: %{{x:.2f}}<br>Y: %{{y:.2f}}<br>Go Up: %{{customdata:.3f}} {work_unit}<extra></extra>",
                        name="Piston Heads",
                    )
                )
                fig_pins.update_layout(
                    height=390,
                    margin=dict(l=0, r=0, t=20, b=0),
                    scene=dict(
                        dragmode="orbit",
                        xaxis_title=f"Bed X ({work_unit})",
                        yaxis_title=f"Bed Y ({work_unit})",
                        zaxis_title=f"Z ({work_unit})",
                        aspectmode="cube",
                    ),
                    showlegend=False,
                )
                st.plotly_chart(fig_pins, use_container_width=True, config={"scrollZoom": True})

        st.markdown("### 🔍 Search Specific Pistons & Copy Snippet")
        s_col1, s_col2 = st.columns([3, 1])
        search_query = s_col1.text_input(
            "Enter Piston ID(s) or range (examples: `10`, `10, 500, 9999`, or `100-125`)",
            value="",
            placeholder="Type piston number(s) here...",
        )
        only_capped = s_col2.checkbox("Show only max-capped pistons", value=False)

        filtered_df = df_pistons
        if search_query.strip():
            target_ids = parse_piston_search(search_query)
            filtered_df = filtered_df[filtered_df["Piston ID"].isin(target_ids)]
        if only_capped:
            filtered_df = filtered_df[filtered_df["Status"] == "Capped at Max Height"]

        st.dataframe(filtered_df, use_container_width=True, height=280, hide_index=True)

        if (search_query.strip() or only_capped) and len(filtered_df) > 0:
            preview_search = filtered_df.head(300)
            st.caption(f"📋 Copy code for **{len(filtered_df):,}** matched piston(s) (showing up to 300 lines):")
            st.code(format_machine_lines(preview_search), language="text")
        elif search_query.strip() and len(filtered_df) == 0:
            st.warning(f"No pistons matched `{search_query}`. Valid IDs are `{start_id}` to `{start_id + num_pistons - 1}`.")

        st.markdown("### 📋 Machine Output Code")
        export_df = df_pistons[df_pistons[f"Go Up ({work_unit})"] > 1e-9] if only_moving_code else df_pistons
        full_code = format_machine_lines(export_df)

        dl1, dl2 = st.columns(2)
        dl1.download_button(
            label=f"⬇️ Download {len(export_df):,} Piston Commands (.txt)",
            data=full_code,
            file_name=f"piston_commands_{len(export_df)}_{work_unit}.txt",
            mime="text/plain",
            use_container_width=True,
        )
        dl2.download_button(
            label=f"⬇️ Download Full Room Table ({num_pistons:,} rows .csv)",
            data=df_pistons.to_csv(index=False),
            file_name=f"piston_table_{num_pistons}_{work_unit}.csv",
            mime="text/csv",
            use_container_width=True,
        )

        if len(export_df) > 300:
            st.caption(
                f"Showing first **300** of **{len(export_df):,}** commands below so your browser stays fast "
                f"(use the Download button above for the full file):"
            )
            st.code(format_machine_lines(export_df.head(300)), language="text")
        else:
            st.code(full_code, language="text")
