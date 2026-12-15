import os
import tempfile
import numpy as np
import pandas as pd
import streamlit as st
from stl import mesh
import plotly.graph_objects as go

# --- Page Setup ---
st.set_page_config(page_title="3D STL Surface & Piston Array Controller", layout="wide")
st.title("🌊⚙️ 3D STL Surface Inspector & Piston Machine Controller")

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


def get_clickable_points(vectors: np.ndarray, max_points: int = 8000) -> np.ndarray:
    """Extracts vertices + triangle centroids for smooth 3D click selection."""
    vertices = vectors.reshape(-1, 3)
    centroids = vectors.mean(axis=1)
    combined = np.vstack([vertices, centroids])
    unique_pts = np.unique(np.round(combined, decimals=5), axis=0)

    if len(unique_pts) > max_points:
        step = int(np.ceil(len(unique_pts) / max_points))
        unique_pts = unique_pts[::step]
    return unique_pts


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
if "custom_points" not in st.session_state:
    st.session_state["custom_points"] = []
if "selected_point" not in st.session_state:
    st.session_state["selected_point"] = None

# --- Sidebar Controls ---
with st.sidebar:
    st.header("📂 1. Load Part / Surface (.STL)")
    uploaded_file = st.file_uploader("Upload an .STL file (e.g. car bumper)", type=["stl"])

    st.header("📏 2. Units & Part Size")
    unit_options = ["nm", "mm", "cm", "m"]
    stl_unit = st.selectbox("STL File Units (Input)", unit_options, index=1)
    work_unit = st.selectbox("Display & Machine Units (Output)", unit_options, index=1)

    custom_scale_on = st.checkbox(
        "Resize STL Part Dimensions",
        value=False,
        help="Scale the STL object itself (e.g. set a car bumper to 1,800 × 600 × 450 mm).",
    )

    st.header("📐 3. Area, Camera & Ground")
    true_aspect = st.checkbox(
        "True 1:1 physical 3D proportions",
        value=False,
        help="Keep OFF so the object stays nicely framed in 3D at any size.",
    )
    top_only = st.checkbox(
        "Top surface area only (upward faces)",
        value=False,
        help="Turn ON if your STL is a solid block and you only want the top surface area.",
    )
    ground_mode = st.radio(
        "Where is the ground?",
        ["Z = 0 (Standard origin)", "Lowest point of STL", "Custom Z height"],
    )

# --- Load Mesh & Scale to Chosen Display/Machine Unit ---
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
    st.info("👋 Showing built-in **wavy demo surface**. Upload your own `.stl` (like a car bumper) in the sidebar anytime!")
    raw_mesh = generate_demo_wavy_stl()

# Convert all STL coordinates into `work_unit`
vectors_unit = convert_units(raw_mesh.vectors.astype(float), stl_unit, work_unit)
normals = raw_mesh.normals.copy()

raw_min_x, raw_max_x = float(np.min(vectors_unit[:, :, 0])), float(np.max(vectors_unit[:, :, 0]))
raw_min_y, raw_max_y = float(np.min(vectors_unit[:, :, 1])), float(np.max(vectors_unit[:, :, 1]))
raw_min_z, raw_max_z = float(np.min(vectors_unit[:, :, 2])), float(np.max(vectors_unit[:, :, 2]))

# Optional Part Dimension Resizer
if custom_scale_on:
    with st.sidebar:
        target_len_x = st.number_input(
            f"Part Width X ({work_unit})", min_value=0.0001, value=max(raw_max_x - raw_min_x, 1.0), format="%.4f"
        )
        target_len_y = st.number_input(
            f"Part Depth Y ({work_unit})", min_value=0.0001, value=max(raw_max_y - raw_min_y, 1.0), format="%.4f"
        )
        target_max_z = st.number_input(
            f"Part Peak Height Z ({work_unit})", min_value=0.0001, value=max(raw_max_z, 1.0), format="%.4f"
        )

    cur_span_x = max(raw_max_x - raw_min_x, 1e-12)
    cur_span_y = max(raw_max_y - raw_min_y, 1e-12)
    cur_top_z = max(raw_max_z, 1e-12)

    sx = target_len_x / cur_span_x
    sy = target_len_y / cur_span_y
    sz = target_max_z / cur_top_z

    vectors_unit[:, :, 0] = (vectors_unit[:, :, 0] - raw_min_x) * sx
    vectors_unit[:, :, 1] = (vectors_unit[:, :, 1] - raw_min_y) * sy
    vectors_unit[:, :, 2] = vectors_unit[:, :, 2] * sz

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
tab_inspector, tab_pistons = st.tabs(["🌊 3D Surface & Custom X/Y/Z Inspector", "🏭 Room-Sized Piston Machine & Code"])

# ==============================================================================
# TAB 1: 3D SURFACE & CUSTOM X, Y, Z POINTS
# ==============================================================================
with tab_inspector:
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Surface Area", f"{total_area:,.3f} {work_unit}²")
    col2.metric("Part Size (X × Y)", f"{part_size_x:,.2f} × {part_size_y:,.2f} {work_unit}")
    col3.metric("Surface Z Range", f"{min_z:,.2f} → {max_z:,.2f} {work_unit}")

    selected_pt = st.session_state.get("selected_point")
    if selected_pt is not None:
        px, py, pz = selected_pt
        col4.metric(
            "🎯 Height to Ground",
            f"{abs(pz - ground_z):,.4f} {work_unit}",
            delta=f"Z = {pz:,.3f} {work_unit}",
        )
    else:
        col4.metric("🎯 Height to Ground", "Click surface or plot X/Y/Z 👇")

    with st.expander("📍 Add Custom (X, Y, Z) Points & Measure Height to Ground", expanded=True):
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

    click_pts = get_clickable_points(vectors_unit)
    heights_to_ground = np.abs(click_pts[:, 2] - ground_z)

    verts = vectors_unit.reshape(-1, 3)
    i_idx = np.arange(0, len(verts), 3)
    j_idx = i_idx + 1
    k_idx = i_idx + 2

    fig = go.Figure()
    fig.add_trace(
        go.Mesh3d(
            x=verts[:, 0],
            y=verts[:, 1],
            z=verts[:, 2],
            i=i_idx,
            j=j_idx,
            k=k_idx,
            intensity=verts[:, 2],
            colorscale="Viridis",
            opacity=0.88,
            showscale=True,
            colorbar=dict(title=f"Z ({work_unit})"),
            hoverinfo="skip",
            name="STL Surface",
        )
    )
    fig.add_trace(
        go.Scatter3d(
            x=click_pts[:, 0],
            y=click_pts[:, 1],
            z=click_pts[:, 2],
            mode="markers",
            marker=dict(size=3, color=click_pts[:, 2], colorscale="Viridis", opacity=0.35),
            customdata=heights_to_ground,
            hovertemplate=(
                f"<b>X:</b> %{{x:.4f}} {work_unit}<br>"
                f"<b>Y:</b> %{{y:.4f}} {work_unit}<br>"
                f"<b>Z:</b> %{{z:.4f}} {work_unit}<br>"
                f"<b>Height to Ground:</b> %{{customdata:.4f}} {work_unit}<extra></extra>"
            ),
            name="Surface Points",
        )
    )

    for idx_cp, cp in enumerate(st.session_state["custom_points"], start=1):
        cx, cy, cz = cp["X"], cp["Y"], cp["Z"]
        fig.add_trace(
            go.Scatter3d(
                x=[cx, cx],
                y=[cy, cy],
                z=[cz, ground_z],
                mode="lines+markers",
                line=dict(color="orange", width=5),
                marker=dict(size=6, color="orange", symbol="circle"),
                name=f"Custom #{idx_cp} (H={abs(cz - ground_z):.3f} {work_unit})",
            )
        )

    if selected_pt is not None:
        px, py, pz = selected_pt
        fig.add_trace(
            go.Scatter3d(
                x=[px],
                y=[py],
                z=[pz],
                mode="markers",
                marker=dict(size=8, color="red", symbol="diamond"),
                name="Active Point",
            )
        )
        fig.add_trace(
            go.Scatter3d(
                x=[px, px],
                y=[py, py],
                z=[pz, ground_z],
                mode="lines+markers",
                line=dict(color="red", width=6),
                marker=dict(size=4, color="red"),
                name=f"Height = {abs(pz - ground_z):.4f} {work_unit}",
            )
        )

    fig.update_layout(
        height=620,
        margin=dict(l=0, r=0, t=20, b=0),
        scene=dict(
            xaxis_title=f"X ({work_unit})",
            yaxis_title=f"Y ({work_unit})",
            zaxis_title=f"Z ({work_unit})",
            aspectmode="data" if true_aspect else "cube",
        ),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0),
    )

    event = st.plotly_chart(
        fig,
        use_container_width=True,
        on_select="rerun",
        selection_mode="points",
        key="stl_3d_viewer",
    )

    if event and event.selection and event.selection.points:
        pt_info = event.selection.points[0]
        idx = pt_info.get("point_index", pt_info.get("pointNumber"))
        if idx is not None and 0 <= idx < len(click_pts):
            new_pt = tuple(float(v) for v in click_pts[idx])
        else:
            new_pt = (float(pt_info["x"]), float(pt_info["y"]), float(pt_info["z"]))

        if st.session_state.get("selected_point") != new_pt:
            st.session_state["selected_point"] = new_pt
            st.rerun()

# ==============================================================================
# TAB 2: ROOM-SIZED PISTON MACHINE & CAR BUMPER FORMING
# ==============================================================================
with tab_pistons:
    st.subheader("🏭 Room-Sized Machine Bed & Part Forming Setup")
    st.caption(
        f"Define your physical machine bed (e.g. a 4,000 × 3,000 mm room-sized press) and place your part (e.g. a car bumper) on top of it."
    )

    # --- 1. Machine Bed Size vs Part Placement ---
    bed_col1, bed_col2 = st.columns([1.4, 2.6])
    bed_mode = bed_col1.radio(
        "Machine Bed Footprint",
        [
            "Room-Sized / Custom Machine Bed",
            "Auto-Fit Bed to STL Part",
        ],
        help="Use 'Room-Sized / Custom Machine Bed' when your machine is bigger than the car bumper sitting on it.",
    )

    if bed_mode == "Room-Sized / Custom Machine Bed":
        default_bed_x = round(max(float(convert_units(4000.0, "mm", work_unit)), part_size_x * 1.5), 4)
        default_bed_y = round(max(float(convert_units(3000.0, "mm", work_unit)), part_size_y * 1.5), 4)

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
        place_mode = b3.selectbox("Part Position on Bed", ["Center on Bed", "Custom X / Y Offset"])

        bed_min_x, bed_max_x = 0.0, bed_width_x
        bed_min_y, bed_max_y = 0.0, bed_depth_y

        if place_mode == "Center on Bed":
            shift_x = ((bed_width_x - part_size_x) / 2.0) - min_x
            shift_y = ((bed_depth_y - part_size_y) / 2.0) - min_y
        else:
            o1, o2 = bed_col2.columns(2)
            offset_x = o1.number_input(f"Part Start X on Bed ({work_unit})", value=round(max((bed_width_x - part_size_x) / 2.0, 0.0), 3))
            offset_y = o2.number_input(f"Part Start Y on Bed ({work_unit})", value=round(max((bed_depth_y - part_size_y) / 2.0, 0.0), 3))
            shift_x = offset_x - min_x
            shift_y = offset_y - min_y

        if part_size_x > bed_width_x or part_size_y > bed_depth_y:
            st.warning(
                f"⚠️ Your part ({part_size_x:,.2f} × {part_size_y:,.2f} {work_unit}) is larger than your machine bed "
                f"({bed_width_x:,.2f} × {bed_depth_y:,.2f} {work_unit}) — parts hanging over the edge won't be supported!"
            )
    else:
        bed_min_x, bed_max_x = min_x, max_x
        bed_min_y, bed_max_y = min_y, max_y
        bed_width_x = part_size_x
        bed_depth_y = part_size_y
        shift_x, shift_y = 0.0, 0.0
        bed_col2.info(f"Machine bed matches STL part exactly: **{bed_width_x:,.3f} × {bed_depth_y:,.3f} {work_unit}**")

    # Shift STL vectors into Machine Bed coordinates for sampling
    bed_vectors = vectors_unit.copy()
    bed_vectors[:, :, 0] += shift_x
    bed_vectors[:, :, 1] += shift_y
    part_bed_min_x, part_bed_max_x = min_x + shift_x, max_x + shift_x
    part_bed_min_y, part_bed_max_y = min_y + shift_y, max_y + shift_y

    # --- 2. Piston Count / Spacing & Stroke Limits ---
    st.markdown("#### 🔩 Piston Density & Stroke Limits")
    d_mode_col, d_cfg_col = st.columns([1.4, 2.6])
    density_mode = d_mode_col.radio(
        "How to Define Pistons?",
        [
            "By Piston Spacing / Pitch (Real Machine)",
            "By Total Number of Pistons",
        ],
        help="In a real machine, pistons are spaced at a fixed pitch (e.g. every 10 mm across the room).",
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
    start_id = int(
        p1.number_input(
            "Starting Piston ID",
            min_value=0,
            max_value=10000000,
            value=1,
            step=1,
        )
    )
    piston_min_h = p2.number_input(
        f"Piston Lowest Height ({work_unit})",
        value=round(min_z, 4),
        format="%.4f",
        key=f"pmin_{work_unit}_{custom_scale_on}",
    )
    piston_max_h = p3.number_input(
        f"Piston Max Stroke Height ({work_unit})",
        value=round(max_z, 4),
        format="%.4f",
        key=f"pmax_{work_unit}_{custom_scale_on}",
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
        help="On a room-sized machine, skip the thousands of idle pistons around the car bumper!",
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

        # Sample STL surface height at every piston's (X, Y) on the machine bed
        raw_surface_z = sample_surface_z(bed_vectors, np.column_stack([flat_x, flat_y]))
        outside_mask = np.isnan(raw_surface_z)
        surface_z_filled = np.where(outside_mask, piston_min_h, raw_surface_z)

        clamped_z = np.clip(surface_z_filled, piston_min_h, piston_max_h)
        piston_go_up = clamped_z - piston_min_h

        if step_resolution > 0:
            piston_go_up = np.round(piston_go_up / step_resolution) * step_resolution
            piston_go_up = np.clip(piston_go_up, 0.0, piston_max_h - piston_min_h)

        # Engineering & Critical-Thinking Metrics
        under_part_count = int(np.sum(~outside_mask))
        moving_count = int(np.sum(piston_go_up > 1e-9))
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

        # Summary KPIs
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

        # --- Visual Simulators (2D Room Bed Map + 3D Piston Bed) ---
        v_col1, v_col2 = st.columns(2)
        with v_col1:
            with st.expander("🗺️ 2D Room-Bed Heatmap (Dashed Box = Part)", expanded=True):
                fig_heat = go.Figure(
                    data=go.Heatmap(
                        z=full_grid_up,
                        x=np.round(gx, 3),
                        y=np.round(gy, 3),
                        colorscale="Viridis",
                        colorbar=dict(title=f"Go Up ({work_unit})"),
                    )
                )
                # Draw outline of the part (e.g. car bumper) sitting on the room bed
                fig_heat.add_shape(
                    type="rect",
                    x0=part_bed_min_x,
                    y0=part_bed_min_y,
                    x1=part_bed_max_x,
                    y1=part_bed_max_y,
                    line=dict(color="red", width=2, dash="dash"),
                )
                fig_heat.update_layout(
                    height=380,
                    margin=dict(l=10, r=10, t=20, b=10),
                    xaxis_title=f"Bed X ({work_unit})",
                    yaxis_title=f"Bed Y ({work_unit})",
                )
                st.plotly_chart(fig_heat, use_container_width=True)

        with v_col2:
            with st.expander("🦾 3D Virtual Piston Pin-Bed Simulation", expanded=True):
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

                fig_pins = go.Figure()
                fig_pins.add_trace(
                    go.Scatter3d(
                        x=line_x,
                        y=line_y,
                        z=line_z,
                        mode="lines",
                        line=dict(color="rgba(140, 160, 180, 0.45)", width=2),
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
                            color=sub_up[valid_3d],
                            colorscale="Viridis",
                            colorbar=dict(title=f"Go Up ({work_unit})"),
                        ),
                        name="Piston Heads",
                    )
                )
                fig_pins.update_layout(
                    height=380,
                    margin=dict(l=0, r=0, t=20, b=0),
                    scene=dict(
                        xaxis_title=f"Bed X ({work_unit})",
                        yaxis_title=f"Bed Y ({work_unit})",
                        zaxis_title=f"Z ({work_unit})",
                        aspectmode="cube",
                    ),
                    showlegend=False,
                )
                st.plotly_chart(fig_pins, use_container_width=True)

        # --- Search Specific Pistons ---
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

        # --- Copy / Download Whole Machine Code ---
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
