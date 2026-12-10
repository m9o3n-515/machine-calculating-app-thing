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


def sample_surface_z(vectors: np.ndarray, query_xy: np.ndarray, grid_res: int = 40) -> np.ndarray:
    """
    Fast spatial-bucketed barycentric interpolation to find exact top surface Z
    at arbitrary (X, Y) coordinates (handles 10,000+ pistons in milliseconds).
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

    qx = query_xy[:, 0]
    qy = query_xy[:, 1]
    in_bounds = (qx >= min_x - 1e-7) & (qx <= max_x + 1e-7) & (qy >= min_y - 1e-7) & (qy <= max_y + 1e-7)
    qc = np.clip(((qx - min_x) / span_x * grid_res).astype(int), 0, grid_res - 1)
    qr = np.clip(((qy - min_y) / span_y * grid_res).astype(int), 0, grid_res - 1)

    # Group query indices by bucket
    q_buckets = {}
    for q_idx in np.where(in_bounds)[0]:
        q_buckets.setdefault((int(qr[q_idx]), int(qc[q_idx])), []).append(q_idx)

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
                # Cap single range expansion to prevent accidental giant freezes
                if hi - lo <= 10000:
                    ids.update(range(lo, hi + 1))
        elif part.isdigit():
            ids.add(int(part))
    return ids


# --- Session State Init ---
if "custom_points" not in st.session_state:
    st.session_state["custom_points"] = []  # List of dicts: {"x": float, "y": float, "z": float, "source": str}
if "selected_point" not in st.session_state:
    st.session_state["selected_point"] = None

# --- Sidebar Controls ---
with st.sidebar:
    st.header("📂 1. Load Surface (.STL)")
    uploaded_file = st.file_uploader("Upload an .STL file", type=["stl"])

    st.header("📏 2. Units")
    unit_options = ["nm", "mm", "cm", "m"]
    stl_unit = st.selectbox("STL File Units (Input)", unit_options, index=1)
    work_unit = st.selectbox("Display & Machine Units (Output)", unit_options, index=1)

    st.header("📐 3. Area & Ground Settings")
    top_only = st.checkbox(
        "Top surface area only (upward faces)",
        value=False,
        help="Turn ON if your STL is a solid block and you only want the top wavy surface area.",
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
    st.info("👋 Showing built-in **wavy demo surface**. Upload your own `.stl` in the sidebar anytime!")
    raw_mesh = generate_demo_wavy_stl()

# Convert all STL coordinates into `work_unit`
vectors_unit = convert_units(raw_mesh.vectors.astype(float), stl_unit, work_unit)
normals = raw_mesh.normals

min_x, max_x = float(np.min(vectors_unit[:, :, 0])), float(np.max(vectors_unit[:, :, 0]))
min_y, max_y = float(np.min(vectors_unit[:, :, 1])), float(np.max(vectors_unit[:, :, 1]))
min_z, max_z = float(np.min(vectors_unit[:, :, 2])), float(np.max(vectors_unit[:, :, 2]))

if ground_mode == "Z = 0 (Standard origin)":
    ground_z = 0.0
elif ground_mode == "Lowest point of STL":
    ground_z = min_z
else:
    ground_z = st.sidebar.number_input(f"Custom Ground Z ({work_unit})", value=0.0, step=0.5, format="%.4f")

total_area = calculate_surface_area(vectors_unit, normals, top_surface_only=top_only)

# --- Two Main Tabs ---
tab_inspector, tab_pistons = st.tabs(["🌊 3D Surface & Custom X/Y/Z Inspector", "⚙️ Piston Machine & Code Generator"])

# ==============================================================================
# TAB 1: 3D SURFACE & CUSTOM X, Y, Z POINTS
# ==============================================================================
with tab_inspector:
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Surface Area", f"{total_area:,.4f} {work_unit}²")
    col2.metric("Surface Z Range", f"{min_z:.3f} → {max_z:.3f} {work_unit}")

    selected_pt = st.session_state.get("selected_point")
    if selected_pt is not None:
        px, py, pz = selected_pt
        col3.metric(
            "🎯 Clicked Height to Ground",
            f"{abs(pz - ground_z):.4f} {work_unit}",
            delta=f"Z = {pz:.4f} {work_unit}",
        )
    else:
        col3.metric("🎯 Clicked Height to Ground", "Click 3D surface or add X/Y/Z 👇")

    # --- Custom X, Y, Z Point Input Section ---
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
            # Refresh Height to Ground in case ground_z or units changed
            for pt in st.session_state["custom_points"]:
                pt["Height to Ground"] = round(abs(pt["Z"] - ground_z), 5)
                pt["Unit"] = work_unit

            cp_col1, cp_col2 = st.columns([5, 1])
            cp_col1.dataframe(pd.DataFrame(st.session_state["custom_points"]), use_container_width=True, hide_index=True)
            if cp_col2.button("🗑️ Clear Points", use_container_width=True):
                st.session_state["custom_points"] = []
                st.rerun()

    # --- Build 3D Interactive Plot ---
    click_pts = get_clickable_points(vectors_unit)
    heights_to_ground = np.abs(click_pts[:, 2] - ground_z)

    verts = vectors_unit.reshape(-1, 3)
    i_idx = np.arange(0, len(verts), 3)
    j_idx = i_idx + 1
    k_idx = i_idx + 2

    fig = go.Figure()

    # 1. Smooth Surface Mesh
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

    # 2. Clickable Points Layer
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

    # 3. Plot All Custom X, Y, Z Points + Drop Lines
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

    # 4. Highlight Active Clicked / Selected Point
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
            aspectmode="data",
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
# TAB 2: PISTON ARRAY & MACHINE CODE GENERATOR
# ==============================================================================
with tab_pistons:
    st.subheader("⚙️ Piston Bed Setup & Stroke Calculator")
    st.caption(
        f"Maps the STL surface onto your piston array and calculates exactly how many **{work_unit}** each piston must rise."
    )

    p1, p2, p3, p4 = st.columns(4)
    num_pistons = p1.number_input("Total Number of Pistons", min_value=1, max_value=100000, value=10000, step=100)
    start_id = p2.number_input(
        "Starting Piston Number",
        min_value=0,
        max_value=100000,
        value=1,
        step=1,
        help="Set to 1 for pistons 1–10,000, or set to 10 if your machine addressing starts at 10.",
    )
    piston_min_h = p3.number_input(
        f"Piston Lowest Height ({work_unit})",
        value=round(min_z, 4),
        format="%.4f",
        help="Base / retracted Z height of the pistons.",
    )
    piston_max_h = p4.number_input(
        f"Piston Max Height ({work_unit})",
        value=round(max_z, 4),
        format="%.4f",
        help="Maximum Z height a piston can reach before hitting its mechanical limit.",
    )

    opt1, opt2, opt3 = st.columns([1.3, 1.5, 1.5])
    grid_mode = opt1.selectbox("Piston Grid Arrangement", ["Auto Square Grid", "Custom Rows × Columns"])
    if grid_mode == "Auto Square Grid":
        cols_count = int(np.ceil(np.sqrt(num_pistons)))
        rows_count = int(np.ceil(num_pistons / cols_count))
        opt2.info(f"Grid Layout: **{rows_count} rows × {cols_count} cols** (IDs `{start_id}` to `{start_id + num_pistons - 1}`)")
    else:
        rows_count = opt2.number_input("Grid Rows (Y)", min_value=1, max_value=2000, value=100)
        cols_count = int(np.ceil(num_pistons / rows_count))
        st.caption(f"Auto-calculated columns: **{cols_count}** to fit **{num_pistons:,}** pistons.")

    code_style = opt3.selectbox(
        "Machine Code Format",
        [
            "P<id>: <up> <unit>   (e.g. P10: 4.2500 mm)",
            "G0 P<id> Z<up>       (G-Code style)",
            "PISTON_<id> = <up>   (Variable assignment)",
            "<id>,<up>            (Raw CSV pairs)",
        ],
    )

    if piston_max_h < piston_min_h:
        st.error("⚠️ Piston Max Height must be greater than or equal to Piston Lowest Height!")
    else:
        # Generate (X, Y) coordinates for each piston across the STL footprint
        gx = np.linspace(min_x, max_x, cols_count)
        gy = np.linspace(min_y, max_y, rows_count)
        grid_x, grid_y = np.meshgrid(gx, gy)

        flat_x = grid_x.ravel()[:num_pistons]
        flat_y = grid_y.ravel()[:num_pistons]
        grid_rows_idx = (np.arange(num_pistons) // cols_count) + 1
        grid_cols_idx = (np.arange(num_pistons) % cols_count) + 1
        piston_ids = np.arange(start_id, start_id + num_pistons)

        # Sample exact STL surface height Z at every piston's (X, Y)
        raw_surface_z = sample_surface_z(vectors_unit, np.column_stack([flat_x, flat_y]))
        outside_mask = np.isnan(raw_surface_z)
        surface_z_filled = np.where(outside_mask, piston_min_h, raw_surface_z)

        # Clamp target Z between piston_min_h and piston_max_h
        clamped_z = np.clip(surface_z_filled, piston_min_h, piston_max_h)
        # How much each piston goes UP from its lowest height
        piston_go_up = clamped_z - piston_min_h

        clipped_high = surface_z_filled > piston_max_h
        clipped_low = (~outside_mask) & (surface_z_filled < piston_min_h)

        # Summary KPIs
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Active Pistons", f"{num_pistons:,}")
        m2.metric("Max Piston Travel", f"{piston_max_h - piston_min_h:.4f} {work_unit}")
        m3.metric("Highest Lift Needed", f"{float(np.max(piston_go_up)):.4f} {work_unit}")
        m4.metric("Max-Height Clipped Pistons", f"{int(np.sum(clipped_high)):,}")

        # Build DataFrame
        status_arr = np.where(
            outside_mask,
            "Outside STL (Base)",
            np.where(clipped_high, "Capped at Max Height", np.where(clipped_low, "At Min Height", "OK")),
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

        # Helper to format machine instructions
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

        # --- Visual Top-Down Piston Height Map ---
        with st.expander("🗺️ Visual 2D Heatmap of Piston Lift Heights", expanded=False):
            heat_grid = np.full(rows_count * cols_count, np.nan)
            heat_grid[:num_pistons] = piston_go_up
            heat_grid = heat_grid.reshape(rows_count, cols_count)

            fig_heat = go.Figure(
                data=go.Heatmap(
                    z=heat_grid,
                    x=np.round(gx, 3),
                    y=np.round(gy, 3),
                    colorscale="Viridis",
                    colorbar=dict(title=f"Go Up ({work_unit})"),
                )
            )
            fig_heat.update_layout(
                height=380,
                margin=dict(l=10, r=10, t=25, b=10),
                xaxis_title=f"X ({work_unit})",
                yaxis_title=f"Y ({work_unit})",
            )
            st.plotly_chart(fig_heat, use_container_width=True)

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
            st.caption(f"📋 Copy code for these **{len(filtered_df)}** searched piston(s) (click the copy icon in the top-right of the box):")
            st.code(format_machine_lines(filtered_df), language="text")
        elif search_query.strip() and len(filtered_df) == 0:
            st.warning(f"No pistons matched `{search_query}`. Valid IDs are `{start_id}` to `{start_id + num_pistons - 1}`.")

        # --- Copy Whole Machine Code ---
        st.markdown("### 📋 Copy Whole Machine Code (All Pistons)")
        full_code = format_machine_lines(df_pistons)

        dl1, dl2 = st.columns(2)
        dl1.download_button(
            label=f"⬇️ Download All {num_pistons:,} Piston Commands (.txt)",
            data=full_code,
            file_name=f"piston_commands_{num_pistons}_{work_unit}.txt",
            mime="text/plain",
            use_container_width=True,
        )
        dl2.download_button(
            label=f"⬇️ Download Full Piston Table (.csv)",
            data=df_pistons.to_csv(index=False),
            file_name=f"piston_table_{num_pistons}_{work_unit}.csv",
            mime="text/csv",
            use_container_width=True,
        )

        st.code(full_code, language="text")