"""
Task 5.1 deliverable: standalone Open3D prototype.

Loads the project's heart mesh (../src/vr/models/heart.glb), tints it by a
patient's risk score (green/amber/red, same bands used everywhere else in
this project: Normal <=33, Mild <=66, Severe >66), and opens an interactive
window with mouse-orbit controls. No WebXR/browser dependency -- this is the
quick, local "can we load and colour the heart" prototype the task asks for,
separate from the full A-Frame/WebXR scene in src/vr/.

Caveat carried over from the rest of the project: this heart.glb is a single
undifferentiated mesh (no per-chamber sub-meshes, no confirmed license), and
the risk score it is tinted by comes from a biosensor+lipid model with a
documented, unresolved label-circularity issue
(results/biosensor_lipid/leakage_audit/REPORT.md). This prototype is a
visualization exercise, not a validated clinical tool.

Usage:
    python vr_prototype/open3d_heart_viewer.py [score] [--save out.png]

    score       risk score 0-100 (default: 50)
    --save PATH render one frame off-screen and save it, instead of opening
                an interactive window (useful over SSH / in CI)
"""
import sys
from pathlib import Path

import numpy as np
import open3d as o3d

HEART_PATH = Path(__file__).resolve().parent.parent / "src" / "vr" / "models" / "heart.glb"


def band_colour(score: float) -> tuple[float, float, float]:
    if score <= 33:
        return (0.18, 0.62, 0.31)   # green  -- Normal
    if score <= 66:
        return (0.88, 0.71, 0.0)    # amber  -- Mild
    return (0.84, 0.23, 0.23)       # red    -- Severe


def load_heart(score: float) -> o3d.geometry.TriangleMesh:
    mesh = o3d.io.read_triangle_mesh(str(HEART_PATH))
    mesh.compute_vertex_normals()
    colour = band_colour(score)
    mesh.vertex_colors = o3d.utility.Vector3dVector(
        np.tile(np.array(colour), (len(mesh.vertices), 1))
    )
    return mesh


def interactive(score: float) -> None:
    mesh = load_heart(score)
    label = "Normal" if score <= 33 else "Mild" if score <= 66 else "Severe"
    print(f"Risk score {score}/100 ({label}) -- mouse to orbit, scroll to zoom, Q to quit.")
    o3d.visualization.draw_geometries(
        [mesh], window_name=f"EchoPulse heart prototype -- risk {score}/100 ({label})",
        width=1000, height=800,
    )


def offscreen(score: float, out_path: str) -> None:
    mesh = load_heart(score)
    renderer = o3d.visualization.rendering.OffscreenRenderer(1000, 800)
    mat = o3d.visualization.rendering.MaterialRecord()
    mat.shader = "defaultLit"
    renderer.scene.add_geometry("heart", mesh, mat)
    renderer.scene.set_background([0.02, 0.03, 0.07, 1.0])
    bbox = mesh.get_axis_aligned_bounding_box()
    renderer.setup_camera(55.0, bbox, bbox.get_center())
    img = renderer.render_to_image()
    o3d.io.write_image(out_path, img)
    print(f"Saved render to {out_path}")


if __name__ == "__main__":
    args = sys.argv[1:]
    score = float(args[0]) if args and not args[0].startswith("--") else 50.0
    if "--save" in args:
        out = args[args.index("--save") + 1]
        offscreen(score, out)
    else:
        interactive(score)
