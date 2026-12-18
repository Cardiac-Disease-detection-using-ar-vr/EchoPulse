# VR prototype (Task 5.1 — Open3D)

Standalone Python prototype: loads `../src/vr/models/heart.glb` and tints it
green/amber/red by a risk score, independent of the browser/A-Frame scene.

```bash
pip install open3d --break-system-packages   # or in a venv
python open3d_heart_viewer.py 75              # interactive window, orbit with mouse
python open3d_heart_viewer.py 75 --save out.png   # offscreen render (headless/CI)
```

Note: this could only be verified by loading the mesh and checking vertex
colours directly (matplotlib sanity check) in the sandbox this was built in —
it has no GPU/Vulkan driver, so Open3D's real renderer (`draw_geometries`,
`OffscreenRenderer`) could not be run here. It should work normally on any
machine with a GPU. If it doesn't, check `pip show open3d` and that your
graphics drivers support Vulkan or OpenGL.

Same caveats as the rest of the project apply: `heart.glb` is a single
undifferentiated mesh with no confirmed license, and the risk score comes
from a model with a documented, unresolved label-circularity issue
(`../results/biosensor_lipid/leakage_audit/REPORT.md`).
