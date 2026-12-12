"""Reachy Mini GLB (Apache-2.0, Pollen Robotics, via microduck-arena) -> OBJ parts for MuJoCo.

Y-up -> Z-up. One OBJ per node, single colour per part (texture averaged).
Writes assets/reachy/*.obj + parts.json  {name, group, file, rgba}.
"""
import json, os, sys
from pathlib import Path
import numpy as np, trimesh

# Source: reachy-mini.glb as vendored by the Microduck Arena app (robot/reachy-mini/),
# itself exported from https://github.com/pollen-robotics/reachy_mini (Apache-2.0).
# Usage: python convert_reachy.py path/to/reachy-mini.glb   (or env REACHY_MINI_GLB)
SRC = Path(sys.argv[1] if len(sys.argv) > 1 else os.environ.get("REACHY_MINI_GLB", "reachy-mini.glb"))
OUT = Path(__file__).resolve().parent / "assets" / "reachy"
OUT.mkdir(parents=True, exist_ok=True)
R = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]])  # y-up -> z-up

s = trimesh.load(SRC)
parts = []
for node in s.graph.nodes_geometry:
    T, gname = s.graph[node]
    m = s.geometry[gname].copy()
    rgba = None
    mat = getattr(m.visual, "material", None)
    if mat is not None and getattr(mat, "baseColorFactor", None) is not None:
        rgba = (np.asarray(mat.baseColorFactor, float) / 255.0).tolist()
    try:
        vc = m.visual.to_color().vertex_colors
        if vc is not None and len(vc):
            avg = (np.asarray(vc, float).mean(0) / 255.0).tolist()
            if rgba is None or getattr(mat, "baseColorTexture", None) is not None:
                tint = rgba or [1, 1, 1, 1]
                rgba = [avg[i] * tint[i] for i in range(3)] + [tint[3]]
    except Exception as e:
        img = getattr(mat, "baseColorTexture", None) if mat is not None else None
        if img is not None:
            a = np.asarray(img.convert("RGBA"), float).reshape(-1, 4).mean(0) / 255.0
            rgba = a.tolist()
            print("texture mean", node, np.round(a, 2))
        else:
            print("no texture colour", node, e)
    if rgba is None:
        rgba = [0.96, 0.96, 0.95, 1]
    m.apply_transform(R @ T)
    group = node.rsplit("_", 1)[0]
    f = f"{node}.obj"
    trimesh.Trimesh(m.vertices, m.faces, process=False).export(OUT / f)
    b = m.bounds
    parts.append(dict(name=node, group=group, file=f, rgba=[round(x, 4) for x in rgba],
                      lo=b[0].round(4).tolist(), hi=b[1].round(4).tolist()))
    print(f"{node:28s} {group:14s} rgba={np.round(rgba,2)} lo={b[0].round(3)} hi={b[1].round(3)}")
json.dump(parts, open(OUT / "parts.json", "w"), indent=1)
