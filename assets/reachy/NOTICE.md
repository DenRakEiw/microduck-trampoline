# Reachy Mini judges — provenance

Official Reachy Mini simulation model by Pollen Robotics,
https://github.com/pollen-robotics/reachy_mini (revision `9d364df0`,
`src/reachy_mini/descriptions/reachy_mini/mjcf/`), Apache-2.0 — see `LICENSE`.

Modifications (two steps):
1. The Microduck Arena app vendored it as `reachy-mini.glb`: visual meshes from
   the neutral pose, electronics and collision meshes omitted, Z-up → Y-up,
   grouped into base / head / antennas, simplified.
2. `convert_reachy.py` (this repo) converted that GLB back to Z-up and wrote one
   OBJ per part plus `parts.json` (group + single averaged colour per part).

Used purely as visual decoration (no collisions). Head and antenna motion in the
arena is a cosmetic animation, not Reachy Mini kinematics.
