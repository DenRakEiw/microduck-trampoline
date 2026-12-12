"""Publikum + Jury fuer die Trampolin-Arena.

* Microduck-Fans: Kopien des echten Robotermodells (nur Sicht-Geometrie, die
  Mesh-Assets der Haupt-Ente werden wiederverwendet), sitzend auf der Tribuene.
  Wurzel = Mocap-Koerper (huepfen), Gelenke = Scharniere mit gravcomp, die
  animate() pro Frame setzt. Applaus: die Fuesse klatschen zusammen
  (Hueft-Gier gegenlaeufig), Kopfnicken, Wippen.
* Jury: drei Reachy Minis (offizielles Modell von Pollen Robotics, Apache-2.0,
  assets/reachy) hinter einem Jurytisch, Kopf (3 Scharniere) + Antennen
  animiert, vor jedem eine Wertungstafel "10".

Alles contype 0: nichts davon beruehrt die Ente.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import mujoco
import numpy as np

G = mujoco.mjtGeom
HERE = Path(__file__).resolve().parent
REACHY_DIR = HERE / "assets" / "reachy"

SIT = {  # Sitzpose (sitstand env, stabilitaetsgeprueft)
    "left_hip_roll": 0.0, "left_hip_pitch": -0.4079, "left_knee": 1.35, "left_ankle": 0.0,
    "right_hip_roll": 0.0, "right_hip_pitch": 0.4079, "right_knee": -1.35, "right_ankle": 0.0,
    "neck_pitch": 0.35, "head_pitch": 0.35,
}
SIT_Z = 0.062           # Rumpfhoehe ueber der Sitzflaeche
FAN_JOINTS = ("left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
              "neck_pitch", "head_pitch", "head_yaw", "head_roll",
              "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle")

_fans: list[dict] = []
_judges: list[dict] = []


def reset_registry():
    _fans.clear()
    _judges.clear()


def _yaw_quat(a):
    return [math.cos(a / 2), 0.0, 0.0, math.sin(a / 2)]


# ── Microduck-Fans ───────────────────────────────────────────────────────────

def _copy_visual_tree(src, dst, prefix):
    for g in src.geoms:
        if g.contype != 0 or g.conaffinity != 0 or g.type != G.mjGEOM_MESH:
            continue
        dst.add_geom(type=G.mjGEOM_MESH, meshname=g.meshname, pos=list(g.pos), quat=list(g.quat),
                     material=g.material, contype=0, conaffinity=0, group=1, density=0)
    for c in src.bodies:
        nb = dst.add_body(name=prefix + c.name, pos=list(c.pos), quat=list(c.quat))
        nb.gravcomp = 1.0
        nb.mass = 0.01
        nb.inertia = [1e-5, 1e-5, 1e-5]
        nb.explicitinertial = True
        for j in c.joints:
            if j.type == mujoco.mjtJoint.mjJNT_HINGE:
                nb.add_joint(name=prefix + j.name, type=mujoco.mjtJoint.mjJNT_HINGE,
                             axis=list(j.axis), pos=list(j.pos), damping=0.05)
        _copy_visual_tree(c, nb, prefix)


def add_fan(spec, wb, name, pos, yaw, scarf_rgba=None):
    """Sitzende Microduck. pos = Sitzflaeche unter dem Rumpf."""
    src = spec.body("trunk_base")
    prefix = f"{name}/"
    root = wb.add_body(name=name, pos=[pos[0], pos[1], pos[2] + SIT_Z], quat=_yaw_quat(yaw), mocap=True)
    _copy_visual_tree(src, root, prefix)
    if scarf_rgba is not None:  # Fan-Schal um den Hals
        root.add_geom(type=G.mjGEOM_ELLIPSOID, size=[0.036, 0.046, 0.012], pos=[0.01, 0, 0.040],
                      rgba=list(scarf_rgba), contype=0, conaffinity=0, group=1, density=0)
    _fans.append(dict(name=name, pos=np.array([pos[0], pos[1], pos[2] + SIT_Z]), yaw=yaw))


def bleachers_microducks(kit, spec, wb, rng, colors):
    """Tribuene (3 Stufen) mit sitzenden Microduck-Fans statt Gummienten."""
    tier_cols = (colors["lavender"], colors["sky"], colors["pink"])
    scarves = [colors[c] for c in ("pink", "mint", "sky", "lemon", "lavender", "coral", "peach")]
    y0, x0, x1 = 1.12, -0.95, 0.65
    for i in range(3):
        h = 0.09 * (i + 1)
        y = y0 + 0.15 * i
        kit.deco(wb, G.mjGEOM_BOX, tier_cols[i], shiny=0.5, size=[(x1 - x0) / 2, 0.075, h / 2],
                 pos=[(x0 + x1) / 2, y, h / 2])
        kit.deco(wb, G.mjGEOM_BOX, colors["white"], size=[(x1 - x0) / 2 + 0.002, 0.077, 0.004],
                 pos=[(x0 + x1) / 2, y, h])
        x = x0 + 0.09 + 0.07 * (i % 2)
        k = 0
        while x < x1 - 0.07:
            yaw = math.atan2(-(y + 0.02), -x * 0.6) + rng.uniform(-0.2, 0.2)
            scarf = scarves[rng.integers(len(scarves))] if rng.random() < 0.8 else None
            add_fan(spec, wb, f"fan_{i}_{k}", [x, y + 0.02, h + 0.004], yaw, scarf)
            x += rng.uniform(0.17, 0.22)
            k += 1


# ── Reachy-Mini-Jury ─────────────────────────────────────────────────────────

HEAD_PIVOT = np.array([0.0, 0.0, 0.175])
ANT_PIVOT = {"antenna_left": np.array([-0.040, 0.055, 0.222]),
             "antenna_right": np.array([-0.040, -0.055, 0.222])}


def _reachy_assets(spec):
    parts = json.loads((REACHY_DIR / "parts.json").read_text())
    for p in parts:
        spec.add_mesh(name="rm_" + p["name"], file=str(REACHY_DIR / p["file"]))
        r, g, b, a = p["rgba"]
        spec.add_material(name="rm_" + p["name"], rgba=[r, g, b, a], specular=0.4, shininess=0.6)
    return parts


def _seg_digit(kit, body, digit, cx, z0, w, h, t, rgba, x_face):
    """7-Segment-Ziffer auf einer Tafel (Ebene y-z, sichtbar von x_face-Seite)."""
    segs = {"a": (0, h, w, 0), "b": (w / 2, 3 * h / 4, 0, h / 2), "c": (w / 2, h / 4, 0, h / 2),
            "d": (0, 0, w, 0), "e": (-w / 2, h / 4, 0, h / 2), "f": (-w / 2, 3 * h / 4, 0, h / 2),
            "g": (0, h / 2, w, 0)}
    on = {"1": "bc", "0": "abcdef"}[digit]
    for s in on:
        dy, dz, ly, lz = segs[s]
        kit.deco(body, G.mjGEOM_BOX, rgba, size=[0.0008, max(ly / 2, t / 2), max(lz / 2, t / 2)],
                 pos=[x_face, cx + dy, z0 + dz])


def jury(kit, spec, wb, colors, center=(0.86, -1.10), yaw=None, ys=(-0.31, 0.0, 0.31)):
    """Jurytisch mit drei Reachy Minis. Lokal: Juroren schauen nach -x, Tisch laengs y.

    yaw dreht den ganzen Tisch; Standard: Blick zur Trampolinmitte.
    """
    parts = _reachy_assets(spec)
    if yaw is None:
        yaw = math.atan2(-center[1], -center[0]) + math.pi  # lokal -x -> zur Mitte
    table_h = 0.11
    hw = (max(ys) - min(ys)) / 2 + 0.15
    yc = (max(ys) + min(ys)) / 2
    J = wb.add_body(name="jury", pos=[center[0], center[1], 0.0], quat=_yaw_quat(yaw))
    cz, sz = math.cos(yaw), math.sin(yaw)
    to_world = lambda lx, ly, lz: np.array([center[0] + cz * lx - sz * ly, center[1] + sz * lx + cz * ly, lz])
    # Jurytisch: Platte, Rock, Rosetten
    kit.deco(J, G.mjGEOM_BOX, colors["white"], shiny=0.4, size=[0.12, hw, 0.008], pos=[0, yc, table_h])
    kit.deco(J, G.mjGEOM_BOX, colors["lavender"], shiny=0.3, size=[0.11, hw - 0.005, table_h / 2],
             pos=[0, yc, table_h / 2])
    for xs in (-0.111, 0.111):
        kit.deco(J, G.mjGEOM_BOX, colors["lemon"], size=[0.0015, hw - 0.004, 0.006], pos=[xs, yc, table_h - 0.02])
    rq = [math.cos(math.pi / 4), 0, math.sin(math.pi / 4), 0]
    for yy in ys:
        for xs in (-1, 1):
            kit.deco(J, G.mjGEOM_CYLINDER, colors["pink"], size=[0.03, 0.002, 0], pos=[xs * 0.112, yy, 0.05], quat=rq)
            kit.deco(J, G.mjGEOM_CYLINDER, colors["lemon"], size=[0.017, 0.0025, 0], pos=[xs * 0.113, yy, 0.05], quat=rq)

    for k, yy in enumerate(ys):
        name = f"judge_{k}"
        root = J.add_body(name=name, pos=[0.03, yy, table_h + 0.008], quat=_yaw_quat(math.pi))
        head = root.add_body(name=name + "/head", pos=HEAD_PIVOT.tolist())
        head.gravcomp = 1.0
        head.mass = 0.05; head.inertia = [1e-4] * 3; head.explicitinertial = True
        for ax, jn in (((0, 0, 1), "yaw"), ((0, 1, 0), "pitch"), ((1, 0, 0), "roll")):
            head.add_joint(name=f"{name}/head_{jn}", type=mujoco.mjtJoint.mjJNT_HINGE, axis=list(ax), damping=0.05)
        ants = {}
        for side, piv in ANT_PIVOT.items():
            a = head.add_body(name=f"{name}/{side}", pos=(piv - HEAD_PIVOT).tolist())
            a.gravcomp = 1.0
            a.mass = 0.01; a.inertia = [1e-5] * 3; a.explicitinertial = True
            a.add_joint(name=f"{name}/{side}", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[1, 0, 0], damping=0.02)
            ants[side] = (a, piv)
        for p in parts:
            grp = p["group"]
            if grp == "reachy_base":
                body, off = root, np.zeros(3)
            elif grp == "reachy_head":
                body, off = head, HEAD_PIVOT
            else:
                body, off = ants[grp][0], ants[grp][1]
            body.add_geom(type=G.mjGEOM_MESH, meshname="rm_" + p["name"], material="rm_" + p["name"],
                          pos=(-off).tolist(), contype=0, conaffinity=0, group=1, density=0)
        # Wertungstafel "10" vor dem Juror (Zahl auf beiden Seiten lesbar)
        card = J.add_body(name=f"{name}/card", pos=[-0.075, yy, table_h + 0.008])
        kit.deco(card, G.mjGEOM_BOX, colors["navy"], size=[0.003, 0.0025, 0.03], pos=[0, 0, 0.03])
        kit.deco(card, G.mjGEOM_BOX, colors["white"], shiny=0.3, size=[0.002, 0.045, 0.032], pos=[0, 0, 0.085])
        for xf in (-0.0025, 0.0025):
            sgn = -1 if xf < 0 else 1
            _seg_digit(kit, card, "1", -0.018 * sgn, 0.064, 0.020, 0.040, 0.005, colors["coral"], xf)
            _seg_digit(kit, card, "0", 0.014 * sgn, 0.064, 0.022, 0.040, 0.005, colors["coral"], xf)
        _judges.append(dict(name=name, phase=1.3 * k,
                            pos=to_world(0.03, yy, table_h + 0.008 + HEAD_PIVOT[2]),
                            yaw=yaw + math.pi))  # Blickrichtung = lokale +x des Juror-Koerpers


# ── Animation ────────────────────────────────────────────────────────────────

class CrowdAnimator:
    """Setzt pro Frame Fan- und Jury-Posen. excitement 0..1 skaliert den Jubel."""

    def __init__(self, model, seed=7):
        rng = np.random.default_rng(seed)
        self.m = model
        self.fans = []
        for f in _fans:
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f["name"])
            if bid < 0:
                continue
            q = {}
            for jn in FAN_JOINTS:
                j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{f['name']}/{jn}")
                if j >= 0:
                    q[jn] = (model.jnt_qposadr[j], model.jnt_dofadr[j])
            self.fans.append(dict(mocap=model.body_mocapid[bid], base=f["pos"].copy(), q=q,
                                  phase=rng.uniform(0, 2 * math.pi), freq=rng.uniform(2.6, 3.6),
                                  hop=rng.uniform(0.6, 1.0)))
        self.judges = []
        for jd in _judges:
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, jd["name"])
            q = {}
            for jn in ("head_yaw", "head_pitch", "head_roll", "antenna_left", "antenna_right"):
                j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{jd['name']}/{jn}")
                q[jn] = (model.jnt_qposadr[j], model.jnt_dofadr[j])
            self.judges.append(dict(q=q, phase=jd["phase"], base=jd["pos"], yaw=jd["yaw"]))

    def apply(self, d, t, excitement=0.6, look_at=None):
        e = float(np.clip(excitement, 0.0, 1.0))
        for f in self.fans:
            w = 2 * math.pi * f["freq"] * t + f["phase"]
            s = math.sin(w)
            clap = 0.10 + 0.30 * e * (0.5 + 0.5 * s)   # Fuesse auf/zu
            pose = dict(SIT)
            pose["left_hip_yaw"] = -clap
            pose["right_hip_yaw"] = clap
            pose["left_knee"] = SIT["left_knee"] - 0.25 * e * (0.5 + 0.5 * s)
            pose["right_knee"] = SIT["right_knee"] + 0.25 * e * (0.5 + 0.5 * s)
            pose["neck_pitch"] = SIT["neck_pitch"] + 0.22 * e * math.sin(0.5 * w + 1.0)
            pose["head_pitch"] = SIT["head_pitch"] - 0.30 * e * math.sin(0.5 * w)
            pose["head_roll"] = 0.25 * e * math.sin(0.25 * w + f["phase"])
            pose["head_yaw"] = 0.15 * math.sin(0.13 * t + f["phase"])
            for jn, (qa, va) in f["q"].items():
                d.qpos[qa] = pose.get(jn, 0.0)
                d.qvel[va] = 0.0
            hop = 0.014 * e * f["hop"] * max(0.0, math.sin(0.5 * w)) ** 2
            d.mocap_pos[f["mocap"]] = f["base"] + np.array([0, 0, hop])
        for jd in self.judges:
            ph = jd["phase"]
            yaw = 0.0
            pitch = -0.12
            if look_at is not None:  # Kopf folgt der Ente (Juroren schauen nach -x)
                v = np.asarray(look_at) - jd["base"]
                yaw = math.atan2(v[1], v[0]) - jd["yaw"]
                yaw = float(np.clip((yaw + math.pi) % (2 * math.pi) - math.pi, -0.9, 0.9))
                pitch = float(np.clip(-math.atan2(v[2], math.hypot(v[0], v[1])), -0.5, 0.4))
            vals = dict(head_yaw=yaw + 0.05 * math.sin(0.7 * t + ph),
                        head_pitch=pitch + 0.05 * math.sin(1.1 * t + ph),
                        head_roll=0.10 * math.sin(0.9 * t + ph),
                        antenna_left=0.5 * e * math.sin(6.0 * t + ph) + 0.15,
                        antenna_right=-0.5 * e * math.sin(6.0 * t + ph + 0.8) - 0.15)
            for jn, (qa, va) in jd["q"].items():
                d.qpos[qa] = vals[jn]
                d.qvel[va] = 0.0
