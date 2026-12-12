"""Trampolin-Arena fuer die Microduck: Sprungbrett -> Trampolin -> Saltos.

Baut die Szene per MjSpec um das Microduck-Modell (scene_allcollisions.xml)
herum. Nur die Geometrie, die die Ente beruehren kann (Brett, Turm-Plattform,
Matte, Fallmatten, Boden) kollidiert; alles andere ist Deko (contype 0).

    spec = build_spec()            # MjSpec, Robot + Arena (style "pastel")
    spec = build_spec(style="gala")  # zweites Preset: Abendgala, ruhigere Farben
    model = spec.compile()
    data = make_data(model)        # Ente steht am Brettanfang (STAND)

Masse in Metern. Die Ente ist ~0.25 m gross, ~0.74 kg.
"""
from __future__ import annotations

import math
import os

import mujoco
import numpy as np

import arena_crowd

def _default_robot_dir() -> str:
    """Robot XMLs of the installed mjlab_microduck package (pollen-robotics/microduck_rl)."""
    import importlib.util
    spec = importlib.util.find_spec("mjlab_microduck")
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError("mjlab_microduck not installed; set MICRODUCK_XML_DIR to the robot/microduck folder")
    return os.path.join(list(spec.submodule_search_locations)[0], "robot", "microduck")


ROBOT_DIR = os.environ.get("MICRODUCK_XML_DIR") or _default_robot_dir()

# ── Physik-Parameter ─────────────────────────────────────────────────────────
MAT_TOP = 0.30          # Mattenoberkante in Ruhe (ohne Ente)
BOARD_DROP = 0.60       # Brett liegt so hoch ueber der Matte
BOARD_TOP = MAT_TOP + BOARD_DROP
MAT_K = 600.0           # Federhaerte Matte (N/m) -> 30 cm Fall: ~85 % Rueckprall
MAT_C = 0.05            # Daempfung Matte (N s/m)
MAT_MASS = 0.10
MAT_TRAVEL = (-0.20, 0.04)  # Federweg der Matte (unten, oben)
MAT_SOLREF = (0.004, 1.0)   # harter Kontakt, damit die Feder federt, nicht der Kontakt
MAT_APOTHEM = 0.41      # Kollisions-Achteck (2 Boxen), passt zum sichtbaren Kreis
FRAME_R = 0.50          # Polsterring
MAT_R = 0.45            # sichtbares Sprungtuch
PAD_TOP = 0.08          # Fallmatten-Oberkante (8 cm Schaumstoff)
PAD_SOLREF = (0.05, 1.0)  # weich: 0.75 m Fall -> ~4 cm Einsinken, ~20 g Spitze statt ~40 g

BOARD_X0, BOARD_X1 = -0.74, -0.22   # Brett von/bis (Spitze ragt ueber die Matte)
BOARD_HW = 0.085                    # halbe Brettbreite
BOARD_HT = 0.012                    # halbe Brettdicke
DUCK_START_X = -0.52

# ── Farben ───────────────────────────────────────────────────────────────────
# Zwei Presets mit denselben Schluesseln; build_spec(style=...) fuellt C um.
C_PASTEL = dict(
    pink=(1.00, 0.62, 0.74, 1), sky=(0.55, 0.80, 1.00, 1), mint=(0.58, 0.90, 0.76, 1),
    lemon=(1.00, 0.90, 0.42, 1), lavender=(0.77, 0.70, 1.00, 1), coral=(1.00, 0.52, 0.45, 1),
    peach=(1.00, 0.80, 0.62, 1), white=(0.98, 0.97, 0.95, 1), cream=(1.00, 0.96, 0.86, 1),
    navy=(0.16, 0.17, 0.36, 1), silver=(0.80, 0.82, 0.86, 1), orange=(1.00, 0.56, 0.12, 1),
    black=(0.04, 0.04, 0.06, 1), duck=(1.00, 0.84, 0.16, 1), duckwing=(0.98, 0.76, 0.10, 1),
    sun=(1.00, 0.93, 0.55, 1), cloud=(1.00, 1.00, 1.00, 1),
    mat=(0.16, 0.17, 0.36, 1), pad=(0.55, 0.80, 1.00, 1),
)
# "gala": Abendveranstaltung, gedeckte Toene + Messing statt Bonbonfarben
C_GALA = dict(
    pink=(0.80, 0.52, 0.54, 1), sky=(0.33, 0.47, 0.64, 1), mint=(0.50, 0.64, 0.57, 1),
    lemon=(0.86, 0.69, 0.36, 1), lavender=(0.27, 0.30, 0.40, 1), coral=(0.76, 0.39, 0.31, 1),
    peach=(0.84, 0.73, 0.59, 1), white=(0.93, 0.92, 0.89, 1), cream=(0.55, 0.42, 0.31, 1),
    navy=(0.09, 0.11, 0.19, 1), silver=(0.72, 0.74, 0.78, 1), orange=(1.00, 0.56, 0.12, 1),
    black=(0.04, 0.04, 0.06, 1), duck=(1.00, 0.84, 0.16, 1), duckwing=(0.98, 0.76, 0.10, 1),
    sun=(1.00, 0.86, 0.62, 1), cloud=(1.00, 1.00, 1.00, 1),
    mat=(0.07, 0.075, 0.09, 1), pad=(0.15, 0.24, 0.42, 1),
)
PALETTES = {"pastel": C_PASTEL, "gala": C_GALA}
C = dict(C_PASTEL)   # aktive Palette (wird in build_spec umgefuellt)
_STYLE = ["pastel"]


# ── kleine Helfer ────────────────────────────────────────────────────────────
def qz(a):
    return [math.cos(a / 2), 0.0, 0.0, math.sin(a / 2)]


def qy(a):
    return [math.cos(a / 2), 0.0, math.sin(a / 2), 0.0]


def qmul(a, b):
    out = np.zeros(4)
    mujoco.mju_mulQuat(out, np.asarray(a, float), np.asarray(b, float))
    return out.tolist()


def look_quat(pos, target):
    """Kamera-Quaternion: Kamera bei pos schaut auf target, z ist oben."""
    f = np.asarray(target, float) - np.asarray(pos, float)
    f /= np.linalg.norm(f)
    r = np.cross(f, [0, 0, 1.0]); r /= np.linalg.norm(r)
    u = np.cross(r, f)
    R = np.stack([r, u, -f], axis=1)
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R.flatten())
    return q.tolist()


class Kit:
    """Material-Cache + Geom-Helfer fuer ein MjSpec."""

    def __init__(self, spec, contype, conaffinity):
        self.spec = spec
        self.ct, self.ca = contype, conaffinity
        self._mats = {}

    def mat(self, rgba, shiny=0.4, spec=0.3, refl=0.0, emission=0.0):
        key = (tuple(rgba), shiny, spec, refl, emission)
        if key not in self._mats:
            name = f"arena_m{len(self._mats)}"
            self.spec.add_material(name=name, rgba=list(rgba), shininess=shiny,
                                   specular=spec, reflectance=refl, emission=emission)
            self._mats[key] = name
        return self._mats[key]

    def deco(self, body, gtype, rgba, shiny=0.4, spec=0.3, emission=0.0, **kw):
        return body.add_geom(type=gtype, material=self.mat(rgba, shiny, spec, 0.0, emission),
                             contype=0, conaffinity=0, group=1, density=0.0, **kw)

    def solid(self, body, gtype, rgba, shiny=0.3, spec=0.2, group=0, **kw):
        return body.add_geom(type=gtype, material=self.mat(rgba, shiny, spec),
                             contype=self.ct, conaffinity=self.ca, group=group,
                             condim=3, friction=[1.0, 0.005, 0.0001], **kw)


G = mujoco.mjtGeom
CAP, BOX, SPH, ELL, CYL = G.mjGEOM_CAPSULE, G.mjGEOM_BOX, G.mjGEOM_SPHERE, G.mjGEOM_ELLIPSOID, G.mjGEOM_CYLINDER


def cap(kit, body, p0, p1, r, rgba, **kw):
    return kit.deco(body, CAP, rgba, fromto=[*p0, *p1], size=[r, 0, 0], **kw)


# ── Bauteile ─────────────────────────────────────────────────────────────────
def rubber_duck(kit, parent, name, pos, yaw, s, rgba):
    """Badeentchen aus Ellipsoiden; vorne = lokale +x-Achse."""
    b = parent.add_body(name=name, pos=list(pos), quat=qz(yaw))
    wing = tuple(max(0.0, c * 0.93) for c in rgba[:3]) + (1,)
    d = lambda t, rgba_, **kw: kit.deco(b, t, rgba_, shiny=0.85, spec=0.55, **kw)
    d(ELL, rgba, size=[0.050 * s, 0.039 * s, 0.031 * s], pos=[0, 0, 0.031 * s])
    d(ELL, rgba, size=[0.022 * s, 0.020 * s, 0.012 * s], pos=[-0.046 * s, 0, 0.047 * s], quat=qy(-0.6))
    for sy in (1, -1):
        d(ELL, wing, size=[0.024 * s, 0.006 * s, 0.014 * s], pos=[-0.006 * s, sy * 0.036 * s, 0.036 * s], quat=qy(-0.25))
    d(SPH, rgba, size=[0.027 * s, 0, 0], pos=[0.024 * s, 0, 0.073 * s])
    d(ELL, C["orange"], size=[0.018 * s, 0.016 * s, 0.006 * s], pos=[0.052 * s, 0, 0.066 * s], quat=qy(0.12))
    for sy in (1, -1):
        d(SPH, C["black"], size=[0.0058 * s, 0, 0], pos=[0.0445 * s, sy * 0.0125 * s, 0.081 * s])
        d(SPH, C["white"], size=[0.0019 * s, 0, 0], pos=[0.0495 * s, sy * 0.0135 * s, 0.0838 * s])
        d(ELL, C["pink"], size=[0.0055 * s, 0.002 * s, 0.0035 * s], pos=[0.038 * s, sy * 0.022 * s, 0.069 * s])
    return b


def trampoline(kit, wb):
    # Polsterring, abwechselnd rosa/hellblau
    n = 32
    for i in range(n):
        a0, a1 = 2 * math.pi * i / n, 2 * math.pi * (i + 1) / n
        p0 = [FRAME_R * math.cos(a0), FRAME_R * math.sin(a0), MAT_TOP]
        p1 = [FRAME_R * math.cos(a1), FRAME_R * math.sin(a1), MAT_TOP]
        pad_col = (C["pink"] if i % 2 else C["sky"]) if _STYLE[0] == "pastel" else \
            (C["sky"] if i % 2 else C["navy"])
        cap(kit, wb, p0, p1, 0.024, pad_col, shiny=0.7)
        am = (a0 + a1) / 2
        cap(kit, wb, [(MAT_R - 0.004) * math.cos(am), (MAT_R - 0.004) * math.sin(am), MAT_TOP - 0.004],
            [(FRAME_R - 0.012) * math.cos(am), (FRAME_R - 0.012) * math.sin(am), MAT_TOP - 0.004],
            0.0035, C["silver"], shiny=0.9, spec=0.8)
    # Stahlring unter dem Polster + Beine mit Fuessen
    for i in range(n):
        a0, a1 = 2 * math.pi * i / n, 2 * math.pi * (i + 1) / n
        cap(kit, wb, [FRAME_R * math.cos(a0), FRAME_R * math.sin(a0), MAT_TOP - 0.035],
            [FRAME_R * math.cos(a1), FRAME_R * math.sin(a1), MAT_TOP - 0.035], 0.009, C["white"], shiny=0.8)
    for k in range(6):
        a = 2 * math.pi * (k + 0.5) / 6
        top = [FRAME_R * math.cos(a), FRAME_R * math.sin(a), MAT_TOP - 0.035]
        bot = [(FRAME_R + 0.05) * math.cos(a), (FRAME_R + 0.05) * math.sin(a), 0.02]
        cap(kit, wb, top, bot, 0.013, C["lavender"] if _STYLE[0] == "pastel" else C["silver"],
            shiny=0.7)
        kit.deco(wb, SPH, C["white"], size=[0.022, 0, 0], pos=bot)
    # bewegliche Matte: Feder-Gleitgelenk, Kollisions-Achteck + runde Optik
    mat = wb.add_body(name="tramp_mat", pos=[0, 0, MAT_TOP - 0.005])
    mat.add_joint(name="tramp_mat_z", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 0, 1],
                  stiffness=MAT_K, damping=MAT_C, range=list(MAT_TRAVEL),
                  limited=mujoco.mjtLimited.mjLIMITED_TRUE)
    for i, ang in enumerate((0.0, math.pi / 4)):
        g = kit.solid(mat, BOX, (0.2, 0.2, 0.4, 0.0), group=3, name=f"tramp_mat_col{i}",
                      size=[MAT_APOTHEM, MAT_APOTHEM, 0.005], quat=qz(ang), mass=MAT_MASS / 2)
        g.solref = list(MAT_SOLREF)
    kit.deco(mat, CYL, C["mat"], shiny=0.3, spec=0.15, size=[MAT_R, 0.0040, 0])
    if _STYLE[0] == "gala":  # Wettkampftuch: feine Linien, kleiner Messingpunkt
        for r, hz, col in ((0.40, 0.0041, C["lemon"]), (0.396, 0.0042, C["mat"]),
                           (0.135, 0.0043, C["white"]), (0.131, 0.0044, C["mat"]),
                           (0.022, 0.0045, C["lemon"])):
            kit.deco(mat, CYL, col, shiny=0.4, size=[r, hz, 0])
        for ang in (0.0, math.pi / 2):
            kit.deco(mat, BOX, C["white"], size=[0.05, 0.0015, 0.0045], quat=qz(ang))
        return mat
    # Zielscheibe + Sternchen auf dem Tuch
    for r, hz, col in ((0.135, 0.0042, C["white"]), (0.120, 0.0044, C["navy"]),
                       (0.060, 0.0046, C["pink"]), (0.022, 0.0048, C["lemon"])):
        kit.deco(mat, CYL, col, shiny=0.3, size=[r, hz, 0])
    for k in range(10):
        a = 2 * math.pi * k / 10 + 0.3
        rr = 0.24 + 0.05 * (k % 2)
        kit.deco(mat, CYL, C["lemon"] if k % 2 else C["white"], emission=0.2,
                 size=[0.010, 0.0043, 0], pos=[rr * math.cos(a), rr * math.sin(a), 0])
    return mat


def diving_tower(kit, wb):
    x_back, x_front = -0.86, -0.62
    # Kollision: Brett + Plattform hinten
    board_len = BOARD_X1 - BOARD_X0
    kit.solid(wb, BOX, C["coral"], name="board", size=[board_len / 2, BOARD_HW, BOARD_HT],
              pos=[(BOARD_X0 + BOARD_X1) / 2, 0, BOARD_TOP - BOARD_HT], shiny=0.5)
    kit.solid(wb, BOX, C["mint"], name="tower_deck", size=[(x_front - x_back) / 2 + 0.03, 0.13, BOARD_HT],
              pos=[(x_back + x_front) / 2 - 0.03, 0, BOARD_TOP - 3 * BOARD_HT])
    # Brett-Deko: Mittelstreifen, Punkte, runde Spitze
    kit.deco(wb, BOX, C["white"], size=[board_len / 2 - 0.03, 0.010, 0.0006],
             pos=[(BOARD_X0 + BOARD_X1) / 2 + 0.01, 0, BOARD_TOP + 0.0003])
    for i in range(7):
        x = BOARD_X0 + 0.06 + i * (board_len - 0.1) / 6
        for sy in (1, -1):
            kit.deco(wb, CYL, C["lemon"], size=[0.009, 0.0007, 0], pos=[x, sy * 0.052, BOARD_TOP])
    cap(kit, wb, [BOARD_X1, -BOARD_HW, BOARD_TOP - BOARD_HT], [BOARD_X1, BOARD_HW, BOARD_TOP - BOARD_HT],
        BOARD_HT, C["coral"], shiny=0.5)
    # Turm: 4 Saeulen + Kreuzstreben
    for x in (x_back, x_front):
        for y in (0.11, -0.11):
            cap(kit, wb, [x, y, 0], [x, y, BOARD_TOP - 4 * BOARD_HT], 0.016,
                C["mint"] if _STYLE[0] == "pastel" else C["silver"], shiny=0.6)
            kit.deco(wb, SPH, C["white"], size=[0.024, 0, 0], pos=[x, y, 0.012])
    for z0 in (0.05, 0.47):
        z1 = z0 + 0.36
        for y in (0.11, -0.11):
            cap(kit, wb, [x_back, y, z0], [x_front, y, z1], 0.007, C["lavender"])
            cap(kit, wb, [x_back, y, z1], [x_front, y, z0], 0.007, C["lavender"])
    # Wippe (Rolle) unter dem Brett + Stuetzen
    xf = -0.47
    kit.deco(wb, CYL, C["lemon"], size=[0.016, 0.09, 0], pos=[xf, 0, BOARD_TOP - 2 * BOARD_HT - 0.016],
             quat=[math.cos(math.pi / 4), math.sin(math.pi / 4), 0, 0], shiny=0.8)
    for y in (0.075, -0.075):
        cap(kit, wb, [xf, y, 0], [xf, y, BOARD_TOP - 2 * BOARD_HT - 0.03], 0.012, C["white"], shiny=0.7)
    # Leiter hinten
    xl0, xl1 = -0.97, x_back - 0.005
    for y in (0.07, -0.07):
        cap(kit, wb, [xl0, y, 0], [xl1, y, BOARD_TOP + 0.10], 0.009, C["white"], shiny=0.7)
    for i in range(1, 12):
        t = i / 12.0
        x = xl0 + (xl1 - xl0) * t
        z = (BOARD_TOP + 0.10) * t
        rung = (C["coral"] if i % 2 else C["pink"]) if _STYLE[0] == "pastel" else C["silver"]
        cap(kit, wb, [x, 0.07, z], [x, -0.07, z], 0.007, rung, shiny=0.6)
    # Gelaender links/rechts auf der Plattform
    for y in (0.125, -0.125):
        zr = BOARD_TOP + 0.12
        cap(kit, wb, [x_back, y, zr], [x_front + 0.02, y, zr], 0.008,
            C["pink"] if _STYLE[0] == "pastel" else C["lemon"], shiny=0.7)
        for x in (x_back, x_front + 0.02):
            cap(kit, wb, [x, y, BOARD_TOP - 2 * BOARD_HT], [x, y, zr], 0.006, C["white"])
        kit.deco(wb, SPH, C["lemon"], size=[0.013, 0, 0], pos=[x_front + 0.02, y, zr])
    # Fahne
    cap(kit, wb, [x_back, -0.11, BOARD_TOP], [x_back, -0.11, BOARD_TOP + 0.34], 0.005, C["white"])
    kit.deco(wb, SPH, C["lemon"], size=[0.011, 0, 0], pos=[x_back, -0.11, BOARD_TOP + 0.345])
    kit.deco(wb, G.mjGEOM_MESH, C["pink"] if _STYLE[0] == "pastel" else C["navy"], meshname="arena_flag_big",
             pos=[x_back, -0.11, BOARD_TOP + 0.33], quat=qz(-0.5))


def flag_mesh(spec, name, w, h, t=0.002, tip_down=True):
    """Dreiecksfahne als duennes Prisma (Kante oben entlang x)."""
    if tip_down:
        tri = [(-w / 2, 0.0), (w / 2, 0.0), (0.0, -h)]
    else:  # Wimpel: Kante am Mast, Spitze nach +x
        tri = [(0.0, 0.0), (0.0, -h), (w, -h / 2)]
    v = []
    for y in (-t / 2, t / 2):
        for (x, z) in tri:
            v += [x, y, z]
    f = [0, 2, 1, 3, 4, 5, 0, 1, 4, 0, 4, 3, 1, 2, 5, 1, 5, 4, 2, 0, 3, 2, 3, 5]
    spec.add_mesh(name=name, uservert=v, userface=f)


def bunting(kit, wb, x0, x1, y, z_top, sag, colors):
    for x in (x0, x1):
        cap(kit, wb, [x, y, 0], [x, y, z_top + 0.03], 0.012, C["white"], shiny=0.7)
        kit.deco(wb, SPH, C["lemon"], size=[0.022, 0, 0], pos=[x, y, z_top + 0.05], emission=0.1)
    n = 22
    pts = []
    for i in range(n + 1):
        t = i / n
        pts.append([x0 + (x1 - x0) * t, y, z_top - sag * 4 * t * (1 - t)])
    for i in range(n):
        cap(kit, wb, pts[i], pts[i + 1], 0.0025, C["white"])
        if 0 < i < n:
            kit.deco(wb, G.mjGEOM_MESH, colors[i % len(colors)], meshname="arena_flag",
                     pos=pts[i], shiny=0.3)
    # Luftballons an den Masten
    for x, cols in ((x0, (C["pink"], C["sky"], C["lemon"])), (x1, (C["mint"], C["lavender"], C["coral"]))):
        for j, col in enumerate(cols):
            a = j * 2.1 + (0.5 if x == x1 else 0.0)
            bp = [x + 0.08 * math.cos(a), y + 0.08 * math.sin(a), z_top + 0.30 + 0.05 * j]
            cap(kit, wb, [x, y, z_top + 0.05], [bp[0], bp[1], bp[2] - 0.09], 0.0015, C["white"])
            kit.deco(wb, ELL, col, shiny=0.95, spec=0.8, size=[0.065, 0.065, 0.082], pos=bp)
            kit.deco(wb, ELL, col, size=[0.012, 0.012, 0.010], pos=[bp[0], bp[1], bp[2] - 0.085])


def bleachers(kit, wb, rng):
    cols = (C["lavender"], C["sky"], C["pink"])
    duck_cols = [C["duck"]] * 6 + [C["pink"], C["mint"], C["sky"], C["white"], C["lavender"], C["peach"]]
    y0, x0, x1 = 1.12, -0.95, 0.65
    for i in range(3):
        h = 0.09 * (i + 1)
        y = y0 + 0.15 * i
        kit.deco(wb, BOX, cols[i], shiny=0.5, size=[(x1 - x0) / 2, 0.075, h / 2], pos=[(x0 + x1) / 2, y, h / 2])
        kit.deco(wb, BOX, C["white"], size=[(x1 - x0) / 2 + 0.002, 0.077, 0.004], pos=[(x0 + x1) / 2, y, h])
        k = 0
        x = x0 + 0.10 + 0.06 * (i % 2)
        while x < x1 - 0.06:
            s = rng.uniform(1.05, 1.35)
            col = duck_cols[rng.integers(len(duck_cols))]
            yaw = math.atan2(-y, -x * 0.6) + rng.uniform(-0.25, 0.25)
            rubber_duck(kit, wb, f"fan_{i}_{k}", [x, y + rng.uniform(-0.015, 0.015), h + 0.004], yaw, s, col)
            x += rng.uniform(0.15, 0.21)
            k += 1


def sky_and_ground(kit, spec, wb, rng):
    spec.add_texture(name="arena_sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
                     builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=[0.52, 0.76, 0.98], rgb2=[1.0, 0.93, 0.86], width=512, height=3072)
    spec.add_texture(name="arena_grass", type=mujoco.mjtTexture.mjTEXTURE_2D,
                     builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                     rgb1=[0.62, 0.85, 0.52], rgb2=[0.59, 0.82, 0.49], width=512, height=512)
    m = spec.add_material(name="arena_grass", texrepeat=[10, 10], texuniform=True, reflectance=0.0)
    tex = list(m.textures); tex[int(mujoco.mjtTextureRole.mjTEXROLE_RGB)] = "arena_grass"; m.textures = tex
    wb.add_geom(name="floor", type=G.mjGEOM_PLANE, size=[0, 0, 0.05], material="arena_grass",
                contype=kit.ct, conaffinity=kit.ca, group=0)
    # runde Buehne unter allem
    kit.deco(wb, CYL, C["pink"], size=[1.55, 0.0012, 0], pos=[-0.15, 0, 0])
    kit.deco(wb, CYL, C["cream"], size=[1.50, 0.0016, 0], pos=[-0.15, 0, 0], shiny=0.2)
    # Fallmatten (kollidieren): 8 cm Schaumstoff, weicher Kontakt (PAD_SOLREF)
    ph = PAD_TOP / 2
    for name, pos, size, col in (("pad_front", [0.84, 0, ph], [0.26, 0.55, ph], C["sky"]),
                                 ("pad_left", [0.02, 0.74, ph], [0.50, 0.17, ph], C["mint"]),
                                 ("pad_right", [0.02, -0.74, ph], [0.50, 0.17, ph], C["peach"])):
        kit.solid(wb, BOX, col, name=name, size=size, pos=pos, shiny=0.5, solref=list(PAD_SOLREF))
        for sx in (-1, 1):  # Naehte
            kit.deco(wb, BOX, C["white"], size=[0.004, size[1] - 0.01, 0.0005],
                     pos=[pos[0] + sx * size[0] / 3, pos[1], PAD_TOP + 0.0003]) if size[0] < size[1] else \
                kit.deco(wb, BOX, C["white"], size=[size[0] - 0.01, 0.004, 0.0005],
                         pos=[pos[0], pos[1] + sx * size[1] / 3, PAD_TOP + 0.0003])
    # Sonne + Wolken
    sun_pos = np.array([-5.0, 4.5, 5.5])
    kit.deco(wb, SPH, C["sun"], size=[0.55, 0, 0], pos=sun_pos.tolist(), emission=1.0)
    for k in range(9):
        a = rng.uniform(0, 2 * math.pi)
        r = rng.uniform(6.0, 8.5)
        cpos = np.array([r * math.cos(a), r * math.sin(a), rng.uniform(1.6, 3.4)])
        for j in range(5):
            off = rng.normal(0, [0.35, 0.35, 0.08])
            sz = rng.uniform(0.25, 0.45)
            kit.deco(wb, ELL, C["cloud"], emission=0.55, shiny=0.1, spec=0.0,
                     size=[sz * 1.3, sz, sz * 0.7], pos=(cpos + off).tolist())
    return sun_pos


def tree(kit, wb, pos, h, crown, col):
    x, y = pos
    cap(kit, wb, [x, y, 0], [x, y, h], 0.035 * h / 0.5, (0.62, 0.45, 0.33, 1), shiny=0.2)
    kit.deco(wb, SPH, col, shiny=0.35, spec=0.15, size=[crown, 0, 0], pos=[x, y, h + crown * 0.6])
    kit.deco(wb, SPH, col, shiny=0.35, spec=0.15, size=[crown * 0.7, 0, 0],
             pos=[x + crown * 0.55, y - crown * 0.2, h + crown * 0.2])
    kit.deco(wb, SPH, col, shiny=0.35, spec=0.15, size=[crown * 0.65, 0, 0],
             pos=[x - crown * 0.5, y + crown * 0.3, h + crown * 0.25])


def scenery(kit, wb, rng):
    """Baeume, Huegel, Regenbogen im Hintergrund (reine Deko)."""
    greens = [(0.45, 0.78, 0.45, 1), (0.52, 0.84, 0.50, 1), (0.40, 0.72, 0.48, 1)]
    blossom = [(1.0, 0.74, 0.84, 1), (1.0, 0.82, 0.90, 1)]
    for k in range(26):
        a = 2 * math.pi * k / 26 + rng.uniform(-0.08, 0.08)
        r = rng.uniform(2.5, 3.6)
        col = blossom[k % 2] if k % 3 == 0 else greens[k % 3]
        tree(kit, wb, (r * math.cos(a) - 0.15, r * math.sin(a)), rng.uniform(0.35, 0.6),
             rng.uniform(0.22, 0.32), col)
    hill_cols = [(0.55, 0.80, 0.58, 1), (0.60, 0.83, 0.66, 1), (0.66, 0.86, 0.74, 1)]
    for k in range(14):
        a = 2 * math.pi * k / 14 + rng.uniform(-0.1, 0.1)
        r = rng.uniform(7.0, 9.5)
        w = rng.uniform(1.6, 2.8)
        kit.deco(wb, ELL, hill_cols[k % 3], shiny=0.1, spec=0.0, size=[w, w * 0.9, rng.uniform(0.7, 1.3)],
                 pos=[r * math.cos(a), r * math.sin(a), -0.2])
    # Regenbogen hinter der Tribuene
    bands = [(1.0, 0.55, 0.60, 1), (1.0, 0.75, 0.50, 1), (1.0, 0.92, 0.55, 1),
             (0.62, 0.90, 0.62, 1), (0.55, 0.78, 1.0, 1), (0.75, 0.65, 1.0, 1)]
    cx, cy, R0 = -0.2, 6.5, 3.6
    for b, col in enumerate(bands):
        R = R0 - b * 0.16
        n = 48
        for i in range(n):
            a0, a1 = math.pi * i / n, math.pi * (i + 1) / n
            cap(kit, wb, [cx + R * math.cos(a0), cy, R * math.sin(a0) - 0.3],
                [cx + R * math.cos(a1), cy, R * math.sin(a1) - 0.3], 0.085, col, emission=0.45, shiny=0.1)


# ── Preset "gala": Abendveranstaltung ────────────────────────────────────────
STAGE_C = (-0.15, 0.0)   # Mitte der Buehne/Arena


def gala_floor(kit, spec, wb):
    """Nachthimmel, dunkler glaenzender Hallenboden, Holzbuehne, blaue Turnmatten."""
    spec.add_texture(name="arena_sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
                     builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=[0.03, 0.035, 0.08], rgb2=[0.24, 0.18, 0.30], width=512, height=3072)
    spec.add_texture(name="arena_floor", type=mujoco.mjtTexture.mjTEXTURE_2D,
                     builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                     rgb1=[0.15, 0.16, 0.19], rgb2=[0.17, 0.18, 0.21], width=512, height=512)
    m = spec.add_material(name="arena_floor", texrepeat=[14, 14], texuniform=True, reflectance=0.18)
    tex = list(m.textures); tex[int(mujoco.mjtTextureRole.mjTEXROLE_RGB)] = "arena_floor"; m.textures = tex
    wb.add_geom(name="floor", type=G.mjGEOM_PLANE, size=[0, 0, 0.05], material="arena_floor",
                contype=kit.ct, conaffinity=kit.ca, group=0)
    cx, cy = STAGE_C
    kit.deco(wb, CYL, C["lemon"], shiny=0.8, spec=0.7, size=[1.56, 0.0010, 0], pos=[cx, cy, 0])
    kit.deco(wb, CYL, C["cream"], shiny=0.55, spec=0.35, size=[1.52, 0.0016, 0], pos=[cx, cy, 0])
    kit.deco(wb, CYL, C["lemon"], shiny=0.8, size=[1.10, 0.0018, 0], pos=[cx, cy, 0])
    kit.deco(wb, CYL, C["cream"], shiny=0.55, spec=0.35, size=[1.09, 0.0020, 0], pos=[cx, cy, 0])
    ph = PAD_TOP / 2
    for name, pos, size in (("pad_front", [0.84, 0, ph], [0.26, 0.55, ph]),
                            ("pad_left", [0.02, 0.74, ph], [0.50, 0.17, ph]),
                            ("pad_right", [0.02, -0.74, ph], [0.50, 0.17, ph])):
        kit.solid(wb, BOX, C["pad"], name=name, size=size, pos=pos, shiny=0.35, solref=list(PAD_SOLREF))
        for sx in (-1, 1):
            if size[0] < size[1]:
                kit.deco(wb, BOX, C["silver"], size=[0.003, size[1] - 0.01, 0.0005],
                         pos=[pos[0] + sx * size[0] / 3, pos[1], PAD_TOP + 0.0003])
            else:
                kit.deco(wb, BOX, C["silver"], size=[size[0] - 0.01, 0.003, 0.0005],
                         pos=[pos[0], pos[1] + sx * size[1] / 3, PAD_TOP + 0.0003])


def _seg7(kit, body, digit, cx, z0, w, h, t, rgba, emission):
    """7-Segment-Ziffer in der lokalen x-z-Ebene (Front zeigt nach -y)."""
    segs = {"a": (0, h, w, 0), "b": (w / 2, 3 * h / 4, 0, h / 2), "c": (w / 2, h / 4, 0, h / 2),
            "d": (0, 0, w, 0), "e": (-w / 2, h / 4, 0, h / 2), "f": (-w / 2, 3 * h / 4, 0, h / 2),
            "g": (0, h / 2, w, 0)}
    on = {"0": "abcdef", "1": "bc", "2": "abged", "3": "abgcd", "4": "fgbc", "5": "afgcd",
          "6": "afgedc", "7": "abc", "8": "abcdefg", "9": "abcdfg"}[digit]
    for sg in on:
        dx, dz, lx, lz = segs[sg]
        kit.deco(body, BOX, rgba, emission=emission,
                 size=[max(lx / 2, t / 2), 0.002, max(lz / 2, t / 2)], pos=[cx + dx, -0.026, z0 + dz])


def gala_scenery(kit, spec, wb, rng):
    """Bandenring, Zuschauerraenge im Dunkeln, Lichttraversen, Anzeigetafel, Lichterketten."""
    cx, cy = STAGE_C
    # Bande: dunkle Paneele mit Messingkante und LED-Streifen
    R, n = 2.75, 56
    for i in range(n):
        a = 2 * math.pi * (i + 0.5) / n
        p = [cx + R * math.cos(a), cy + R * math.sin(a)]
        q = qz(a + math.pi / 2)
        half = R * math.pi / n * 1.01
        kit.deco(wb, BOX, C["navy"], shiny=0.5, spec=0.4, size=[half, 0.02, 0.11], pos=[*p, 0.11], quat=q)
        kit.deco(wb, BOX, C["lemon"], shiny=0.9, size=[half, 0.022, 0.006], pos=[*p, 0.222], quat=q)
        kit.deco(wb, BOX, C["sky"], emission=0.55, size=[half * 0.96, 0.0225, 0.012],
                 pos=[*p, 0.11], quat=q)
    # Raenge dahinter, mit vereinzelten warmen Lichtpunkten (Publikum im Dunkeln)
    tiers = ((3.3, 0.30), (3.75, 0.60), (4.2, 0.90), (4.65, 1.20))
    for k, (r, h) in enumerate(tiers):
        m = 64
        for i in range(m):
            a = 2 * math.pi * (i + 0.5) / m
            kit.deco(wb, BOX, (0.11 + 0.02 * k, 0.12 + 0.02 * k, 0.18 + 0.02 * k, 1), shiny=0.2, spec=0.1,
                     size=[r * math.pi / m * 1.02, 0.23, h / 2],
                     pos=[cx + r * math.cos(a), cy + r * math.sin(a), h / 2], quat=qz(a + math.pi / 2))
        for _ in range(70):
            a = rng.uniform(0, 2 * math.pi)
            rr = r + rng.uniform(-0.15, 0.15)
            col = (1.0, 0.85, 0.6, 1) if rng.random() < 0.7 else (0.75, 0.85, 1.0, 1)
            kit.deco(wb, SPH, col, emission=1.0, size=[0.012, 0, 0],
                     pos=[cx + rr * math.cos(a), cy + rr * math.sin(a), h + 0.03])
    # vier Lichttraversen mit Scheinwerferkoepfen
    spots = []
    for a_deg in (-40, 40, 140, -140):
        a = math.radians(a_deg)
        base = np.array([cx + 2.45 * math.cos(a), cy + 2.45 * math.sin(a), 0.0])
        top = base + [0, 0, 2.15]
        for ox, oy in ((0.05, 0.05), (-0.05, 0.05), (0.05, -0.05), (-0.05, -0.05)):
            cap(kit, wb, base + [ox, oy, 0], top + [ox, oy, 0], 0.008, C["silver"], shiny=0.9, spec=0.8)
        for z in np.arange(0.2, 2.1, 0.25):
            cap(kit, wb, base + [0.05, 0.05, z], base + [-0.05, -0.05, z + 0.25], 0.004, C["silver"])
            cap(kit, wb, base + [-0.05, 0.05, z], base + [0.05, -0.05, z + 0.25], 0.004, C["silver"])
        kit.deco(wb, BOX, C["silver"], size=[0.09, 0.09, 0.012], pos=top.tolist())
        target = np.array([0.0, 0.0, MAT_TOP])
        d = target - top; d /= np.linalg.norm(d)
        head = top + 0.12 * d + [0, 0, -0.02]
        cq = np.zeros(4); mujoco.mju_quatZ2Vec(cq, d)
        kit.deco(wb, CYL, C["black"], shiny=0.6, size=[0.055, 0.07, 0], pos=head.tolist(), quat=cq.tolist())
        kit.deco(wb, CYL, (1.0, 0.95, 0.85, 1), emission=1.0, size=[0.045, 0.002, 0],
                 pos=(head + 0.071 * d).tolist(), quat=cq.tolist())
        spots.append((head + 0.08 * d, d))
    # Anzeigetafel hinter der Tribuene: "9.9" in Messing auf dunklem Schirm
    sb = wb.add_body(name="scoreboard", pos=[cx, 2.05, 0.0])
    for x in (-0.62, 0.62):
        cap(kit, sb, [x, 0.02, 0], [x, 0.02, 0.62], 0.014, C["silver"], shiny=0.8)
    kit.deco(sb, BOX, C["navy"], shiny=0.5, size=[0.70, 0.02, 0.27], pos=[0, 0, 0.90])
    kit.deco(sb, BOX, C["lemon"], shiny=0.9, size=[0.71, 0.018, 0.275], pos=[0, 0.004, 0.90])
    kit.deco(sb, BOX, (0.03, 0.04, 0.08, 1), emission=0.15, size=[0.66, 0.003, 0.24], pos=[0, -0.02, 0.90])
    for k, dg in enumerate("99"):
        _seg7(kit, sb, dg, -0.16 + 0.30 * k + (0.04 if k else 0), 0.74, 0.16, 0.30, 0.028, C["lemon"], 0.9)
    kit.deco(sb, SPH, C["lemon"], emission=0.9, size=[0.018, 0, 0], pos=[0.035, -0.026, 0.755])
    rubber_duck(kit, sb, "board_logo", [-0.50, -0.05, 0.70], -math.pi / 2, 2.3, C["duck"])
    rubber_duck(kit, sb, "board_logo2", [0.50, -0.05, 0.70], -math.pi / 2, 2.3, C["duck"])
    # Lichterkette ueber der Arena (statt Wimpel)
    for y, z_top, sag in ((0.88, 1.30, 0.18), (1.02, 1.55, 0.14)):
        x0, x1 = -1.05, 0.95
        for x in (x0, x1):
            cap(kit, wb, [x, y, 0], [x, y, z_top + 0.03], 0.010, C["silver"], shiny=0.8)
            kit.deco(wb, SPH, C["lemon"], shiny=0.9, size=[0.016, 0, 0], pos=[x, y, z_top + 0.04])
        m = 40
        pts = [[x0 + (x1 - x0) * i / m, y, z_top - sag * 4 * (i / m) * (1 - i / m)] for i in range(m + 1)]
        for i in range(m):
            cap(kit, wb, pts[i], pts[i + 1], 0.0012, C["black"])
            if i:
                kit.deco(wb, SPH, (1.0, 0.86, 0.6, 1), emission=1.0, size=[0.009, 0, 0],
                         pos=[pts[i][0], y, pts[i][2] - 0.012])
    # Pokal: goldene Ente auf Sockel neben der Jury
    tx, ty = 1.30, 0.90
    kit.deco(wb, CYL, C["navy"], shiny=0.5, size=[0.11, 0.16, 0], pos=[tx, ty, 0.16])
    kit.deco(wb, CYL, C["lemon"], shiny=0.9, size=[0.115, 0.006, 0], pos=[tx, ty, 0.326])
    rubber_duck(kit, wb, "trophy", [tx, ty, 0.33], math.atan2(-ty, -tx), 2.6, C["lemon"])
    return spots


def gala_lights(spec, wb, spots):
    for k, (pos, d) in enumerate(spots):
        lt = wb.add_light(pos=list(pos), dir=list(d), diffuse=[0.62, 0.58, 0.52], specular=[0.3, 0.3, 0.3],
                          castshadow=k < 2, cutoff=26.0, exponent=8.0, attenuation=[1.0, 0.0, 0.0])
        lt.type = mujoco.mjtLightType.mjLIGHT_SPOT
    lt = wb.add_light(pos=[0, 0, 4.0], dir=[0.1, 0.15, -1.0], diffuse=[0.16, 0.17, 0.22],
                      specular=[0.05, 0.05, 0.05], castshadow=False)
    lt.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
    v = spec.visual
    v.headlight.ambient = [0.24, 0.24, 0.28]
    v.headlight.diffuse = [0.18, 0.18, 0.20]
    v.headlight.specular = [0.03, 0.03, 0.03]
    v.map.fogstart = 4.5
    v.map.fogend = 12.0
    v.rgba.fog = [0.07, 0.07, 0.12, 1.0]
    v.rgba.haze = [0.30, 0.22, 0.32, 1.0]



def build_spec(seed: int = 3, style: str | None = None) -> mujoco.MjSpec:
    """style: "pastel" (Regenbogen-Kinderfest) oder "gala" (Abendveranstaltung).
    Standard: Umgebungsvariable ARENA_STYLE, sonst "pastel"."""
    style = style or os.environ.get("ARENA_STYLE", "pastel")
    if style not in PALETTES:
        raise ValueError(f"unknown style {style!r}, choose from {list(PALETTES)}")
    C.clear(); C.update(PALETTES[style]); _STYLE[0] = style
    rng = np.random.default_rng(seed)
    spec = mujoco.MjSpec.from_file(os.path.join(ROBOT_DIR, "scene_allcollisions.xml"))
    base = spec.compile()
    fl = mujoco.mj_name2id(base, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    ct, ca = int(base.geom_contype[fl]), int(base.geom_conaffinity[fl])
    # alte Boden/Himmel/Licht/Keyframes raus
    for k in list(spec.keys):
        spec.delete(k)
    spec.delete(spec.geom("floor"))
    for t in list(spec.textures):
        if t.type == mujoco.mjtTexture.mjTEXTURE_SKYBOX or t.name == "groundplane":
            spec.delete(t)
    if spec.material("groundplane") is not None:
        spec.delete(spec.material("groundplane"))
    for l in list(spec.lights):
        if l.parent.name == "world":
            spec.delete(l)

    kit = Kit(spec, ct, ca)
    wb = spec.worldbody
    flag_mesh(spec, "arena_flag", 0.06, 0.075)
    flag_mesh(spec, "arena_flag_big", 0.13, 0.09, tip_down=False)

    if style == "gala":
        gala_floor(kit, spec, wb)
        spots = gala_scenery(kit, spec, wb, rng)
    else:
        sun_pos = sky_and_ground(kit, spec, wb, rng)
        scenery(kit, wb, rng)
    trampoline(kit, wb)
    diving_tower(kit, wb)
    if style == "pastel":
        bunting(kit, wb, -1.05, 0.95, 0.88, 1.25, 0.16,
                [C["pink"], C["lemon"], C["sky"], C["mint"], C["lavender"], C["coral"]])
    arena_crowd.reset_registry()
    arena_crowd.bleachers_microducks(kit, spec, wb, rng, C)
    arena_crowd.jury(kit, spec, wb, C)
    if style == "pastel":
        rubber_duck(kit, wb, "mascot", [1.12, 0.92, 0.0], math.atan2(-0.92, -1.12), 8.0, C["duck"])
        rubber_duck(kit, wb, "mascot_baby", [1.55, 0.62, 0.0], math.atan2(-0.62, -1.55) - 0.4, 3.2, C["pink"])

    v = spec.visual
    if style == "gala":
        gala_lights(spec, wb, spots)
    else:
        # Licht: warme Sonne mit Schatten + kuehles Fuelllicht
        dsun = -sun_pos / np.linalg.norm(sun_pos)
        for (pos, d, dif, shadow) in ((sun_pos, dsun, [0.78, 0.74, 0.66], True),
                                      ([4.0, -4.0, 4.0], [-0.55, 0.55, -0.62], [0.22, 0.25, 0.30], False)):
            lt = wb.add_light(pos=list(pos), dir=list(d), diffuse=dif, specular=[0.25, 0.25, 0.25],
                              castshadow=shadow)
            lt.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
        v.headlight.ambient = [0.40, 0.40, 0.43]
        v.headlight.diffuse = [0.30, 0.30, 0.30]
        v.headlight.specular = [0.05, 0.05, 0.05]
    v.quality.shadowsize = 8192
    v.quality.offsamples = 8
    v.global_.offwidth = 1920
    v.global_.offheight = 1080
    v.map.znear = 0.005
    v.quality.numslices = 64
    v.quality.numstacks = 32
    if style == "pastel":
        v.map.fogstart = 3.0
        v.map.fogend = 9.0
        v.rgba.fog = [0.86, 0.92, 0.98, 1.0]
        v.rgba.haze = [1.0, 0.95, 0.90, 1.0]
    # Schattenkarte nur ueber der Arena (sonst grob + Wolkenschatten)
    spec.stat.extent = 2.2
    spec.stat.center = [-0.1, 0.2, 0.45]

    # Kameras
    def cam(name, pos, target, fovy=40):
        wb.add_camera(name=name, pos=list(pos), quat=look_quat(pos, target), fovy=fovy)

    cam("hero", [1.70, -2.55, 1.30], [-0.10, -0.10, 0.40], fovy=44)
    cam("side", [-0.15, -2.6, 0.75], [-0.15, 0.0, 0.55], fovy=42)
    cam("board_pov", [-1.55, 0.18, BOARD_TOP + 1.05], [0.05, 0.0, MAT_TOP], fovy=45)
    cam("low_wide", [1.9, -1.0, 0.25], [-0.25, 0.15, 0.55], fovy=50)
    cam("jury", [0.30, -0.42, 0.45], [0.86, -1.10, 0.24], fovy=55)
    cam("crowd", [0.05, 0.25, 0.40], [-0.15, 1.30, 0.20], fovy=55)
    trunk = spec.body("trunk_base")
    off = np.array([0.55, -0.85, 0.20])
    trunk.add_camera(name="follow", pos=off.tolist(), quat=look_quat(off, [0, 0, 0]),
                     mode=mujoco.mjtCamLight.mjCAMLIGHT_TRACKCOM, fovy=45)
    return spec


def stand_pose():
    m = mujoco.MjModel.from_xml_path(os.path.join(ROBOT_DIR, "scene_allcollisions.xml"))
    k = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, "STAND")
    return m.key_qpos[k].copy(), m.key_ctrl[k].copy()


def make_data(model, x=DUCK_START_X):
    """Ente steht in STAND-Pose am Brettanfang, Matte in statischer Ruhelage."""
    q, u = stand_pose()
    d = mujoco.MjData(model)
    n = len(q)
    d.qpos[:n] = q
    d.qpos[0] = x
    d.qpos[2] = q[2] + BOARD_TOP
    j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "tramp_mat_z")
    d.qpos[model.jnt_qposadr[j]] = -9.81 * MAT_MASS / MAT_K
    d.ctrl[:] = u
    mujoco.mj_forward(model, d)
    return d
