"""Build high-poly 1:1 FIA F1 car and Bahrain Sakhir circuit landmark GLB assets via Blender 5.x."""

from __future__ import annotations

import contextlib
import math
from pathlib import Path

import bmesh
import bpy
from mathutils import Vector

MODELS_DIR = Path("/Users/matt/f1-strategy-lab/web/public/models")


def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def make_pbr_material(
    name: str,
    rgba: tuple[float, float, float, float],
    metallic: float = 0.0,
    roughness: float = 0.4,
    coat_weight: float = 0.0,
    emission: tuple[float, float, float, float] | None = None,
    emission_strength: float = 0.0,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf is None:
        return mat
    bsdf.inputs["Base Color"].default_value = rgba
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = coat_weight
        bsdf.inputs["Coat Roughness"].default_value = 0.06
    if emission is not None and "Emission Color" in bsdf.inputs:
        bsdf.inputs["Emission Color"].default_value = emission
        bsdf.inputs["Emission Strength"].default_value = emission_strength
    return mat


def set_smooth(obj: bpy.types.Object, smooth: bool = True) -> None:
    mesh = obj.data
    if isinstance(mesh, bpy.types.Mesh):
        for poly in mesh.polygons:
            poly.use_smooth = smooth


def add_subsurf(obj: bpy.types.Object, levels: int = 2) -> None:
    mod = obj.modifiers.new(name="Subsurf", type="SUBSURF")
    mod.levels = levels
    mod.render_levels = levels


def loft_rings(
    name: str,
    rings: list[list[tuple[float, float, float]]],
    mat: bpy.types.Material,
    cap_start: bool = True,
    cap_end: bool = True,
    subsurf: int = 1,
) -> bpy.types.Object:
    """Create a smooth lofted mesh by bridging consecutive vertex loops."""
    mesh = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    bm = bmesh.new()

    bm_rings: list[list[bmesh.types.BMVert]] = []
    for ring in rings:
        bm_rings.append([bm.verts.new(Vector(pt)) for pt in ring])

    n_pts = len(bm_rings[0])
    for r_idx in range(len(bm_rings) - 1):
        r0 = bm_rings[r_idx]
        r1 = bm_rings[r_idx + 1]
        for i in range(n_pts):
            j = (i + 1) % n_pts
            with contextlib.suppress(ValueError):
                bm.faces.new((r0[i], r0[j], r1[j], r1[i]))

    if cap_start and len(bm_rings[0]) >= 3:
        with contextlib.suppress(ValueError):
            bm.faces.new(list(reversed(bm_rings[0])))
    if cap_end and len(bm_rings[-1]) >= 3:
        with contextlib.suppress(ValueError):
            bm.faces.new(bm_rings[-1])

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()

    obj.data.materials.append(mat)
    set_smooth(obj, True)
    if subsurf > 0:
        add_subsurf(obj, subsurf)
    return obj


def add_tube_along_points(
    name: str,
    pts: list[tuple[float, float, float]],
    radius: float,
    segments: int,
    mat: bpy.types.Material,
) -> bpy.types.Object:
    """Sweep a circular cross-section smoothly along a 3D polyline."""
    rings: list[list[tuple[float, float, float]]] = []
    vecs = [Vector(p) for p in pts]
    for i, p in enumerate(vecs):
        if i == 0:
            tan = (vecs[1] - vecs[0]).normalized()
        elif i == len(vecs) - 1:
            tan = (vecs[-1] - vecs[-2]).normalized()
        else:
            tan = (vecs[i + 1] - vecs[i - 1]).normalized()
        up = Vector((0.0, 0.0, 1.0)) if abs(tan.z) < 0.92 else Vector((1.0, 0.0, 0.0))
        side = tan.cross(up).normalized()
        binorm = side.cross(tan).normalized()
        ring = []
        for s in range(segments):
            th = (2.0 * math.pi * s) / segments
            offset = (side * math.cos(th) + binorm * math.sin(th)) * radius
            v = p + offset
            ring.append((v.x, v.y, v.z))
        rings.append(ring)
    return loft_rings(name, rings, mat, cap_start=True, cap_end=True, subsurf=1)


def add_box(
    name: str,
    size: tuple[float, float, float],
    loc: tuple[float, float, float],
    rot_deg: tuple[float, float, float],
    mat: bpy.types.Material,
    bevel: float = 0.0,
) -> bpy.types.Object:
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
    obj = bpy.context.active_object
    if obj is None:
        raise RuntimeError(f"Failed to create cube {name}")
    obj.name = name
    obj.scale = size
    obj.rotation_euler = tuple(math.radians(a) for a in rot_deg)
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
    if bevel > 0.0:
        mod = obj.modifiers.new("Bevel", "BEVEL")
        mod.width = bevel
        mod.segments = 2
    obj.data.materials.append(mat)
    set_smooth(obj, bevel > 0.0)
    return obj


def add_cylinder(
    name: str,
    radius: float,
    depth: float,
    verts: int,
    loc: tuple[float, float, float],
    rot_deg: tuple[float, float, float],
    mat: bpy.types.Material,
    bevel: float = 0.0,
) -> bpy.types.Object:
    bpy.ops.mesh.primitive_cylinder_add(vertices=verts, radius=radius, depth=depth, location=loc)
    obj = bpy.context.active_object
    if obj is None:
        raise RuntimeError(f"Failed to create cylinder {name}")
    obj.name = name
    obj.rotation_euler = tuple(math.radians(a) for a in rot_deg)
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
    if bevel > 0.0:
        mod = obj.modifiers.new("Bevel", "BEVEL")
        mod.width = bevel
        mod.segments = 2
    obj.data.materials.append(mat)
    set_smooth(obj, True)
    return obj


def add_lathe_wheel(
    name: str,
    center: tuple[float, float, float],
    outer_r: float,
    width: float,
    mat_rubber: bpy.types.Material,
    mat_stripe: bpy.types.Material,
    mat_cover: bpy.types.Material,
    mat_brake: bpy.types.Material,
) -> None:
    """Build a rounded-shoulder 18-inch F1 slick tyre with aero wheel cover and brake disc."""
    # Profile in (radial_r, axial_x) for smooth rounded F1 tyre carcass
    hw = width * 0.5
    rim_r = outer_r * 0.58
    profile = [
        (rim_r, -hw * 0.88),
        (outer_r * 0.78, -hw * 0.98),
        (outer_r * 0.94, -hw * 0.97),
        (outer_r * 0.995, -hw * 0.76),
        (outer_r, -hw * 0.35),
        (outer_r, hw * 0.35),
        (outer_r * 0.995, hw * 0.76),
        (outer_r * 0.94, hw * 0.97),
        (outer_r * 0.78, hw * 0.98),
        (rim_r, hw * 0.88),
    ]
    n_seg = 32
    rings: list[list[tuple[float, float, float]]] = []
    cx, cy, cz = center
    for r, ax in profile:
        ring = []
        for s in range(n_seg):
            th = (2.0 * math.pi * s) / n_seg
            ring.append((cx + ax, cy + r * math.cos(th), cz + r * math.sin(th)))
        rings.append(ring)
    loft_rings(f"Tyre_{name}", rings, mat_rubber, cap_start=False, cap_end=False, subsurf=1)

    # Outer compound sidewall stripe ring (Pirelli yellow/red visual accent)
    side_sign = 1.0 if cx > 0 else -1.0
    stripe_r_in = outer_r * 0.67
    stripe_r_out = outer_r * 0.74
    sx = cx + side_sign * (hw * 0.975)
    stripe_rings = [
        [
            (
                sx,
                cy + stripe_r_in * math.cos(2 * math.pi * s / n_seg),
                cz + stripe_r_in * math.sin(2 * math.pi * s / n_seg),
            )
            for s in range(n_seg)
        ],
        [
            (
                sx,
                cy + stripe_r_out * math.cos(2 * math.pi * s / n_seg),
                cz + stripe_r_out * math.sin(2 * math.pi * s / n_seg),
            )
            for s in range(n_seg)
        ],
    ]
    loft_rings(
        f"Stripe_{name}", stripe_rings, mat_stripe, cap_start=False, cap_end=False, subsurf=0
    )

    # Concave aero wheel cover + center lock nut + inner brake disc
    add_cylinder(
        f"Cover_{name}",
        rim_r * 1.02,
        width * 0.74,
        28,
        (cx, cy, cz),
        (0.0, 90.0, 0.0),
        mat_cover,
        bevel=0.004,
    )
    add_cylinder(
        f"HubNut_{name}",
        rim_r * 0.24,
        width * 0.88,
        16,
        (cx, cy, cz),
        (0.0, 90.0, 0.0),
        mat_brake,
        bevel=0.002,
    )
    add_cylinder(
        f"Brake_{name}",
        rim_r * 0.76,
        0.014,
        24,
        (cx - side_sign * hw * 0.68, cy, cz),
        (0.0, 90.0, 0.0),
        mat_brake,
    )


def build_f1_car() -> None:
    """Build high-poly 1:1 proportioned 2025/2026 ground-effect Formula 1 car."""
    clear_scene()

    livery = make_pbr_material(
        "LiveryBody", (0.94, 0.36, 0.04, 1.0), metallic=0.58, roughness=0.22, coat_weight=1.0
    )
    carbon = make_pbr_material(
        "CarbonFiber", (0.045, 0.048, 0.055, 1.0), metallic=0.24, roughness=0.38
    )
    rubber = make_pbr_material(
        "SlickRubber", (0.032, 0.033, 0.036, 1.0), metallic=0.0, roughness=0.68
    )
    wheel_cover = make_pbr_material(
        "WheelCover", (0.08, 0.085, 0.095, 1.0), metallic=0.45, roughness=0.32
    )
    tyre_stripe = make_pbr_material(
        "TyreStripe", (0.95, 0.78, 0.08, 1.0), metallic=0.05, roughness=0.35
    )
    brake_metal = make_pbr_material(
        "BrakeMetal", (0.58, 0.50, 0.42, 1.0), metallic=0.88, roughness=0.34
    )
    helmet_mat = make_pbr_material(
        "DriverHelmet", (0.95, 0.96, 0.98, 1.0), metallic=0.25, roughness=0.14, coat_weight=0.95
    )
    visor_mat = make_pbr_material(
        "HelmetVisor", (0.03, 0.06, 0.14, 1.0), metallic=0.92, roughness=0.08, coat_weight=1.0
    )
    rain_led = make_pbr_material(
        "RainLED",
        (1.0, 0.05, 0.05, 1.0),
        roughness=0.15,
        emission=(1.0, 0.08, 0.04, 1.0),
        emission_strength=6.0,
    )

    # 1. Sculpted Lofted Monocoque, Nosecone, Roll Hoop & Coke-Bottle Engine Cover
    # Each station: (y_pos, half_width, z_bottom, z_top, crown_roundness)
    fuselage_stations = [
        (0.565, 0.022, 0.046, 0.062, 0.9),  # Rounded nose tip
        (0.490, 0.044, 0.048, 0.082, 0.85),  # Mid nose
        (0.380, 0.064, 0.054, 0.114, 0.80),  # Front suspension bulkhead
        (0.250, 0.084, 0.058, 0.146, 0.75),  # Forward cockpit cowl
        (0.140, 0.096, 0.052, 0.156, 0.65),  # Cockpit front rim
        (0.020, 0.098, 0.048, 0.150, 0.55),  # Cockpit waist (driver sits here)
        (-0.075, 0.096, 0.048, 0.188, 0.75),  # Behind helmet headrest
        (-0.125, 0.082, 0.048, 0.214, 0.88),  # Overhead airbox roll hoop peak
        (-0.210, 0.076, 0.050, 0.198, 0.82),  # Engine cover forward
        (-0.310, 0.064, 0.052, 0.166, 0.78),  # Engine cover taper
        (-0.415, 0.044, 0.056, 0.126, 0.80),  # Coke-bottle rear taper
        (-0.505, 0.028, 0.068, 0.104, 0.90),  # Rear crash structure / exhaust cone
    ]
    n_prof = 16
    fuse_rings: list[list[tuple[float, float, float]]] = []
    for y, hw, zb, zt, rnd in fuselage_stations:
        zc = 0.5 * (zb + zt)
        hz = 0.5 * (zt - zb)
        ring = []
        for s in range(n_prof):
            th = (2.0 * math.pi * s) / n_prof
            # Superellipse-like aerodynamic fuselage cross section (flatter belly, arched spine)
            cx = math.cos(th)
            sz = math.sin(th)
            x = hw * (abs(cx) ** (1.0 / (0.65 + 0.35 * rnd))) * (1.0 if cx >= 0 else -1.0)
            z = zc + hz * (sz**0.88) if sz >= 0 else zc - hz * (abs(sz) ** 0.55)
            ring.append((x, y, z))
        fuse_rings.append(ring)
    loft_rings("MonocoqueFuselage", fuse_rings, livery, cap_start=True, cap_end=True, subsurf=2)

    # Dorsal Shark Fin along engine cover spine
    add_box(
        "SharkFin",
        (0.010, 0.24, 0.062),
        (0.0, -0.275, 0.178),
        (11.0, 0.0, 0.0),
        livery,
        bevel=0.002,
    )
    # Dark Airbox intake cavity at roll hoop
    add_cylinder("AirboxInlet", 0.032, 0.045, 20, (0.0, -0.095, 0.190), (88.0, 0.0, 0.0), carbon)

    # 2. Sculpted Lofted Downwash Undercut Sidepods (Left & Right)
    for sx in (-1.0, 1.0):
        # Sidepod stations: (y, x_inner, x_outer, z_bot, z_top)
        sp_stations = [
            (0.145, sx * 0.072, sx * 0.184, 0.088, 0.150),  # Overbite inlet lip
            (0.060, sx * 0.078, sx * 0.194, 0.066, 0.156),  # Full sculpted shoulder
            (-0.070, sx * 0.072, sx * 0.188, 0.052, 0.146),  # Mid undercut
            (-0.200, sx * 0.056, sx * 0.156, 0.048, 0.120),  # Downwash slope
            (-0.330, sx * 0.040, sx * 0.106, 0.048, 0.094),  # Coke-bottle exit
            (-0.425, sx * 0.026, sx * 0.056, 0.054, 0.082),  # Tail merge
        ]
        sp_rings: list[list[tuple[float, float, float]]] = []
        for y, xi, xo, zb, zt in sp_stations:
            xc = 0.5 * (xi + xo)
            hx = 0.5 * abs(xo - xi)
            zc = 0.5 * (zb + zt)
            hz = 0.5 * (zt - zb)
            ring = []
            for s in range(12):
                th = (2.0 * math.pi * s) / 12
                x = xc + hx * math.cos(th)
                z = zc + hz * math.sin(th)
                ring.append((x, y, z))
            sp_rings.append(ring)
        loft_rings(
            f"Sidepod_{'R' if sx > 0 else 'L'}",
            sp_rings,
            livery,
            cap_start=True,
            cap_end=True,
            subsurf=2,
        )
        # Dark radiator inlet recess
        add_box(
            f"RadiatorInlet_{'R' if sx > 0 else 'L'}",
            (0.088, 0.032, 0.046),
            (sx * 0.132, 0.138, 0.118),
            (0.0, 0.0, sx * -10.0),
            carbon,
            bevel=0.005,
        )

    # 3. Ground-Effect Carbon Venturi Floor, Edge Wings & Multi-Strake Rear Diffuser
    floor_stations = [
        (0.240, 0.085, 0.028, 0.044),  # Front tea-tray bib
        (0.145, 0.192, 0.024, 0.040),  # Venturi tunnel entry
        (-0.080, 0.198, 0.022, 0.038),  # Full width mid floor
        (-0.310, 0.188, 0.022, 0.038),  # Pre-rear-wheel cutout
        (-0.440, 0.136, 0.024, 0.046),  # Diffuser throat
        (-0.525, 0.126, 0.048, 0.082),  # Flared Venturi diffuser exit
    ]
    fl_rings: list[list[tuple[float, float, float]]] = []
    for y, hw, zb, zt in floor_stations:
        fl_rings.append(
            [
                (-hw, y, zb),
                (hw, y, zb),
                (hw * 0.96, y, zt),
                (-hw * 0.96, y, zt),
            ]
        )
    loft_rings("VenturiFloor", fl_rings, carbon, cap_start=True, cap_end=True, subsurf=1)
    for sx in (-1.0, 1.0):
        # Floor edge aero wing & Venturi entry fences
        add_box(
            f"FloorEdge_{'R' if sx > 0 else 'L'}",
            (0.012, 0.42, 0.018),
            (sx * 0.198, -0.075, 0.036),
            (0.0, 0.0, 0.0),
            carbon,
            0.002,
        )
        add_box(
            f"VenturiFence_{'R' if sx > 0 else 'L'}",
            (0.008, 0.12, 0.042),
            (sx * 0.155, 0.145, 0.048),
            (0.0, 0.0, sx * 12.0),
            carbon,
            0.001,
        )
    # Diffuser strakes + glowing FIA Rain LED
    for dx in (-0.085, -0.042, 0.042, 0.085):
        add_box(
            f"DiffStrake_{dx:+.2f}",
            (0.006, 0.095, 0.048),
            (dx, -0.495, 0.056),
            (-18.0, 0.0, 0.0),
            carbon,
        )
    add_box(
        "FiaRainLight",
        (0.020, 0.024, 0.042),
        (0.0, -0.528, 0.084),
        (0.0, 0.0, 0.0),
        rain_led,
        0.003,
    )

    # 4. Multi-Element Curved Aerodynamic Front Wing (4 swept planes + arched FIA endplates)
    for elem_idx, (ey, ez, chord, pitch, mat_el) in enumerate(
        [
            (0.555, 0.034, 0.068, 4.0, carbon),
            (0.515, 0.044, 0.054, 11.0, livery),
            (0.478, 0.056, 0.048, 19.0, livery),
            (0.445, 0.070, 0.040, 26.0, livery),
        ]
    ):
        # Sweep backward slightly toward outer tips like modern 2025/2026 wings
        w_rings = []
        for s_idx in range(9):
            u = (s_idx / 8.0) * 2.0 - 1.0  # -1 to +1 across width
            x = u * 0.215
            sweep_y = ey - abs(u) * 0.052
            arch_z = ez + (1.0 - u * u) * 0.008
            rad_p = math.radians(pitch)
            dy_c = chord * 0.5 * math.cos(rad_p)
            dz_c = chord * 0.5 * math.sin(rad_p)
            thick = 0.006
            w_rings.append(
                [
                    (x, sweep_y + dy_c, arch_z - dz_c),
                    (x, sweep_y, arch_z + thick),
                    (x, sweep_y - dy_c, arch_z + dz_c),
                    (x, sweep_y, arch_z - thick * 0.5),
                ]
            )
        loft_rings(
            f"FrontWingElem_{elem_idx}", w_rings, mat_el, cap_start=True, cap_end=True, subsurf=1
        )

    for sx in (-1.0, 1.0):
        # Curved sculpted FIA front wing endplates + diveplane
        add_box(
            f"FW_Endplate_{'R' if sx > 0 else 'L'}",
            (0.014, 0.145, 0.072),
            (sx * 0.218, 0.470, 0.064),
            (0.0, sx * -10.0, 0.0),
            livery,
            0.004,
        )
        add_box(
            f"FW_Diveplane_{'R' if sx > 0 else 'L'}",
            (0.018, 0.085, 0.006),
            (sx * 0.228, 0.465, 0.072),
            (14.0, 0.0, 0.0),
            carbon,
            0.001,
        )

    # 5. Multi-Element DRS Rear Wing + Beam Wing + Swan-Neck Pylons
    add_box(
        "RW_Mainplane", (0.250, 0.085, 0.015), (0.0, -0.490, 0.206), (12.0, 0.0, 0.0), carbon, 0.003
    )
    add_box(
        "RW_DRSFlap", (0.246, 0.066, 0.012), (0.0, -0.525, 0.244), (32.0, 0.0, 0.0), livery, 0.003
    )
    add_box(
        "RW_BeamWing", (0.232, 0.062, 0.010), (0.0, -0.485, 0.122), (24.0, 0.0, 0.0), carbon, 0.002
    )
    add_box(
        "DRS_ActuatorPod",
        (0.018, 0.065, 0.026),
        (0.0, -0.500, 0.248),
        (10.0, 0.0, 0.0),
        carbon,
        0.004,
    )
    for sx in (-1.0, 1.0):
        add_box(
            f"RW_Endplate_{'R' if sx > 0 else 'L'}",
            (0.012, 0.145, 0.175),
            (sx * 0.130, -0.495, 0.186),
            (0.0, 0.0, 0.0),
            carbon,
            0.004,
        )
        add_box(
            f"RW_SwanPylon_{'R' if sx > 0 else 'L'}",
            (0.008, 0.062, 0.115),
            (sx * 0.022, -0.462, 0.168),
            (-16.0, 0.0, 0.0),
            carbon,
            0.002,
        )

    # 6. Curved Tubular Titanium Halo, Driver Helmet, Visor & Wing Mirrors
    halo_center = [(0.0, 0.165, 0.148), (0.0, 0.140, 0.185), (0.0, 0.105, 0.204)]
    add_tube_along_points("HaloCenterPillar", halo_center, 0.0085, 10, carbon)
    for sx in (-1.0, 1.0):
        halo_arc = [
            (0.0, 0.105, 0.204),
            (sx * 0.048, 0.088, 0.205),
            (sx * 0.084, 0.036, 0.201),
            (sx * 0.094, -0.028, 0.188),
            (sx * 0.088, -0.075, 0.168),
        ]
        add_tube_along_points(f"HaloHoop_{'R' if sx > 0 else 'L'}", halo_arc, 0.0095, 10, carbon)
        # Side Wing Mirrors
        add_box(
            f"MirrorBody_{'R' if sx > 0 else 'L'}",
            (0.042, 0.026, 0.018),
            (sx * 0.142, 0.115, 0.165),
            (0.0, 0.0, sx * -12.0),
            livery,
            0.004,
        )
        add_box(
            f"MirrorStalk_{'R' if sx > 0 else 'L'}",
            (0.056, 0.010, 0.006),
            (sx * 0.114, 0.115, 0.156),
            (0.0, sx * 12.0, 0.0),
            carbon,
        )

    # Driver Helmet & Reflective Visor inside cockpit
    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=24, ring_count=16, radius=0.042, location=(0.0, 0.012, 0.162)
    )
    helmet = bpy.context.active_object
    if helmet is None:
        raise RuntimeError("Failed to create helmet sphere")
    helmet.name = "DriverHelmet"
    helmet.scale = (0.94, 1.08, 0.96)
    bpy.ops.object.transform_apply(scale=True)
    helmet.data.materials.append(helmet_mat)
    set_smooth(helmet, True)

    add_cylinder("HelmetVisor", 0.041, 0.024, 24, (0.0, 0.018, 0.166), (8.0, 0.0, 0.0), visor_mat)

    # 7. High-Detail 18-Inch Slick Wheels & Multi-Link Carbon Suspension
    wheel_specs = [
        ("FL", -0.195, 0.345, 0.092, 0.086),
        ("FR", 0.195, 0.345, 0.092, 0.086),
        ("RL", -0.195, -0.355, 0.096, 0.106),
        ("RR", 0.195, -0.355, 0.096, 0.106),
    ]
    for tag, wx, wy, wrad, wwid in wheel_specs:
        add_lathe_wheel(
            tag, (wx, wy, wrad), wrad, wwid, rubber, tyre_stripe, wheel_cover, brake_metal
        )
        sx = -1.0 if wx < 0 else 1.0
        # Upper & Lower carbon A-arm wishbones + diagonal pushrod
        add_tube_along_points(
            f"SuspU1_{tag}",
            [(sx * 0.068, wy + 0.042, wrad + 0.030), (sx * 0.168, wy, wrad + 0.022)],
            0.0055,
            8,
            carbon,
        )
        add_tube_along_points(
            f"SuspU2_{tag}",
            [(sx * 0.068, wy - 0.042, wrad + 0.028), (sx * 0.168, wy, wrad + 0.022)],
            0.0055,
            8,
            carbon,
        )
        add_tube_along_points(
            f"SuspL1_{tag}",
            [(sx * 0.058, wy + 0.036, wrad - 0.028), (sx * 0.168, wy, wrad - 0.024)],
            0.0055,
            8,
            carbon,
        )
        add_tube_along_points(
            f"SuspL2_{tag}",
            [(sx * 0.058, wy - 0.036, wrad - 0.028), (sx * 0.168, wy, wrad - 0.024)],
            0.0055,
            8,
            carbon,
        )
        add_tube_along_points(
            f"Pushrod_{tag}",
            [(sx * 0.062, wy + 0.008, wrad + 0.038), (sx * 0.162, wy, wrad - 0.018)],
            0.0045,
            8,
            carbon,
        )

    out_path = MODELS_DIR / "f1_car.glb"
    bpy.ops.export_scene.gltf(
        filepath=str(out_path),
        export_format="GLB",
        export_yup=True,
        export_apply=True,
    )
    print(f"Exported {out_path} ({out_path.stat().st_size // 1024} KB)")


def build_sakhir_tower() -> None:
    """Build iconic Bahrain International Circuit Sakhir VIP Control Tower."""
    clear_scene()
    concrete = make_pbr_material(
        "TowerConcrete", (0.90, 0.88, 0.84, 1.0), metallic=0.05, roughness=0.45
    )
    accent_red = make_pbr_material(
        "BahrainRed", (0.78, 0.10, 0.14, 1.0), metallic=0.2, roughness=0.32
    )
    glass = make_pbr_material(
        "TowerGlass",
        (0.08, 0.16, 0.24, 1.0),
        metallic=0.85,
        roughness=0.10,
        coat_weight=1.0,
        emission=(0.95, 0.72, 0.42, 1.0),
        emission_strength=0.65,
    )
    steel = make_pbr_material("TowerSpire", (0.82, 0.84, 0.88, 1.0), metallic=0.9, roughness=0.22)

    # Flared tapered fluted central shaft (iconic Sakhir hourglass silhouette)
    shaft_stations = [
        (0.0, 0.62),
        (0.8, 0.48),
        (1.8, 0.36),
        (2.8, 0.34),
        (3.4, 0.46),
        (3.8, 0.78),
    ]
    rings = []
    for z, rad in shaft_stations:
        ring = []
        for s in range(24):
            th = (2.0 * math.pi * s) / 24
            flute = 1.0 + 0.06 * math.cos(th * 8.0)
            ring.append((rad * flute * math.cos(th), rad * flute * math.sin(th), z))
        rings.append(ring)
    loft_rings("SakhirShaft", rings, concrete, cap_start=True, cap_end=True, subsurf=1)

    # Cantilevered VIP saucer deck, glowing glass observation floor, and upper roof crown
    add_cylinder("LowerDeckSlab", 1.18, 0.16, 36, (0.0, 0.0, 3.88), (0.0, 0.0, 0.0), concrete, 0.03)
    add_cylinder("GlassObservatory", 1.02, 0.46, 36, (0.0, 0.0, 4.18), (0.0, 0.0, 0.0), glass)
    add_cylinder(
        "UpperDeckCrown", 1.24, 0.18, 36, (0.0, 0.0, 4.48), (0.0, 0.0, 0.0), concrete, 0.04
    )
    add_cylinder("RedAccentRing", 1.255, 0.055, 36, (0.0, 0.0, 4.48), (0.0, 0.0, 0.0), accent_red)
    add_cylinder("UpperControlCore", 0.56, 0.38, 28, (0.0, 0.0, 4.74), (0.0, 0.0, 0.0), glass)
    add_cylinder("TopCap", 0.64, 0.10, 28, (0.0, 0.0, 4.96), (0.0, 0.0, 0.0), concrete, 0.02)
    add_cylinder("AntennaSpire", 0.045, 1.35, 12, (0.0, 0.0, 5.64), (0.0, 0.0, 0.0), steel)

    out_path = MODELS_DIR / "sakhir_tower.glb"
    bpy.ops.export_scene.gltf(
        filepath=str(out_path), export_format="GLB", export_yup=True, export_apply=True
    )
    print(f"Exported {out_path} ({out_path.stat().st_size // 1024} KB)")


def build_pit_building() -> None:
    """Build realistic multi-bay F1 Pit Lane Garages & Paddock Club complex."""
    clear_scene()
    white_arch = make_pbr_material(
        "PitWhite", (0.92, 0.91, 0.89, 1.0), metallic=0.08, roughness=0.38
    )
    dark_garage = make_pbr_material(
        "GarageInterior", (0.07, 0.08, 0.10, 1.0), metallic=0.2, roughness=0.65
    )
    paddock_glass = make_pbr_material(
        "PaddockGlass",
        (0.06, 0.12, 0.20, 1.0),
        metallic=0.82,
        roughness=0.12,
        emission=(1.0, 0.82, 0.56, 1.0),
        emission_strength=0.55,
    )
    bay_light = make_pbr_material(
        "GarageLight",
        (1.0, 0.96, 0.90, 1.0),
        roughness=0.1,
        emission=(1.0, 0.95, 0.84, 1.0),
        emission_strength=2.8,
    )
    red_trim = make_pbr_material(
        "PitRedTrim", (0.82, 0.11, 0.14, 1.0), metallic=0.15, roughness=0.35
    )

    # Core building volume (X = width along track, Y = depth, Z = height)
    add_box("PitGarageCore", (6.8, 1.25, 0.72), (0.0, 0.0, 0.36), (0.0, 0.0, 0.0), dark_garage)
    add_box(
        "UpperPaddockDeck", (7.0, 1.45, 0.68), (0.0, -0.05, 1.06), (0.0, 0.0, 0.0), paddock_glass
    )
    add_box(
        "MidDeckBalcony", (7.25, 1.85, 0.12), (0.0, 0.12, 0.74), (0.0, 0.0, 0.0), white_arch, 0.02
    )
    add_box("RoofCanopy", (7.45, 2.25, 0.14), (0.0, 0.24, 1.46), (0.0, 0.0, 0.0), white_arch, 0.03)
    add_box("FasciaStripe", (7.46, 0.08, 0.06), (0.0, 1.35, 1.46), (0.0, 0.0, 0.0), red_trim)

    # 10 pit garage pillars & illuminated garage bay strips
    for i in range(11):
        px = -3.3 + i * 0.66
        add_box(
            f"GaragePillar_{i}", (0.10, 0.18, 0.72), (px, 0.62, 0.36), (0.0, 0.0, 0.0), white_arch
        )
        if i < 10:
            add_box(
                f"BayStrip_{i}",
                (0.50, 0.12, 0.05),
                (px + 0.33, 0.56, 0.64),
                (0.0, 0.0, 0.0),
                bay_light,
            )

    out_path = MODELS_DIR / "pit_building.glb"
    bpy.ops.export_scene.gltf(
        filepath=str(out_path), export_format="GLB", export_yup=True, export_apply=True
    )
    print(f"Exported {out_path} ({out_path.stat().st_size // 1024} KB)")


def build_grandstand() -> None:
    """Build Bahrain Main Grandstand with stepped seating and white tensile sail-roof canopies."""
    clear_scene()
    concrete = make_pbr_material(
        "StandConcrete", (0.76, 0.75, 0.72, 1.0), metallic=0.05, roughness=0.68
    )
    seats = make_pbr_material("StandSeats", (0.14, 0.18, 0.26, 1.0), metallic=0.1, roughness=0.55)
    sail = make_pbr_material("TensileSail", (0.96, 0.96, 0.94, 1.0), metallic=0.02, roughness=0.42)
    steel = make_pbr_material("StandSteel", (0.72, 0.75, 0.80, 1.0), metallic=0.85, roughness=0.28)

    # 6 stepped seating tiers
    for t in range(6):
        add_box(
            f"Tier_{t}",
            (5.6, 0.30, 0.16),
            (0.0, -0.75 + t * 0.28, 0.16 + t * 0.15),
            (0.0, 0.0, 0.0),
            concrete,
        )
        add_box(
            f"Seats_{t}",
            (5.45, 0.20, 0.06),
            (0.0, -0.72 + t * 0.28, 0.27 + t * 0.15),
            (0.0, 0.0, 0.0),
            seats,
        )
    add_box("RearWall", (5.6, 0.18, 1.35), (0.0, 0.88, 0.68), (0.0, 0.0, 0.0), concrete)

    # 4 arched white tensile canopy bays + steel masts
    for b in range(4):
        bx = -2.1 + b * 1.4
        add_cylinder(f"Mast_{b}", 0.045, 2.05, 12, (bx, 0.86, 1.05), (-14.0, 0.0, 0.0), steel)
        # Sculpted arched canopy roof loft
        canopy_rings = []
        for s in range(7):
            u = (s / 6.0) * 2.0 - 1.0
            x = bx + u * 0.68
            arch_z = 1.88 + (1.0 - u * u) * 0.24
            canopy_rings.append(
                [
                    (x, -0.82, arch_z - 0.18),
                    (x, 0.10, arch_z + 0.04),
                    (x, 0.96, arch_z - 0.08),
                    (x, 0.10, arch_z - 0.01),
                ]
            )
        loft_rings(f"SailCanopy_{b}", canopy_rings, sail, cap_start=True, cap_end=True, subsurf=1)

    out_path = MODELS_DIR / "grandstand.glb"
    bpy.ops.export_scene.gltf(
        filepath=str(out_path), export_format="GLB", export_yup=True, export_apply=True
    )
    print(f"Exported {out_path} ({out_path.stat().st_size // 1024} KB)")


def build_floodlight_tower() -> None:
    """Build Bahrain curved stadium floodlight lattice mast."""
    clear_scene()
    steel = make_pbr_material("TowerSteel", (0.78, 0.80, 0.84, 1.0), metallic=0.86, roughness=0.28)
    housing = make_pbr_material(
        "LampHousing", (0.12, 0.14, 0.18, 1.0), metallic=0.55, roughness=0.40
    )
    bulb = make_pbr_material(
        "FloodLED",
        (1.0, 0.96, 0.88, 1.0),
        roughness=0.08,
        emission=(1.0, 0.94, 0.82, 1.0),
        emission_strength=5.5,
    )

    add_cylinder("BasePlinth", 0.22, 0.24, 18, (0.0, 0.0, 0.12), (0.0, 0.0, 0.0), steel, 0.02)
    mast_pts = [(0.0, 0.0, 0.20), (0.0, 0.02, 1.30), (0.0, 0.16, 2.40), (0.0, 0.42, 3.35)]
    add_tube_along_points("CurvedMast", mast_pts, 0.075, 14, steel)

    add_box("HeadFrame", (0.76, 0.14, 0.46), (0.0, 0.50, 3.48), (-22.0, 0.0, 0.0), housing, 0.018)
    for row in (-0.11, 0.0, 0.11):
        for col in (-0.24, -0.08, 0.08, 0.24):
            add_box(
                f"Lamp_{row:.2f}_{col:.2f}",
                (0.12, 0.04, 0.075),
                (col, 0.57, 3.48 + row),
                (-22.0, 0.0, 0.0),
                bulb,
            )

    out_path = MODELS_DIR / "floodlight_tower.glb"
    bpy.ops.export_scene.gltf(
        filepath=str(out_path), export_format="GLB", export_yup=True, export_apply=True
    )
    print(f"Exported {out_path} ({out_path.stat().st_size // 1024} KB)")


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    build_f1_car()
    build_sakhir_tower()
    build_pit_building()
    build_grandstand()
    build_floodlight_tower()


if __name__ == "__main__":
    main()
