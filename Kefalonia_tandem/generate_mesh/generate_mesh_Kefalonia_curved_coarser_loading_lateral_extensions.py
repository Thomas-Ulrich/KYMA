import argparse
import csv
import math
from pathlib import Path

import gmsh
import numpy as np
from pyproj import Transformer
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq, minimize_scalar
from shapely import from_wkt


SOUTH = "KefaloniaTransformFaultSouth"
NORTH = "KefaloniaTransformFaultNorth"
DUPLEX = "Duplex"
KTF_EXTENSION_LENGTH = 40.0  # km
MEDIAN = "KefaloniaTransformFaultMedian"

fault_data = {
    "SouthernThrust": {"dip": 30, "dip_azimuth": 20, "extrusion_depth": -10, "id": 1},
    "NorthernThurst": {"dip": 30, "dip_azimuth": 20, "extrusion_depth": -10, "id": 2},
    SOUTH: {"dip": 75, "dip_azimuth": 90, "extrusion_depth": -50, "id": 3},
    NORTH: {"dip": 75, "dip_azimuth": 90, "extrusion_depth": -50, "id": 4},
    DUPLEX: {"dip": 90, "dip_azimuth": 90, "extrusion_depth": -25, "id": 5},
}

PHYSICAL_IDS = {SOUTH: 3, NORTH: 3, DUPLEX: 3}
DEEP_PHYSICAL_IDS = {SOUTH: 5, NORTH: 5}
MEDIAN_TAGS = (3, 5)

ZMIN, ZMAX = -300, 0.0
CLOSURE_START_Z = -10
MERGE_Z = -25
LOADING_Z = -30
BOX_MARGIN = 300
FAULT_MESH_SIZE = 2.0  # km, near the active fault down to MERGE_Z
COARSE_FAULT_MESH_SIZE = 10.0  # km, below MERGE_Z and on the extensions
CLOSURE_STEP = FAULT_MESH_SIZE  # km, scaffold spacing through the bend
MERGE_SLOPE = 0.5  # slope of the closure weight at t=1, before the walls join
MAX_MESH_SIZE = 50
TOL = 1e-6  # km

model = gmsh.model
occ = model.occ
projection = Transformer.from_crs(
    "EPSG:4326",
    "+proj=tmerc +datum=WGS84 +k=0.9996 +lon_0=20.8 +lat_0=38.50 +units=km",
    always_xy=True,
)


def read_traces(path):
    traces = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream, skipinitialspace=True)
        rows.fieldnames = [name.strip() for name in (rows.fieldnames or [])]
        if not {"WKT", "id"}.issubset(rows.fieldnames):
            raise ValueError(f"{path} must contain WKT and id columns.")
        for row in rows:
            trace_id = int(row["id"])
            if trace_id in traces:
                raise ValueError(f"Duplicate trace ID {trace_id} in {path}.")
            traces[trace_id] = row["WKT"]

    missing = {fault_data[name]["id"] for name in PHYSICAL_IDS} - traces.keys()
    if missing:
        raise ValueError(f"Missing trace IDs in {path}: {sorted(missing)}")
    return traces


def projected_trace(name, traces):
    trace = from_wkt(traces[fault_data[name]["id"]])
    if trace.geom_type == "LineString":
        line = trace
    elif trace.geom_type == "MultiLineString" and len(trace.geoms) == 1:
        line = trace.geoms[0]
    else:
        raise ValueError(f"{name} must have one continuous trace.")

    return np.array([
        (*projection.transform(lon, lat), ZMAX) for lon, lat in line.coords
    ])


def extend_duplex_east(coords):
    # Extend the three-point quadratic curve from [0, 1] to [0, 1.25].
    if len(coords) != 3:
        raise ValueError("Eastward duplex extrapolation requires three trace points.")

    reverse = coords[0][0] > coords[-1][0]
    start, control, end = reversed(coords) if reverse else coords
    t = 1.25
    new_control = tuple(a + t * (b - a) for a, b in zip(start, control))
    new_end = tuple(
        a + 2 * t * (b - a) + t * t * ((c - b) - (b - a))
        for a, b, c in zip(start, control, end)
    )
    result = (start, new_control, new_end)
    return result[::-1] if reverse else result


def extrusion_vector(info):
    depth = info["extrusion_depth"]
    if info["dip"] == 90:
        return 0.0, 0.0, depth

    offset = abs(depth) / math.tan(math.radians(info["dip"]))
    azimuth = math.radians(info["dip_azimuth"])
    return offset * math.sin(azimuth), offset * math.cos(azimuth), depth


def boundary(entity, dimension):
    return {
        tag for dim, tag in model.getBoundary([entity], oriented=False)
        if dim == dimension
    }


def split_ktf_traces(traces):
    curves = []
    keep_endpoints = []
    for name, select in ((SOUTH, min), (NORTH, max)):
        coords = projected_trace(name, traces)
        points = [occ.addPoint(*xyz) for xyz in coords]
        curves.append((1, occ.addBSpline(points)))
        keep_endpoints.append(select((coords[0], coords[-1]), key=lambda p: p[1]))

    _, fragments = occ.fragment(curves[:1], curves[1:])
    occ.synchronize()

    retained = {}
    discarded = []
    for name, mapped, endpoint in zip((SOUTH, NORTH), fragments, keep_endpoints):
        pieces = list(dict.fromkeys(piece for piece in mapped if piece[0] == 1))
        if len(pieces) != 3:
            raise RuntimeError(f"Expected two interior crossings on {name}.")

        ends = {piece: boundary(piece, 0) for piece in pieces}
        outer = [
            piece for piece in pieces
            if any(
                math.dist(model.getValue(0, point, []), endpoint) < TOL
                for point in ends[piece]
            )
        ]
        if len(outer) != 1:
            raise RuntimeError(f"Could not identify the outer branch of {name}.")

        middle = [
            piece for piece in pieces
            if piece != outer[0] and ends[piece] & ends[outer[0]]
        ]
        if len(middle) != 1:
            raise RuntimeError(f"Could not identify the loop branch of {name}.")

        retained[name] = (outer[0], middle[0])
        discarded.extend(piece for piece in pieces if piece not in retained[name])

    occ.remove(discarded, recursive=True)
    return retained


def sample_curve(curve):
    lo, hi = model.getParametrizationBounds(*curve)
    parameters = np.linspace(lo[0], hi[0], 4097)
    return model.getValue(*curve, parameters).reshape(-1, 3)[:, :2]


def arc_stations(points):
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    return np.r_[0, np.cumsum(lengths)]


def resample(points, count):
    distance = arc_stations(points)
    stations = np.linspace(0, distance[-1], count)
    return np.column_stack([
        np.interp(stations, distance, axis) for axis in points.T
    ])


class FaultGeometry:
    """Evaluate the continuous surfaces behind the linear meshing scaffold."""

    def __init__(self, vector, loops, tail_splines, tails, duplex):
        west, east = loops[SOUTH][[0, -1]]
        self.west_x, self.east_x = west[0], east[0]
        self.vector = vector
        self.walls = {
            name: CubicSpline(xy[:, 0], xy[:, 1], extrapolate=False)
            for name, xy in loops.items()
        }
        self.tail_splines = tail_splines
        self.tails = tails
        self.a, self.b, self.c = duplex if duplex[0, 0] < duplex[-1, 0] else duplex[::-1]
        if not self.a[0] < self.b[0] < self.c[0]:
            raise ValueError("The duplex curve must be monotonic in easting.")
        self.contacts = {}

    def shift(self, z):
        return self.vector[:2] * (z / self.vector[2])

    def wall_y(self, name, x, z):
        dx, dy = self.shift(z)
        x0 = np.clip(x - dx, self.west_x, self.east_x)
        south_y, north_y = self.walls[SOUTH](x0), self.walls[NORTH](x0)
        mean_y = (south_y + north_y) / 2
        if name == MEDIAN or z <= MERGE_Z:
            return mean_y + dy
        t = np.clip((CLOSURE_START_Z - z) / (CLOSURE_START_Z - MERGE_Z), 0, 1)
        blend = t * t * ((3 - MERGE_SLOPE) - (2 - MERGE_SLOPE) * t)
        # A nonzero slope at the merge leaves room for the last layer of tetrahedra.
        branch_y = south_y if name == SOUTH else north_y
        return branch_y + blend * (mean_y - branch_y) + dy

    def duplex_xy(self, t):
        return (1 - t)**2 * self.a + 2 * t * (1 - t) * self.b + t**2 * self.c

    def duplex_parameter(self, x):
        return brentq(lambda t: self.duplex_xy(t)[0] - x, 0, 1)

    def contact(self, name, z):
        if z <= MERGE_Z:
            name, z = MEDIAN, MERGE_Z
        key = name, z
        if key not in self.contacts:
            dx, _ = self.shift(z)
            low = max(self.west_x + dx, self.a[0])
            high = min(self.east_x + dx, self.c[0])
            if low >= high:
                raise RuntimeError(f"Fault 5 does not cross {name} at z={z:g} km.")

            def gap(t):
                x, y = self.duplex_xy(t)
                return y - self.wall_y(name, x, z)

            t0, t1 = map(self.duplex_parameter, (low, high))
            if gap(t0) * gap(t1) > 0:
                raise RuntimeError(f"Fault 5 does not cross {name} at z={z:g} km.")
            self.contacts[key] = self.duplex_xy(brentq(gap, t0, t1))
        return self.contacts[key]

    def set_scaffold_contacts(self, depths):
        self.depths = np.array(sorted(z for z in depths if z >= MERGE_Z))
        self.contact_x = {
            name: [self.contact(name, z)[0] for z in self.depths]
            for name in (SOUTH, NORTH)
        }

    def scaffold_contact_x(self, name, z):
        return np.interp(z, self.depths, self.contact_x[name])

    def tail_xy(self, name, xy, z):
        # Recover the trace station from the linear extrusion at this depth.
        shift = self.shift(z)
        stations, spline = self.tail_splines[name]
        tail = self.tails[name]
        edges = np.diff(tail, axis=0)
        delta = xy - shift - tail[:-1]
        along = np.clip(np.sum(delta * edges, axis=1) / np.sum(edges**2, axis=1), 0, 1)
        segment = np.argmin(np.sum((delta - along[:, None] * edges)**2, axis=1))
        station = stations[segment] + along[segment] * (stations[segment + 1] - stations[segment])
        return spline(station) + shift

    def target_node(self, xyz, owners):
        x, y, z = xyz
        # Intersection edges must use the same target from all incident surfaces.
        if DUPLEX in owners:
            if len(owners) > 1:
                wall = SOUTH if SOUTH in owners else NORTH
                x, y = self.contact(wall, z)
            else:
                first, last = sorted((SOUTH, NORTH), key=lambda name: self.scaffold_contact_x(name, z))
                source = [self.scaffold_contact_x(name, z) for name in (first, last)]
                target = [self.contact(name, z)[0] for name in (first, last)]
                x = np.interp(x, source, target)
                x = np.clip(x, self.a[0], self.c[0])
                _, y = self.duplex_xy(self.duplex_parameter(x))
        elif SOUTH + "_outer" in owners:
            x, y = self.tail_xy(SOUTH, xyz[:2], z)
        elif NORTH + "_outer" in owners:
            x, y = self.tail_xy(NORTH, xyz[:2], z)
        elif SOUTH + "_extension" in owners:
            x, y = self.tail_xy(SOUTH + "_extension", xyz[:2], z)
        elif NORTH + "_extension" in owners:
            x, y = self.tail_xy(NORTH + "_extension", xyz[:2], z)
        else:
            wall = MEDIAN if MEDIAN in owners else SOUTH if SOUTH in owners else NORTH
            dx, _ = self.shift(z)
            lo, hi = self.west_x + dx, self.east_x + dx
            if wall != MEDIAN and z > MERGE_Z:
                source = self.scaffold_contact_x(wall, z)
                contact = self.contact(wall, z)[0]
                if x < source:
                    hi = contact
                else:
                    lo = contact
            projected_x = np.clip(x, lo, hi)
            radius = math.hypot(projected_x - x, self.wall_y(wall, projected_x, z) - y)
            low, high = max(lo, x - radius), min(hi, x + radius)
            if high - low > TOL:
                def distance_squared(q):
                    return (q - x)**2 + (self.wall_y(wall, q, z) - y)**2

                projected_x = minimize_scalar(
                    distance_squared, bounds=(low, high), method="bounded",
                    options={"xatol": TOL},
                ).x
            x = projected_x
            y = self.wall_y(wall, x, z)
        return np.array((x, y, z))


def make_sections(traces):
    vector = np.array(extrusion_vector(fault_data[SOUTH]))
    if not np.array_equal(vector, extrusion_vector(fault_data[NORTH])):
        raise ValueError("Both KTF branches must have the same extrusion vector.")
    if not vector[2] < LOADING_Z < MERGE_Z < CLOSURE_START_Z < ZMAX:
        raise ValueError("Invalid order of depth interfaces.")
    if fault_data[DUPLEX]["extrusion_depth"] != MERGE_Z:
        raise ValueError("Fault 5 must end at the merge depth.")
    if fault_data[DUPLEX]["dip"] != 90:
        raise ValueError("The closure construction requires vertical fault 5.")

    retained = split_ktf_traces(traces)
    occ.synchronize()

    tails, deep_tails, tail_splines, loops = {}, {}, {}, {}
    for name, (tail, loop) in retained.items():
        tail_points = sample_curve(tail)
        distance = arc_stations(tail_points)
        stations = np.linspace(0, distance[-1], 1 + math.ceil(distance[-1] / FAULT_MESH_SIZE))
        spline = CubicSpline(distance, tail_points)
        tail_splines[name] = stations, spline
        tails[name] = spline(stations)
        deep_stations = np.linspace(
            0, distance[-1], 1 + math.ceil(distance[-1] / COARSE_FAULT_MESH_SIZE)
        )
        deep_tails[name] = spline(deep_stations)

        # Extend only the free end of the outer KTF branch. OCC may orient
        # the sampled curve in either direction, so locate the CSV endpoint.
        trace = projected_trace(name, traces)[:, :2]
        endpoint = (min if name == SOUTH else max)(trace[[0, -1]], key=lambda p: p[1])
        at_start = np.linalg.norm(tail_points[0] - endpoint) < np.linalg.norm(tail_points[-1] - endpoint)
        end_station = distance[0] if at_start else distance[-1]
        if np.linalg.norm(spline(end_station) - endpoint) > 10 * TOL:
            raise RuntimeError(f"Could not locate the free endpoint of {name}.")
        tangent = spline(end_station, 1) * (-1 if at_start else 1)
        tangent /= np.linalg.norm(tangent)
        start = spline(end_station)
        end = start + KTF_EXTENSION_LENGTH * tangent
        extension_stations = np.linspace(
            0, KTF_EXTENSION_LENGTH, 1 + math.ceil(KTF_EXTENSION_LENGTH / COARSE_FAULT_MESH_SIZE)
        )
        extension_spline = CubicSpline([0, KTF_EXTENSION_LENGTH], [start, end], axis=0)
        extension_key = name + "_extension"
        tail_splines[extension_key] = extension_stations, extension_spline
        tails[extension_key] = extension_spline(extension_stations)

        xy = sample_curve(loop)
        if xy[0, 0] > xy[-1, 0]:
            xy = xy[::-1]
        if np.any(np.diff(xy[:, 0]) <= 0):
            raise ValueError(f"The loop of {name} must be monotonic in easting.")
        loops[name] = xy

    west, east = loops[SOUTH][[0, -1]]
    if not np.allclose(loops[NORTH][[0, -1]], [west, east], rtol=0, atol=TOL):
        raise RuntimeError("The KTF loop must share both endpoints.")

    loops[NORTH][[0, -1]] = west, east
    dense_x = np.linspace(west[0], east[0], 2049)
    duplex = np.asarray(extend_duplex_east(projected_trace(DUPLEX, traces)))[:, :2]
    geometry = FaultGeometry(vector, loops, tail_splines, tails, duplex)

    depth_boundaries = (ZMAX, CLOSURE_START_Z, MERGE_Z, LOADING_Z, vector[2])
    depths = [ZMAX]
    for top, bottom in zip(depth_boundaries, depth_boundaries[1:]):
        if top <= MERGE_Z:
            step = COARSE_FAULT_MESH_SIZE
        else:
            step = CLOSURE_STEP if top == CLOSURE_START_Z else FAULT_MESH_SIZE
        bands = math.ceil((top - bottom) / step)
        depths.extend(np.linspace(top, bottom, bands + 1)[1:])
    geometry.set_scaffold_contacts(depths)

    def split_wall(name, z):
        x = dense_x + geometry.shift(z)[0]
        xy = np.column_stack((x, geometry.wall_y(name, x, z)))
        contact = geometry.contact(name, z)
        west_part = np.vstack((xy[xy[:, 0] < contact[0]], contact))
        east_part = np.vstack((contact, xy[xy[:, 0] > contact[0]]))
        return west_part, east_part, contact

    def point_count(paths):
        longest = max(
            np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
            for path in paths
        )
        return max(2, 1 + math.ceil(longest / FAULT_MESH_SIZE))

    # Find the longest path in each strip before choosing point counts.
    wall_parts = {}
    fault5_paths = {}
    for z in depths:
        if z < MERGE_Z:
            continue

        contacts = []
        for name in (SOUTH, NORTH):
            west_part, east_part, contact = split_wall(name, z)
            wall_parts[z, name] = west_part, east_part
            contacts.append(contact)

        pa, pb = sorted(contacts, key=lambda point: point[0])
        t0, t1 = map(geometry.duplex_parameter, (pa[0], pb[0]))
        path = np.array([geometry.duplex_xy(t) for t in np.linspace(t0, t1, 129)])
        path[[0, -1]] = [pa, pb]
        fault5_paths[z] = path

    west_count = point_count(parts[0] for parts in wall_parts.values())
    east_count = point_count(parts[1] for parts in wall_parts.values())
    duplex_count = point_count(fault5_paths.values())
    sections = []
    for z in depths:
        shift = geometry.shift(z)
        section = {}

        def at_depth(xy):
            return np.column_stack((xy, np.full(len(xy), z)))

        for name in (SOUTH, NORTH):
            outer = tails[name] if z >= MERGE_Z else deep_tails[name]
            section[name + "_outer"] = at_depth(outer + shift)
            key = name + "_extension"
            section[key] = at_depth(tails[key] + shift)

        if z >= MERGE_Z:
            for name in (SOUTH, NORTH):
                west_part, east_part = wall_parts[z, name]
                xy = np.vstack((
                    resample(west_part, west_count),
                    resample(east_part, east_count)[1:],
                ))
                section[name] = at_depth(xy)

            section[DUPLEX] = at_depth(resample(fault5_paths[z], duplex_count))
            if z == MERGE_Z:
                section[MEDIAN] = section[SOUTH]
                merge_xy = section[MEDIAN][:, :2]
                length = arc_stations(merge_xy)[-1]
                deep_merge_xy = resample(merge_xy, 1 + math.ceil(length / COARSE_FAULT_MESH_SIZE))
        else:
            # Keep the merge vertices in register as the median continues down.
            xy = deep_merge_xy + shift - geometry.shift(MERGE_Z)
            section[MEDIAN] = at_depth(xy)

        sections.append((z, section))

    return sections, geometry


def build_domain_and_faults(sections):
    gmsh.model.add("KefaloniaMesh")
    geo = model.geo
    all_points = np.vstack([
        points for _, section in sections for points in section.values()
    ])
    xmin, ymin = np.min(all_points[:, :2], axis=0) - BOX_MARGIN
    xmax, ymax = np.max(all_points[:, :2], axis=0) + BOX_MARGIN

    point_tags = {}
    line_tags = {}
    surface_tags = {}
    patches = {}

    def point_tag(xyz):
        key = tuple(np.round(xyz, 6))
        if key not in point_tags:
            point_tags[key] = geo.addPoint(*key)
        return point_tags[key]

    def line_tag(a, b):
        ends = tuple(sorted((a, b)))
        if ends not in line_tags:
            line_tags[ends] = geo.addLine(*ends)
        tag = line_tags[ends]
        return tag if a < b else -tag

    def face(points, physical_id=None, patch=None):
        ids = [point_tag(p) for p in points]
        if len(set(ids)) < len(ids):
            # Fault 5 collapses to a single vertex at the merge.
            return None

        edges = [line_tag(a, b) for a, b in zip(ids, ids[1:] + ids[:1])]
        surface = geo.addPlaneSurface([geo.addCurveLoop(edges)])
        if physical_id is not None:
            surface_tags.setdefault(physical_id, []).append(surface)
            patches.setdefault((patch, physical_id), []).append(surface)
        return surface

    def strip(upper, lower, physical_id, patch, *, merging_wall=False):
        if len(upper) != len(lower):
            # Join the fine section at the merge to the coarser deep scaffold.
            u = arc_stations(upper)
            v = arc_stations(lower)
            u, v = u / u[-1], v / v[-1]
            i = j = 0
            while i < len(upper) - 1 or j < len(lower) - 1:
                if j == len(lower) - 1 or (i < len(upper) - 1 and u[i + 1] <= v[j + 1]):
                    face([upper[i], upper[i + 1], lower[j]], physical_id, patch)
                    i += 1
                else:
                    face([upper[i], lower[j + 1], lower[j]], physical_id, patch)
                    j += 1
            return
        cells = zip(upper[:-1], upper[1:], lower[:-1], lower[1:])
        for i, (a, b, c, d) in enumerate(cells):
            if merging_wall and i == len(upper) - 2:
                # At the east junction, use the diagonal through the off-seam vertex.
                face([a, b, d], physical_id, patch)
                face([a, d, c], physical_id, patch)
            else:
                face([a, b, c], physical_id, patch)
                face([b, d, c], physical_id, patch)

    for (z0, upper), (z1, lower) in zip(sections, sections[1:]):
        for name in (SOUTH, NORTH):
            key = name + "_outer"
            tags = DEEP_PHYSICAL_IDS if z0 <= LOADING_Z else PHYSICAL_IDS
            strip(upper[key], lower[key], tags[name], key)

        if z0 > MERGE_Z:
            for name in (SOUTH, NORTH, DUPLEX):
                strip(
                    upper[name], lower[name], PHYSICAL_IDS[name], name,
                    merging_wall=z1 == MERGE_Z and name != DUPLEX,
                )
        else:
            tag = MEDIAN_TAGS[1] if z0 <= LOADING_Z else MEDIAN_TAGS[0]
            strip(upper[MEDIAN], lower[MEDIAN], tag, MEDIAN)

    for name in (SOUTH, NORTH):
        key = name + "_extension"
        # Each straight extension is one planar face. Its seam follows the
        # fine outer branch, while the rest can be meshed at the coarse size.
        seam = [section[key][0] for _, section in sections]
        far_end = [sections[-1][1][key][-1], sections[0][1][key][-1]]
        face([*seam, *far_end], 5, key)

    ring = ((xmin, ymin), (xmax, ymin), (xmax, ymax), (xmin, ymax))
    top = [(x, y, ZMAX) for x, y in ring]
    bottom = [(x, y, ZMIN) for x, y in ring]
    top_face = face(top)

    bottom_face = face(bottom[::-1])
    side_faces = []
    for i in range(4):
        j = (i + 1) % 4
        side_faces.append(face([bottom[i], bottom[j], top[j], top[i]]))

    south_face, east_face, north_face, west_face = side_faces
    outer = [bottom_face, *side_faces]

    volume = geo.addVolume([geo.addSurfaceLoop([top_face, *outer])])
    geo.synchronize()

    all_fault_surfaces = [tag for tags in surface_tags.values() for tag in tags]
    box_top_edges = boundary((2, top_face), 1)
    fault_top_edges = [
        tag for tag in line_tags.values()
        if abs(model.getBoundingBox(1, tag)[2] - ZMAX) < TOL
        and tag not in box_top_edges
    ]
    model.mesh.embed(1, fault_top_edges, 2, top_face)
    model.mesh.embed(2, all_fault_surfaces, 3, volume)

    names = {3: "Faults", 5: "Loading_Patches"}
    surface_tags.setdefault(5, []).extend((west_face, east_face))
    for tag, surfaces in surface_tags.items():
        model.addPhysicalGroup(2, surfaces, tag=tag, name=names[tag])
    model.addPhysicalGroup(
        2, [top_face, bottom_face, south_face, north_face],
        tag=1, name="External_Boundaries",
    )

    model.addPhysicalGroup(3, [volume], tag=1, name="Domain_Volume")
    return all_fault_surfaces, patches


def generate_mesh(fault_tags, patches):
    gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
    gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)

    field = model.mesh.field
    distance = field.add("Distance")
    frictional_surfaces = gmsh.model.getEntitiesForPhysicalGroup(2, 3)
    field.setNumbers(distance, "SurfacesList", list(frictional_surfaces))
    field.setNumber(distance, "Sampling", 12)

    growth = field.add("MathEval")
    field.setString(growth, "F", f"F{distance} + {FAULT_MESH_SIZE}")

    depth = field.add("MathEval")
    field.setString(depth, "F", "-z")
    deep_size = field.add("Threshold")
    field.setNumber(deep_size, "InField", depth)
    field.setNumber(deep_size, "SizeMin", FAULT_MESH_SIZE)
    field.setNumber(deep_size, "SizeMax", COARSE_FAULT_MESH_SIZE)
    field.setNumber(deep_size, "DistMin", -MERGE_Z)
    field.setNumber(deep_size, "DistMax", -LOADING_Z)

    extension_surfaces = [
        surface for (name, _), surfaces in patches.items()
        if name in (SOUTH + "_extension", NORTH + "_extension")
        for surface in surfaces
    ]
    extension_distance = field.add("Distance")
    field.setNumbers(extension_distance, "SurfacesList", extension_surfaces)
    field.setNumber(extension_distance, "Sampling", 30)
    extension_size = field.add("MathEval")
    field.setString(extension_size, "F", f"{COARSE_FAULT_MESH_SIZE} - F{extension_distance}")

    # The size floors coarsen the deep region and extensions. The distance
    # field still gives 2 km elements near the active 10–25 km fault band.
    sizing_floor = field.add("Max")
    field.setNumbers(sizing_floor, "FieldsList", [growth, deep_size, extension_size])
    cap = field.add("MathEval")
    field.setString(cap, "F", str(MAX_MESH_SIZE))
    sizing = field.add("Min")
    field.setNumbers(sizing, "FieldsList", [sizing_floor, cap])
    field.setAsBackgroundMesh(sizing)

    gmsh.option.setNumber("Mesh.Algorithm3D", 1)
    gmsh.option.setNumber("Mesh.ElementOrder", 1)
    gmsh.option.setNumber("Mesh.HighOrderOptimize", 0)

    gmsh.option.setNumber("Mesh.SaveAll", 0)
    gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
    gmsh.option.setNumber("Mesh.Binary", 0)
    model.mesh.generate(3)
    gmsh.option.setNumber("Mesh.SecondOrderLinear", 1)
    model.mesh.setOrder(2)


def curve_fault_mesh(geometry, patches):
    mesh = model.mesh
    tri_type = mesh.getElementType("Triangle", 2)
    owners = {}
    for (name, _), surfaces in patches.items():
        for surface in surfaces:
            _, nodes = mesh.getElementsByType(tri_type, surface)
            for node in np.unique(nodes):
                owners.setdefault(int(node), set()).add(name)

    tags, coordinates, _ = mesh.getNodes()
    xyz = dict(zip(tags, coordinates.reshape(-1, 3)))
    offsets = {
        tag: geometry.target_node(xyz[tag], names) - xyz[tag]
        for tag, names in owners.items()
    }

    tet_type = mesh.getElementType("Tetrahedron", 2)
    tetrahedra, connectivity = mesh.getElementsByType(tet_type)
    if not len(tetrahedra) or not offsets:
        raise RuntimeError("Gmsh returned no quadratic tetrahedra or fault nodes.")

    # Start by moving non-fault midside nodes with their endpoints.
    edge_nodes = mesh.getElementEdgeNodes(tet_type).reshape(-1, 3)
    zero = np.zeros(3)
    for a, b, mid in edge_nodes:
        if mid not in offsets and (a in offsets or b in offsets):
            offsets[mid] = (offsets.get(a, zero) + offsets.get(b, zero)) / 2

    # Back off only where the proposed motion would compromise element quality.
    # Check every Tet10 after each change because neighboring elements share nodes.
    baseline = mesh.getElementQualities(tetrahedra, "minDetJac")
    if np.any(~np.isfinite(baseline) | (baseline <= 0)):
        raise RuntimeError("The linear scaffold contains invalid tetrahedra.")
    connectivity = connectivity.reshape(-1, 10)
    fractions = dict.fromkeys(offsets, 1.0)
    changed = offsets.keys()
    for _ in range(15):
        for tag in changed:
            mesh.setNode(tag, xyz[tag] + fractions[tag] * offsets[tag], [])
        determinants = mesh.getElementQualities(tetrahedra, "minDetJac")
        bad = ~np.isfinite(determinants) | (determinants < 0.1 * baseline)
        if not np.any(bad):
            limited = sum(fraction < 1 for tag, fraction in fractions.items() if tag in owners)
            return determinants.min(), limited, len(owners)
        changed = offsets.keys() & set(connectivity[bad].ravel())
        if not changed:
            break
        for tag in changed:
            fractions[tag] *= 0.5

    raise RuntimeError("Curving would invert tetrahedra. No mesh was written.")


def main():
    parser = argparse.ArgumentParser(
        description="Mesh the Kefalonia KTF with a duplex that closes at depth."
    )
    parser.add_argument(
        "--csv", type=Path, default=Path(__file__).with_name("new_with_duplex.csv"),
        help="CSV file containing WKT and id columns.",
    )
    parser.add_argument("-o", "--output", default="Kefalonia_KTF_50km_closed_duplex_2km.msh")
    parser.add_argument("--gui", action="store_true", help="Open Gmsh after export.")
    args = parser.parse_args()

    traces = read_traces(args.csv)
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Verbosity", 3)
        model.add("TraceSplines")
        sections, geometry = make_sections(traces)
        model.remove()

        fault_tags, patches = build_domain_and_faults(sections)
        generate_mesh(fault_tags, patches)
        min_det, limited, total = curve_fault_mesh(geometry, patches)
        tet_tags, _ = gmsh.model.mesh.getElementsByType(11)
        quality = gmsh.model.mesh.getElementQualities(tet_tags, "minSICN")

        worst = int(quality.argmin())
        print(f"Worst final Tet10: {tet_tags[worst]}, minSICN = {quality[worst]:.4g}")
        print(f"Final Tet10s with minSICN < 0.1: {(quality < 0.1).sum()}")
        gmsh.write(args.output)

        mesh = model.mesh
        tet_type = mesh.getElementType("Tetrahedron", 2)
        tri_type = mesh.getElementType("Triangle", 2)

        def count_triangles(physical_tag):
            return sum(
                len(mesh.getElementsByType(tri_type, surface)[0])
                for surface in model.getEntitiesForPhysicalGroup(2, physical_tag)
            )

        labels = ["Tetrahedra (Tet10)", "Fault triangles (3)", "Loading triangles (5)"]
        counts = [
            len(mesh.getElementsByType(tet_type)[0]),
            count_triangles(3),
            count_triangles(5),
        ]
        for label, count in zip(labels, counts):
            print(f"{label}: {count:,}")


        print(f"Mesh written to {args.output}; minimum Tet10 det(J) = {min_det:.6g} km^3.")
        if limited:
            print(f"Limited displacement at {limited} of {total} fault nodes to protect mesh quality.")

        if args.gui:
            gmsh.fltk.run()
    finally:
        gmsh.finalize()


if __name__ == "__main__":
    main()
