"""Analytic reconstruction of scans with a dominant extrusion axis."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.optimize import least_squares


# Allow slightly tilted scan facets when identifying extrusion directions.
AXIS_SINE = math.sin(math.radians(.5))
AXIS_COSINE = math.sqrt(1 - AXIS_SINE**2)


@dataclass
class Span:
    start: int
    end: int
    circular: bool


def section_axes(mesh):
    """Rank global axes whose perpendicular/parallel facets explain most of the area."""
    normals = abs(mesh.face_normals)
    axial = (normals <= AXIS_SINE) | (normals >= AXIS_COSINE)
    aligned_area = mesh.area_faces @ axial
    for axis in np.argsort(-aligned_area, kind="stable"):
        if aligned_area[axis] >= .95 * mesh.area:
            yield int(axis)


def section_bands(mesh, axis, epsilon):
    """Use transverse planes and the bounds of sloping runs as section breaks."""
    lo = mesh.triangles[:, :, axis].min(axis=1)
    hi = mesh.triangles[:, :, axis].max(axis=1)
    normals = abs(mesh.face_normals[:, axis])
    transverse = (normals >= AXIS_COSINE) & (hi - lo <= epsilon)
    sloping = (normals > AXIS_SINE) & ~transverse & (hi - lo > epsilon)

    intervals = []
    for start, end in sorted(zip(lo[sloping], hi[sloping])):
        if intervals and start <= intervals[-1][1] + epsilon:
            intervals[-1][1] = max(intervals[-1][1], end)
        else:
            intervals.append([start, end])

    limits = mesh.bounds[:, axis]
    heights = np.sort(np.r_[limits, (lo[transverse] + hi[transverse]) / 2,
                            np.asarray(intervals).ravel()])
    clusters = np.split(heights, np.flatnonzero(np.diff(heights) > epsilon) + 1)
    levels = np.array([np.median(cluster) for cluster in clusters])
    if not 2 <= len(levels) <= 32:
        raise ValueError("No small set of axial section breaks.")
    levels[0], levels[-1] = limits
    return [(lo, hi, any(start < hi - epsilon and end > lo + epsilon for start, end in intervals))
            for lo, hi in zip(levels[:-1], levels[1:])]


def axis_plane_levels(reference, epsilon):
    """Find near-global planes on the original mesh, before simplifying it."""
    for axis in range(3):
        for sign in (-1, 1):
            faces = np.flatnonzero(sign * reference.face_normals[:, axis] >= AXIS_COSINE)
            coords = reference.vertices[reference.faces[faces], axis]
            centers = coords.mean(axis=1)
            order = np.argsort(centers)
            sorted_centers = centers[order]
            # Group numerically equivalent offsets without chaining several
            # nearby, distinct planes into one large snapping band.
            start = 0
            while start < len(order):
                stop = np.searchsorted(sorted_centers, sorted_centers[start] + epsilon, side="right")
                indices = order[start:stop]
                if np.ptp(coords[indices]) <= 2 * epsilon:
                    low, high = coords[indices].min(), coords[indices].max()
                    yield axis, sign, float((low + high) / 2)
                start = stop


def snap_mesh_planes(mesh, levels, epsilon):
    """Carry original plane constraints through simplification using shared vertices."""
    vertices = mesh.vertices.copy()
    for axis in range(3):
        positions = mesh.vertices[:, axis]
        faces = mesh.faces
        nearest = np.full(len(vertices), np.inf)
        for plane_axis, sign, offset in levels:
            if plane_axis != axis:
                continue
            delta = abs(positions - offset)
            selected = ((mesh.face_normals[:, axis] * sign >= AXIS_COSINE) &
                        np.all(delta[faces] <= epsilon, axis=1))
            ids = np.unique(faces[selected])
            ids = ids[delta[ids] < nearest[ids]]
            vertices[ids, axis] = offset
            nearest[ids] = delta[ids]
    if np.max(abs(vertices - mesh.vertices)) <= 1e-9:
        return None
    candidate = mesh.copy()
    candidate.vertices = vertices
    if np.any(candidate.area_faces <= 0) or np.any(np.sum(mesh.face_normals * candidate.face_normals, axis=1) <= 0):
        return None
    return candidate


def simplify_polyline(points, epsilon):
    """Remove slice intersections that just subdivide a straight mesh edge."""
    keep = np.zeros(len(points), dtype=bool)
    split = int(np.argmax(np.linalg.norm(points - points[0], axis=1)))
    pending = [(0, split), (split, len(points) - 1)]
    keep[[0, split, -1]] = True
    while pending:
        start, end = pending.pop()
        if end - start < 2:
            continue
        chord = points[end] - points[start]
        delta = points[start + 1:end] - points[start]
        length_sq = chord @ chord
        if length_sq:
            delta -= np.clip(delta @ chord / length_sq, 0, 1)[:, None] * chord
        distances = np.linalg.norm(delta, axis=1)
        index = int(np.argmax(distances))
        if distances[index] > epsilon:
            split = start + 1 + index
            keep[split] = True
            pending.extend(((start, split), (split, end)))
    return points[keep]


def section_loops(mesh, axis, height, epsilon):
    normal = np.eye(3)[axis]
    section = mesh.section(normal, normal * height)
    if section is None or not section.is_closed:
        raise ValueError("Section does not have closed profile loops.")
    uv = [(axis + 1) % 3, (axis + 2) % 3]
    loops = [simplify_polyline(loop[:, uv], epsilon) for loop in section.discrete]
    if not loops or any(len(loop) < 4 for loop in loops):
        raise ValueError("Section has a missing or degenerate profile loop.")
    return loops


def circle_seed(points):
    """Fit in local coordinates to avoid cancellation for translated scans."""
    origin = points.mean(axis=0)
    local = points - origin
    matrix = np.c_[2 * local, np.ones(len(local))]
    parameters, _, rank, _ = np.linalg.lstsq(matrix, np.sum(local**2, axis=1), rcond=None)
    if rank < 3:
        return None
    return origin + parameters[:2]


def circle_angles(points, center):
    delta = points - center
    return np.unwrap(np.arctan2(delta[:, 1], delta[:, 0]))


def full_circle(points, epsilon):
    if len(points) < 9:
        return None
    center = circle_seed(points[:-1])
    if center is None:
        return None
    radii = np.linalg.norm(points - center, axis=1)
    radius = float(np.mean(radii))
    angles = circle_angles(points, center)
    turns = np.diff(angles)
    if (np.max(abs(radii - radius)) > epsilon or
            abs(abs(angles[-1] - angles[0]) - math.tau) > 1e-6 or
            np.max(abs(turns)) > math.pi / 3 or np.min(turns) * np.max(turns) < -1e-8):
        return None
    result = least_squares(lambda c: np.linalg.norm(points[:-1] - c[:2], axis=1) - c[2],
                           np.r_[center, radius], max_nfev=12)
    return result.x[:2], float(result.x[2])


def arc_fit(points, epsilon, *, refine=False):
    """Fit a circle through both junctions so the adjacent edges share vertices."""
    mid = (points[0] + points[-1]) / 2
    chord = points[-1] - points[0]
    half_length = np.linalg.norm(chord) / 2
    if not half_length:
        return None
    normal = np.array([-chord[1], chord[0]]) / (2 * half_length)
    local = points - mid
    height = local @ normal
    height_norm = height @ height
    if not height_norm:
        return None
    offset = height @ (np.sum(local**2, axis=1) - half_length**2) / (2 * height_norm)
    if refine:
        def residual(value):
            return np.linalg.norm(local - normal * value[0], axis=1) - np.hypot(half_length, value[0])
        offset = least_squares(residual, [offset], max_nfev=12).x[0]
    center = mid + normal * offset
    radius = np.hypot(half_length, offset)
    if np.max(abs(np.linalg.norm(points - center, axis=1) - radius)) > epsilon:
        return None
    angles = circle_angles(points, center)
    turns = np.diff(angles)
    sweep = angles[-1] - angles[0]
    steps = abs(turns)
    largest_step = steps.max()
    if largest_step > math.pi / 4 or np.min(turns * np.sign(sweep)) < -.01:
        return None
    # A long straight edge followed by a few curved points can have a small
    # vertex residual while the fitted arc bows far away from that edge.
    if largest_step > 4 * np.median(steps) and radius * (1 - math.cos(largest_step / 2)) > 2 * epsilon:
        return None
    return center, radius, angles[0], sweep


def line_fits(points, epsilon):
    chord = points[-1] - points[0]
    length = np.linalg.norm(chord)
    if not length:
        return False
    local = points - points[0]
    distance = abs(local[:, 0] * chord[1] - local[:, 1] * chord[0]) / length
    return distance.max() <= epsilon and np.min(np.diff(local @ chord)) >= -epsilon * length


def longest_span(start, last, minimum, fits):
    """Grow spans in small jumps, then refine the last admissible endpoint."""
    end = start + minimum
    if end > last or not fits(end):
        return start
    step = 1
    while end < last:
        trial = min(end + step, last)
        if not fits(trial):
            lo, hi = end, trial
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if fits(mid):
                    lo = mid
                else:
                    hi = mid
            return lo
        end = trial
        step *= 2
    return end


def profile_spans(loop, epsilon, curved):
    """Segment the loop into line and arc runs, starting at its sharpest corner."""
    steps = np.diff(loop, axis=0)
    lengths = np.linalg.norm(steps, axis=1)
    unit = steps / lengths[:, None]
    corner = int(np.argmin(np.sum(unit * np.roll(unit, 1, axis=0), axis=1)))
    points = np.r_[loop[corner:-1], loop[:corner + 1]]
    end = len(points) - 1
    start = 0
    spans = []
    while start < end:
        line = longest_span(start, end, 1, lambda j: line_fits(points[start:j+1], epsilon / 3))
        line = max(start + 1, line)
        arc = start
        if curved:
            arc = longest_span(start, end, 3, lambda j: arc_fit(points[start:j+1], epsilon) is not None)
        circular = False
        if arc > line:
            _, radius, _, sweep = arc_fit(points[start:arc+1], epsilon)
            circular = abs(sweep) >= .12 and radius * (1 - math.cos(sweep / 2)) > epsilon
        stop = arc if circular else line
        spans.append(Span(start, stop, circular))
        start = stop
    return points, spans


def snap_junctions(points, spans, epsilon):
    """Snap near-axis line runs and carry their endpoint positions into incident arcs."""
    adjusted = points[:-1].copy()
    used = np.zeros_like(adjusted, dtype=bool)
    lines = [span for span in spans if not span.circular]
    for span in sorted(lines, key=lambda item: np.linalg.norm(points[item.end] - points[item.start]),
                       reverse=True):
        end = span.end % len(adjusted)
        delta = abs(points[span.end] - points[span.start])
        fixed = int(np.argmin(delta))
        samples = points[span.start:span.end + 1, fixed]
        if (delta[fixed] > AXIS_SINE * delta[1 - fixed] or np.ptp(samples) > 2 * epsilon or
                used[[span.start, end], fixed].any()):
            continue
        adjusted[[span.start, end], fixed] = (samples.min() + samples.max()) / 2
        used[[span.start, end], fixed] = True
    return np.r_[adjusted, adjusted[:1]]


def merge_profile_spans(points, spans, budget, curved):
    """Refit adjacent spans against all their original section samples."""
    def join(left, right):
        if left[1] != right[1]:
            return None
        samples = np.concatenate((left[0][:-1], right[0]))
        if not left[1]:
            return (samples, False) if line_fits(samples, budget / 2) else None
        fit = arc_fit(samples, budget) if curved else None
        if fit is not None:
            _, radius, _, sweep = fit
            if abs(sweep) >= .12 and radius * (1 - math.cos(sweep / 2)) > budget / 2:
                return samples, True
        return None

    runs = []
    for span in spans:
        run = (points[span.start:span.end + 1], span.circular)
        while runs:
            joined = join(runs[-1], run)
            if joined is None:
                break
            runs.pop()
            run = joined
        runs.append(run)
    while len(runs) > 2:
        joined = join(runs[-1], runs[0])
        if joined is None:
            break
        runs[0] = joined
        runs.pop()
    ends = np.cumsum([len(samples) - 1 for samples, _ in runs])
    merged_points = np.concatenate([samples[:-1] for samples, _ in runs] + [runs[-1][0][-1:]])
    return merged_points, [Span(start, end, circular)
                           for start, end, (_, circular) in zip(np.r_[0, ends[:-1]], ends, runs)]


def profile_wire(loop, vector, epsilon, curved, merge_budget=0.):
    import cadquery as cq

    points, spans = profile_spans(loop, epsilon, curved)
    if merge_budget:
        points, spans = merge_profile_spans(points, spans, merge_budget, curved)
    adjusted = snap_junctions(points, spans, epsilon)
    edges = []
    for span in spans:
        a, b = vector(adjusted[span.start]), vector(adjusted[span.end])
        if span.circular:
            samples = points[span.start:span.end + 1].copy()
            samples[[0, -1]] = adjusted[[span.start, span.end]]
            fit = arc_fit(samples, max(2 * epsilon, merge_budget), refine=True)
            if fit is not None:
                center, radius, angle, sweep = fit
                middle = angle + sweep / 2
                point = center + radius * np.array([math.cos(middle), math.sin(middle)])
                edges.append(cq.Edge.makeThreePointArc(a, vector(point), b))
                continue
            for p, q in zip(samples[:-1], samples[1:]):
                edges.append(cq.Edge.makeLine(vector(p), vector(q)))
        else:
            edges.append(cq.Edge.makeLine(a, b))
    return cq.Wire.assembleEdges(edges)


def slice_section_bands(mesh, axis, epsilon):
    """Slice the mesh once so different merge budgets use identical profiles."""
    bands = []
    for lo, hi, slope in section_bands(mesh, axis, min(.005, epsilon / 3)):
        fractions = (.2, .5, .8) if slope else (.5,)
        profiles = [section_loops(mesh, axis, lo + fraction * (hi - lo), epsilon / 15)
                    for fraction in fractions]
        bands.append((lo, hi, slope, profiles))
    return bands


def make_section_solid(mesh, axis, epsilon, *, curved, merge_budget=0., sliced_bands=None):
    """Extrude nested cross-section loops and join slabs at their shared levels."""
    import cadquery as cq
    from matplotlib.path import Path

    direction = np.eye(3)[axis]
    solids = []

    def vector(point, height):
        position = direction * height
        position[(axis + 1) % 3] = point[0]
        position[(axis + 2) % 3] = point[1]
        return cq.Vector(*position)

    if sliced_bands is None:
        sliced_bands = slice_section_bands(mesh, axis, epsilon)
    for lo, hi, slope, profiles in sliced_bands:
        if slope:
            if not curved or any(len(loops) != 1 for loops in profiles):
                raise ValueError("Sloping section is not a circular taper.")
            circles = [full_circle(loops[0], epsilon) for loops in profiles]
            if any(circle is None for circle in circles):
                raise ValueError("Sloping section is not a circular taper.")
            centers, radii = zip(*circles)
            center = np.mean(centers, axis=0)
            if (np.max(np.linalg.norm(centers - center, axis=1)) > epsilon or
                    abs(radii[1] - (radii[0] + radii[2]) / 2) > epsilon):
                raise ValueError("Sloping section changes center or taper.")
            dr = (radii[2] - radii[0]) / .6
            radii = [radii[1] - dr / 2, radii[1] + dr / 2]
            if min(radii) < -epsilon or abs(dr) < epsilon:
                raise ValueError("Sloping section has invalid taper radii.")
            solids.append(cq.Solid.makeCone(*[max(0., r) for r in radii], hi - lo,
                                           vector(center, lo), tuple(direction)))
            continue
        loops = profiles[0]
        enclosed_by = [[j for j, other in enumerate(loops)
                        if i != j and Path(other).contains_point(loop[0])]
                       for i, loop in enumerate(loops)]
        wires = []
        for loop in loops:
            circle = full_circle(loop, epsilon) if curved else None
            if circle is not None:
                center, radius = circle
                wires.append(cq.Wire.makeCircle(radius, vector(center, lo), cq.Vector(*direction)))
            else:
                wires.append(profile_wire(loop, lambda point: vector(point, lo), epsilon, curved, merge_budget))
        for i, parents in enumerate(enclosed_by):
            if len(parents) % 2 == 0:
                holes = [wires[j] for j, outer in enumerate(enclosed_by)
                         if i in outer and len(outer) == len(parents) + 1]
                solids.append(cq.Solid.extrudeLinear(wires[i], holes, tuple(direction * (hi - lo))))
    if not solids:
        raise ValueError("Sections produced no solids.")
    shape = solids[0].fuse(*solids[1:]) if len(solids) > 1 else solids[0]
    return shape.clean()
