#!/usr/bin/env python3
"""Automatic, quality-gated STL -> NumPy -> smooth B-rep -> STEP workflow.

Run `python scan_to_step.py --help`. No cloud services or absolute paths needed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
from pathlib import Path
import re
import sys
import time
import multiprocessing as mp

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import trimesh

LOG = logging.getLogger("scan_to_step")
SCALES = {"mm": 1.0, "cm": 10.0, "m": 1000.0, "inch": 25.4}


class ReconstructionError(RuntimeError):
    """The input or requested quality could not be handled reliably."""


def read_stl(path: Path) -> tuple[np.ndarray, np.ndarray, str]:
    """Parse binary (50-byte facets) or ASCII STL; weld exact duplicate vertices.

    This is the explicit replacement for the original one-off STL-to-NPZ cell.
    No pickle is needed when saving or loading the resulting arrays.
    """
    data = path.read_bytes()
    binary = False
    if len(data) >= 84:
        count = int.from_bytes(data[80:84], "little")
        binary = 84 + count * 50 == len(data)
    if binary:
        dtype = np.dtype([("normal", "<f4", (3,)),
                          ("vertices", "<f4", (3, 3)), ("attribute", "<u2")])
        triangles = np.frombuffer(data, dtype=dtype, count=count, offset=84)
        corners = triangles["vertices"].reshape(-1, 3).astype(np.float64)
        encoding = "binary"
    else:
        try:
            text = data.decode("ascii")
        except UnicodeDecodeError as exc:
            raise ReconstructionError("Malformed binary STL: facet count/size mismatch.") from exc
        # Facet structure is checked, rather than silently reading arbitrary text.
        facets = re.findall(r"\bfacet\s+normal\b(.*?)\bendfacet\b", text,
                            flags=re.I | re.S)
        if not facets:
            raise ReconstructionError("No STL facets found (empty or malformed file).")
        coords = []
        number = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
        vertex = re.compile(r"\bvertex\s+(" + number + r")\s+(" + number +
                            r")\s+(" + number + r")\s*(?=\s|$)", re.I)
        for facet in facets:
            found = vertex.findall(facet)
            if len(found) != 3:
                raise ReconstructionError("Each ASCII STL facet must have three vertices.")
            coords.extend(found)
        corners = np.asarray(coords, dtype=np.float64)
        encoding = "ascii"
    if not len(corners) or not np.isfinite(corners).all():
        raise ReconstructionError("STL has no facets or contains non-finite coordinates.")
    vertices, inverse = np.unique(corners, axis=0, return_inverse=True)
    return vertices, inverse.reshape(-1, 3).astype(np.int64), encoding


def prepare_npz(path: Path, output: Path, units: str) -> tuple[trimesh.Trimesh, dict]:
    vertices, faces, encoding = read_stl(path)
    vertices *= SCALES[units]
    metadata = {"source_file": path.name, "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "source_units": units, "array_units": "mm", "scale_to_mm": SCALES[units],
                "encoding": encoding, "vertices": len(vertices), "triangles": len(faces),
                "bounds_mm": [vertices.min(0).tolist(), vertices.max(0).tolist()]}
    np.savez_compressed(output / "scan.npz", vertices=vertices, faces=faces,
                        metadata_json=np.array(json.dumps(metadata)))
    LOG.info("STL -> scan.npz: %s vertices, %s triangles (%s)", len(vertices), len(faces), encoding)
    return trimesh.Trimesh(vertices=vertices, faces=faces, process=False), metadata


def boundary_loops(mesh: trimesh.Trimesh) -> list[np.ndarray]:
    edges = mesh.edges_unique[np.bincount(mesh.edges_unique_inverse,
                                         minlength=len(mesh.edges_unique)) == 1]
    adjacency: dict[int, list[int]] = {}
    for a, b in edges:
        adjacency.setdefault(int(a), []).append(int(b))
        adjacency.setdefault(int(b), []).append(int(a))
    if any(len(n) != 2 for n in adjacency.values()):
        raise ReconstructionError("Boundary branches or touches itself; automatic hole filling is ambiguous.")
    remaining = set(adjacency)
    loops = []
    while remaining:
        start = min(remaining)
        loop, previous, current = [], None, start
        while True:
            loop.append(current)
            remaining.discard(current)
            nxt = [v for v in adjacency[current] if v != previous][0]
            previous, current = current, nxt
            if current == start:
                break
            if current in loop:
                raise ReconstructionError("Boundary is not a simple loop.")
        loops.append(np.array(loop, dtype=np.int64))
    return loops


def manifold_body(mesh):
    import manifold3d as mf

    body = mf.Manifold(mf.Mesh64(mesh.vertices.copy(), mesh.faces.astype(np.uint64)))
    if body.status() != mf.Error.NoError or body.is_empty():
        raise ReconstructionError(f"Mesh Boolean kernel rejected the solid: {body.status()}.")
    return body


def mesh_from_manifold(body):
    data = body.to_mesh64()
    return trimesh.Trimesh(data.vert_properties[:, :3].copy(), data.tri_verts.copy(), process=False)


def union_components(pieces):
    import manifold3d as mf

    # A contained shell may indicate a cavity. The STL does not encode material
    # semantics, so leave that decision to the caller instead of filling it.
    for i, piece in enumerate(pieces):
        for j, other in enumerate(pieces):
            if i == j:
                continue
            if np.all(piece.bounds[0] >= other.bounds[0]) and np.all(piece.bounds[1] <= other.bounds[1]):
                if other.contains(piece.vertices).all():
                    raise ReconstructionError("A fully nested shell requires explicit material semantics.")
    result = mf.Manifold.batch_boolean([manifold_body(piece) for piece in pieces], mf.OpType.Add)
    if result.status() != mf.Error.NoError or result.is_empty():
        raise ReconstructionError(f"Mesh union failed: {result.status()}.")
    if len(result.decompose()) != 1:
        raise ReconstructionError("Input shells do not join to form one body. Supply connected geometry or process the separate bodies individually.")
    return mesh_from_manifold(result)


def clean_mesh(mesh: trimesh.Trimesh, args, report: dict) -> trimesh.Trimesh:
    mesh = mesh.copy()
    mesh.update_faces(mesh.unique_faces())
    # In a closed STL, a straight zero-area triangle can stitch a long edge
    # to subdivided edges. The mesh kernel can resolve it without opening a hole.
    preserve_stitches = args.target == "solid" and mesh.is_watertight
    degenerate_count = int(np.count_nonzero(mesh.area_faces == 0))
    if not preserve_stitches:
        mesh.update_faces(mesh.area_faces > 0)
    mesh.remove_unreferenced_vertices()
    # Merge nearby points only when the caller explicitly requests a tolerance.
    if args.weld > 0:
        pairs = cKDTree(mesh.vertices).query_pairs(args.weld, output_type="ndarray")
        parent = np.arange(len(mesh.vertices))
        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i
        for a, b in pairs:
            a, b = find(a), find(b)
            parent[max(a, b)] = min(a, b)
        mapping = np.array([find(i) for i in range(len(parent))])
        mesh = trimesh.Trimesh(mesh.vertices, mapping[mesh.faces], process=False)
        mesh.update_faces(mesh.nondegenerate_faces())
        mesh.update_faces(mesh.unique_faces())
        mesh.remove_unreferenced_vertices()
    if not len(mesh.faces):
        raise ReconstructionError("No non-degenerate faces remain.")
    edge_counts = np.bincount(mesh.edges_unique_inverse, minlength=len(mesh.edges_unique))
    if np.any(edge_counts > 2):
        raise ReconstructionError("Non-manifold edges remain; no unambiguous solid can be inferred.")
    pieces = list(mesh.split(only_watertight=False, repair=False))
    removed = []
    if args.drop_component_below > 0:
        keep = []
        for p in pieces:
            size = float(np.linalg.norm(p.extents))
            if size < args.drop_component_below:
                removed.append({"faces": len(p.faces), "diagonal_mm": size})
            else:
                keep.append(p)
        pieces = keep
    if not pieces:
        raise ReconstructionError("Component filtering removed the entire scan.")
    report["cleanup"] = {"components": len(pieces), "discarded_components": removed,
                         "zero_area_input_triangles": degenerate_count,
                         "weld_mm": args.weld, "filled_holes": []}
    mesh = trimesh.util.concatenate(pieces)
    if args.target == "solid" and not mesh.is_watertight:
        for loop in boundary_loops(mesh):
            p = mesh.vertices[loop]
            center = p.mean(0)
            _, _, frame = np.linalg.svd(p - center, full_matrices=False)
            flat_error = float(np.abs((p - center) @ frame[2]).max())
            diameter = float(np.linalg.norm(np.ptp(p, axis=0)))
            if diameter > args.max_hole_diameter or flat_error > args.tolerance * .1:
                raise ReconstructionError(
                    f"Open boundary {diameter:.3g} mm across, planarity error {flat_error:.3g} mm. "
                    "A closed solid cannot be inferred within the hole policy. Supply a more complete "
                    "scan, increase --max-hole-diameter for known planar caps, or use --target shell.")
            uv = (p - center) @ frame[:2].T
            d1 = np.roll(uv, -1, axis=0)-uv
            d2 = np.roll(uv, -2, axis=0)-np.roll(uv, -1, axis=0)
            cross = d1[:, 0]*d2[:, 1]-d1[:, 1]*d2[:, 0]
            if not (np.all(cross >= -1e-10) or np.all(cross <= 1e-10)):
                raise ReconstructionError("Small hole is non-convex; an automatic fan cap would be unsafe.")
            new_faces = [[int(loop[0]), int(loop[i]), int(loop[i+1])]
                         for i in range(1, len(loop)-1)]
            mesh = trimesh.Trimesh(mesh.vertices, np.vstack([mesh.faces, new_faces]), process=False)
            report["cleanup"]["filled_holes"].append({"diameter_mm": diameter,
                                                       "planarity_error_mm": flat_error})
    trimesh.repair.fix_normals(mesh, multibody=True)
    if args.target == "solid":
        if not mesh.is_watertight or not mesh.is_winding_consistent:
            raise ReconstructionError("Solid mode requires consistently oriented, watertight input shells after cleanup.")
        if len(pieces) > 1:
            pieces = list(mesh.split(only_watertight=False, repair=False))
            mesh = union_components(pieces)
            report["cleanup"]["union"] = {
                "input_shells": len(pieces), "output_bodies": 1,
                "sum_input_volume_mm3": sum(float(piece.volume) for piece in pieces),
                "exterior_volume_mm3": float(mesh.volume),
            }
            LOG.info("Exterior union: %s input shells joined into one body", len(pieces))
        elif preserve_stitches and degenerate_count:
            mesh = mesh_from_manifold(manifold_body(mesh))
    elif len(pieces) != 1:
        raise ReconstructionError("Shell mode requires one connected input shell.")
    np.savez_compressed(args.output / "cleaned.npz", vertices=mesh.vertices, faces=mesh.faces)
    return mesh


def sample_mesh(mesh, limit=20000, seed=41):
    """Deterministic vertices, triangle centres and area-weighted interior samples."""
    rng = np.random.default_rng(seed)
    v = mesh.vertices
    centers = mesh.triangles_center
    if limit:
        v = v[rng.choice(len(v), min(len(v), max(1, limit//2)), replace=False)]
        centers = centers[rng.choice(len(centers), min(len(centers), max(1, limit//4)), replace=False)]
        count = max(0, limit-len(v)-len(centers))
    else:
        count = min(20000, len(mesh.faces))
    face_ids = rng.choice(len(mesh.faces), count, p=mesh.area_faces/mesh.area)
    bary = rng.random((count, 2))
    reflect = bary.sum(1) > 1
    bary[reflect] = 1-bary[reflect]
    t = mesh.triangles[face_ids]
    interiors = t[:, 0] + bary[:, :1]*(t[:, 1]-t[:, 0]) + bary[:, 1:]*(t[:, 2]-t[:, 0])
    return np.vstack([v, centers, interiors])


def distances(mesh, points):
    """Measure distance to the triangle interiors with one spatial index per mesh."""
    from vtkmodules.util.numpy_support import VTK_ID_TYPE_SIZE, numpy_to_vtk, numpy_to_vtkIdTypeArray
    from vtkmodules.vtkCommonCore import reference, vtkPoints
    from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkGenericCell, vtkPolyData, vtkStaticCellLocator

    if not len(points) or not len(mesh.faces) or not np.isfinite(points).all() or not np.isfinite(mesh.vertices).all():
        raise ReconstructionError("Surface-distance evaluation returned empty/non-finite results.")
    vertices = vtkPoints()
    vertices.SetData(numpy_to_vtk(np.asarray(mesh.vertices, dtype=np.float64), deep=True))
    faces = vtkCellArray()
    ids = np.asarray(mesh.faces, dtype=np.int64 if VTK_ID_TYPE_SIZE == 8 else np.int32).ravel()
    faces.SetData(3, numpy_to_vtkIdTypeArray(ids, deep=True))
    surface = vtkPolyData()
    surface.SetPoints(vertices)
    surface.SetPolys(faces)
    locator = vtkStaticCellLocator()
    locator.SetDataSet(surface)
    locator.BuildLocator()

    closest = [0., 0., 0.]
    cell = vtkGenericCell()
    cell_id, sub_id, squared = reference(-1), reference(0), reference(0.)
    out = np.empty(len(points))
    for i, point in enumerate(points):
        cell_id.set(-1)
        locator.FindClosestPoint(point, closest, cell, cell_id, sub_id, squared)
        out[i] = squared.get() if cell_id.get() >= 0 else np.nan
    if not np.isfinite(out).all() or np.any(out < 0):
        raise ReconstructionError("Surface-distance evaluation returned empty/non-finite results.")
    return np.sqrt(out, out=out)


def stats(d):
    return {"count": int(len(d)), "max_mm": float(np.max(d)),
            "p95_mm": float(np.quantile(d, .95)), "median_mm": float(np.median(d))}


def mesh_crossings(mesh, max_pairs=128):
    """Fast non-coplanar edge/triangle crossing screen, before expensive CAD checks.

    This is deliberately a rejection screen, not a substitute for CAD checking.
    Adjacent triangles sharing an endpoint are excluded from the screen.
    """
    edges = mesh.edges_unique
    starts = mesh.vertices[edges[:, 0]]
    ends = mesh.vertices[edges[:, 1]]
    tree = mesh.triangles_tree
    eps = max(np.linalg.norm(mesh.extents)*1e-10, 1e-10)
    ids_e, ids_t = [], []
    hits = set()
    edge_face = np.full(len(edges), len(mesh.faces), dtype=np.int64)
    np.minimum.at(edge_face, mesh.edges_unique_inverse, np.repeat(np.arange(len(mesh.faces)), 3))
    def evaluate():
        if not ids_e:
            return
        ei = np.asarray(ids_e); ti = np.asarray(ids_t)
        tri = mesh.triangles[ti]
        origin = starts[ei]; direction = ends[ei]-origin
        e1, e2 = tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]
        h = np.cross(direction, e2)
        det = np.einsum("ij,ij->i", e1, h)
        scale = np.linalg.norm(direction,axis=1)*np.linalg.norm(e1,axis=1)*np.linalg.norm(e2,axis=1)
        valid = abs(det) > np.maximum(scale*1e-11, 1e-20)
        inv = np.divide(1., det, out=np.zeros_like(det), where=valid)
        s = origin-tri[:, 0]
        u = inv*np.einsum("ij,ij->i", s, h)
        q = np.cross(s, e1)
        v = inv*np.einsum("ij,ij->i", direction, q)
        t = inv*np.einsum("ij,ij->i", e2, q)
        crossing = valid & (u >= -1e-8) & (v >= -1e-8) & (u+v <= 1+1e-8) & (t > 1e-8) & (t < 1-1e-8)
        for a,b in zip(edge_face[ei[crossing]],ti[crossing]):
            hits.add(tuple(sorted((int(a),int(b)))))
        ids_e.clear(); ids_t.clear()
    for i, (a,b) in enumerate(edges):
        lo = np.minimum(starts[i], ends[i])-eps
        hi = np.maximum(starts[i], ends[i])+eps
        candidates = np.fromiter(tree.intersection(np.r_[lo,hi]),dtype=np.int64)
        if len(candidates):
            f = mesh.faces[candidates]
            candidates = candidates[~np.any((f == a) | (f == b),axis=1)]
            ids_e.extend([i]*len(candidates)); ids_t.extend(candidates.tolist())
        if len(ids_e) >= 20000:
            evaluate()
            if len(hits) >= max_pairs:
                break
    evaluate()
    return sorted(hits)[:max_pairs]


def tessellated(shape, deflection):
    points, faces = shape.tessellate(float(deflection), .12)
    mesh = trimesh.Trimesh(vertices=np.array([p.toTuple() for p in points]),
                           faces=np.asarray(faces), process=True)
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.update_faces(mesh.unique_faces())
    mesh.remove_unreferenced_vertices()
    return mesh


def deviation_report(shape, source, args, *, readback=False, sample_limit=None):
    deflection = min(args.tolerance * .05, .015 if readback else .025)
    target = tessellated(shape, deflection)
    source_seed, model_seed = (101, 103) if readback else (41, 51)
    limit = args.validation_samples if sample_limit is None else sample_limit
    a = distances(target, sample_mesh(source, limit, source_seed))
    b = distances(source, sample_mesh(target, limit, model_seed))
    worst = max(float(a.max()), float(b.max()))
    return {"scan_to_model": stats(a), "model_to_scan": stats(b),
            "sampled_max_mm": worst, "tessellation_deflection_mm": deflection,
            "acceptance_margin_mm": 2*deflection,
            "passed": worst + 2*deflection <= args.tolerance,
            "reference": "cleaned.npz; filtering, welding, hole caps and exterior union are recorded in cleanup",
            "scope": "bidirectional sampled surface distance; not a certified Hausdorff bound"}


def primitive_candidates(mesh, args):
    """Offer compact analytic solids; every offer still passes the general quality gate."""
    import cadquery as cq
    p = sample_mesh(mesh, 6000)
    center = p.mean(0)
    scale = max(float(np.linalg.norm(np.ptp(p, axis=0))), 1e-10)
    a = np.c_[2*(p-center), np.ones(len(p))]
    q = np.einsum("ij,ij->i", p-center, p-center)
    fit = np.linalg.lstsq(a, q, rcond=None)[0]
    origin = center+fit[:3]
    r = np.median(np.linalg.norm(p-origin, axis=1))
    if r > 0 and np.max(abs(np.linalg.norm(p-origin, axis=1)-r)) < args.tolerance:
        LOG.info("Trying analytic sphere")
        yield "sphere", cq.Solid.makeSphere(float(r), cq.Vector(*origin), angleDegrees1=-90)
    _, axes = np.linalg.eigh(np.cov(p.T))
    for k in range(3):
        axis = axes[:, k]
        h = (p-center) @ axis
        radial = np.linalg.norm((p-center)-h[:, None]*axis, axis=1)
        lo, hi = np.min(h), np.max(h)
        middle = (h > lo+.08*(hi-lo)) & (h < hi-.08*(hi-lo))
        if middle.sum() < 10:
            continue
        radius = float(np.median(radial[middle]))
        dr = radial-radius
        dz = np.maximum(lo-h, h-hi)
        sd = np.hypot(np.maximum(dr, 0), np.maximum(dz, 0)) + np.minimum(np.maximum(dr, dz), 0)
        if radius > 0 and np.max(abs(sd)) < args.tolerance:
            LOG.info("Trying analytic cylinder")
            yield "cylinder", cq.Solid.makeCylinder(radius, float(hi-lo), cq.Vector(*(center+axis*lo)), cq.Vector(*axis))
        # A torus' symmetry axis is one of the covariance axes for ordinary scans.
        major = float(np.median(radial))
        minor = float(np.median(np.hypot(radial-major, h)))
        if major > minor > 0 and np.max(abs(np.hypot(radial-major, h)-minor)) < args.tolerance:
            LOG.info("Trying analytic torus")
            yield "torus", cq.Solid.makeTorus(major, minor, cq.Vector(*center), cq.Vector(*axis))
    # Axis-aligned and covariance-aligned box candidates, all checked in both directions.
    for frame in [np.eye(3), axes]:
        frame = frame.copy()
        if np.linalg.det(frame) < 0:
            frame[:, 0] *= -1
        local = (mesh.vertices-center) @ frame
        lo, hi = local.min(0), local.max(0)
        dist = np.min(np.minimum(local-lo, hi-local), axis=1)
        if np.max(abs(dist)) < args.tolerance and np.min(hi-lo) > scale*1e-9:
            plane = cq.Plane(origin=cq.Vector(*(center+frame@((hi+lo)/2))),
                             xDir=cq.Vector(*frame[:, 0]), normal=cq.Vector(*frame[:, 2]))
            LOG.info("Trying analytic box")
            yield "box", cq.Workplane(plane).box(*[float(x) for x in hi-lo]).val()


_GRID = np.linspace(0., 1., 4)
_BERN_INV = np.linalg.inv(np.array([[math.comb(3, k)*s**k*(1-s)**(3-k)
                                    for k in range(4)] for s in _GRID]))


def corner_normals(mesh, crease_angle):
    """Average normals within crease-separated vertex fans; return sharp edge keys."""
    faces = mesh.faces
    normals = mesh.face_normals
    cos_limit = math.cos(math.radians(crease_angle))
    sharp = set()
    rows, cols = [], []
    for pair, edge in zip(mesh.face_adjacency, mesh.face_adjacency_edges):
        a, b = pair
        if np.dot(normals[a], normals[b]) < cos_limit:
            sharp.add(tuple(sorted(map(int, edge))))
            continue
        for vertex in edge:
            ia = int(3*a+np.flatnonzero(faces[a] == vertex)[0])
            ib = int(3*b+np.flatnonzero(faces[b] == vertex)[0])
            rows.extend([ia, ib]); cols.extend([ib, ia])
    size = 3*len(faces)
    graph = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(size, size))
    n, labels = connected_components(graph, directed=False)
    weighted = np.repeat(normals*mesh.area_faces[:, None], 3, axis=0)
    summed = np.zeros((n, 3))
    np.add.at(summed, labels, weighted)
    lengths = np.linalg.norm(summed, axis=1)
    if np.any(lengths < 1e-15):
        raise ReconstructionError("Inconsistent/cancelling vertex normals prevent smooth patch construction.")
    summed /= lengths[:, None]
    return summed[labels].reshape(-1, 3, 3), sharp


def pn_face(points, normals, straight, curvature=1.0):
    """One cubic triangular PN patch represented exactly as a tensor Bezier face.

    Shared boundaries use identical cubic curves; sharp boundaries stay straight.
    The collapsed parameter edge is a legitimate degenerate CAD edge, not a hole.
    This provides curved faces and C0 joins, not a guarantee of G1/G2 continuity.
    """
    import cadquery as cq
    from OCP.TColgp import TColgp_Array2OfPnt
    from OCP.gp import gp_Pnt
    from OCP.Geom import Geom_BezierSurface
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    a, b, c = points
    def control(a, b, n, line):
        return (2*a+b-(0 if line else curvature*n*np.dot(b-a, n)))/3
    ab = control(a, b, normals[0], straight[0]); ba = control(b, a, normals[1], straight[0])
    bc = control(b, c, normals[1], straight[1]); cb = control(c, b, normals[2], straight[1])
    ca = control(c, a, normals[2], straight[2]); ac = control(a, c, normals[0], straight[2])
    middle = 1.5*(ab+ba+bc+cb+ca+ac)/6 - .5*(a+b+c)/3
    # If there is no curvature, retain an exact analytic plane for later merging.
    controls = np.array([ab, ba, bc, cb, ca, ac, middle])
    linear_controls = np.array([(2*a+b)/3, (2*b+a)/3, (2*b+c)/3,
                                (2*c+b)/3, (2*c+a)/3, (2*a+c)/3, (a+b+c)/3])
    if np.max(np.linalg.norm(controls-linear_controls, axis=1)) < 1e-8:
        return cq.Face.makeFromWires(cq.Wire.makePolygon([cq.Vector(*x) for x in points], close=True)).wrapped
    values = np.empty((4, 4, 3))
    for i, u in enumerate(_GRID):
        for j, v in enumerate(_GRID):
            x, y, z = 1-u, u*(1-v), u*v
            values[i, j] = (x**3*a+y**3*b+z**3*c +
                            3*(x*x*y*ab+x*y*y*ba+y*y*z*bc+y*z*z*cb+z*z*x*ca+z*x*x*ac) +
                            6*x*y*z*middle)
    poles = np.einsum("ij,jkc,lk->ilc", _BERN_INV, values, _BERN_INV)
    poles[0, :, :] = a  # exact collapse; avoid artificial sliver edges
    array = TColgp_Array2OfPnt(1, 4, 1, 4)
    for i in range(4):
        for j in range(4):
            array.SetValue(i+1, j+1, gp_Pnt(*poles[i, j]))
    builder = BRepBuilderAPI_MakeFace(Geom_BezierSurface(array), 1e-7)
    if not builder.IsDone():
        raise ReconstructionError("Open CASCADE could not construct a curved patch.")
    return builder.Face()


def make_patches(mesh, args, curvature=1.0):
    import cadquery as cq
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Sewing
    from OCP.BRepCheck import BRepCheck_Shell, BRepCheck_NoError
    from OCP.BRepLib import BRepLib
    normals, sharp = corner_normals(mesh, args.crease_angle)
    seam_tol = min(args.tolerance*.001, 1e-5)
    sew = BRepBuilderAPI_Sewing(seam_tol)
    for i, f in enumerate(mesh.faces):
        line = [tuple(sorted((int(f[a]), int(f[b])))) in sharp for a, b in [(0, 1), (1, 2), (2, 0)]]
        sew.Add(pn_face(mesh.vertices[f], normals[i], line, curvature))
    sew.Perform()
    s = cq.Shape.cast(sew.SewedShape())
    shells = s.Shells()
    if args.target == "shell":
        if len(shells) != 1:
            raise ReconstructionError("Patches did not sew into one surface shell.")
        return shells[0].clean()
    if len(shells) != 1 or BRepCheck_Shell(shells[0].wrapped).Closed() != BRepCheck_NoError:
        raise ReconstructionError("Curved patches did not form one closed shell.")
    s = cq.Solid.makeSolid(shells[0])
    if not BRepLib.OrientClosedSolid_s(s.wrapped):
        raise ReconstructionError("Could not orient the reconstructed solid.")
    return s.clean()


def make_faceted_brep(mesh, args):
    """Convert an already qualified coarse closed mesh to a planar B-rep.

    This is the conservative fallback for thin or tightly twisted geometry where
    PN patches overshoot and intersect.  It remains concise relative to the scan:
    the adaptive face budget is enforced before this function is called.
    """
    import cadquery as cq
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Sewing
    from OCP.BRepCheck import BRepCheck_Shell, BRepCheck_NoError
    from OCP.BRepLib import BRepLib
    sew = BRepBuilderAPI_Sewing(min(args.tolerance * .001, 1e-5))
    for face in mesh.faces:
        points = [cq.Vector(*mesh.vertices[i]) for i in face]
        sew.Add(cq.Face.makeFromWires(cq.Wire.makePolygon(points, close=True)).wrapped)
    sew.Perform()
    sewn = cq.Shape.cast(sew.SewedShape())
    shells = sewn.Shells()
    if len(shells) != 1:
        raise ReconstructionError("Faceted fallback did not sew into one shell.")
    if args.target == "shell":
        return shells[0].clean()
    if BRepCheck_Shell(shells[0].wrapped).Closed() != BRepCheck_NoError:
        raise ReconstructionError("Faceted fallback did not form a closed shell.")
    solid = cq.Solid.makeSolid(shells[0])
    if not BRepLib.OrientClosedSolid_s(solid.wrapped):
        raise ReconstructionError("Could not orient the faceted fallback solid.")
    return solid.clean()


def topology_report(shape, target):
    from OCP.BRepCheck import BRepCheck_Analyzer, BRepCheck_Shell, BRepCheck_NoError
    from OCP.TopTools import TopTools_IndexedDataMapOfShapeListOfShape
    from OCP.TopExp import TopExp
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE
    from OCP.TopoDS import TopoDS
    from OCP.BRep import BRep_Tool
    mapping = TopTools_IndexedDataMapOfShapeListOfShape()
    TopExp.MapShapesAndAncestors_s(shape.wrapped, TopAbs_EDGE, TopAbs_FACE, mapping)
    free, nonmanifold = 0, 0
    for i in range(1, mapping.Extent()+1):
        edge = TopoDS.Edge_s(mapping.FindKey(i))
        if BRep_Tool.Degenerated_s(edge):
            continue
        n = mapping.FindFromIndex(i).Extent()
        # A periodic analytic face can use the same seam edge twice.
        seam = n == 1 and BRep_Tool.IsClosed_s(edge, TopoDS.Face_s(mapping.FindFromIndex(i).First()))
        free += int(n == 1 and not seam)
        nonmanifold += int(n > 2)
    shells = shape.Shells()
    closed = all(BRepCheck_Shell(s.wrapped).Closed() == BRepCheck_NoError for s in shells)
    valid = BRepCheck_Analyzer(shape.wrapped).IsValid()
    bb = shape.BoundingBox()
    r = {"valid": valid, "solids": len(shape.Solids()), "shells": len(shells),
         "faces": len(shape.Faces()), "free_edges": free, "nonmanifold_edges": nonmanifold,
         "closed_shells": closed, "bounds_mm": [[bb.xmin, bb.ymin, bb.zmin], [bb.xmax, bb.ymax, bb.zmax]],
         "surface_types": [f.geomType() for f in shape.Faces()]}
    if target == "solid":
        r["volume_mm3"] = shape.Volume(1e-8)
        valid = valid and r["solids"] == 1 and r["shells"] == 1 and closed and free == 0 and r["volume_mm3"] > 0
    else:
        valid = valid and len(shells) == 1 and r["solids"] == 0
    r["passed"] = bool(valid and not nonmanifold)
    return r


def self_interference(shape):
    """Ask the CAD kernel for face/face and lower-dimensional self interference."""
    from OCP.BOPAlgo import BOPAlgo_CheckerSI
    from OCP.TopTools import TopTools_ListOfShape
    shapes = TopTools_ListOfShape(); shapes.Append(shape.wrapped)
    checker = BOPAlgo_CheckerSI()
    checker.SetArguments(shapes)
    checker.SetLevelOfCheck(5)
    checker.Perform()
    if checker.HasErrors():
        raise ReconstructionError("CAD self-interference check could not complete.")
    count = checker.DS().Interferences().Extent()
    return {"checked": True, "interferences": int(count), "passed": count == 0}


def _check_worker(path, connection):
    """Isolate potentially long CAD-kernel checks from the controlling process."""
    try:
        import cadquery as cq
        from OCP.BRep import BRep_Builder
        from OCP.BRepTools import BRepTools
        from OCP.TopoDS import TopoDS_Shape
        shape = TopoDS_Shape()
        if not BRepTools.Read_s(shape, str(path), BRep_Builder()):
            raise ReconstructionError("Cannot load candidate B-rep for self checking.")
        connection.send(self_interference(cq.Shape.cast(shape)))
    except Exception as exc:
        connection.send({"error": f"{type(exc).__name__}: {exc}"})
    finally:
        connection.close()


def bounded_self_check(shape, args, filename="candidate.brep"):
    from OCP.BRepTools import BRepTools
    path = args.output/filename
    BRepTools.Write_s(shape.wrapped, str(path))
    context = mp.get_context("spawn")
    parent, child = context.Pipe(duplex=False)
    process = context.Process(target=_check_worker, args=(str(path), child))
    process.start(); child.close()
    process.join(args.check_timeout)
    if process.is_alive():
        process.terminate(); process.join(10); parent.close()
        raise ReconstructionError(f"CAD self-interference check exceeded {args.check_timeout:g} seconds. "
                                  "Candidate retained for diagnosis; increase --check-timeout to retry.")
    if not parent.poll():
        parent.close()
        raise ReconstructionError(f"CAD self-check process exited without a result ({process.exitcode}).")
    try:
        result = parent.recv()
    except EOFError as exc:
        raise ReconstructionError(f"CAD self-check process closed its result pipe (exit {process.exitcode}). Run the controller as a Python script.") from exc
    finally:
        parent.close()
    if "error" in result:
        raise ReconstructionError(result["error"])
    return result


def solid_boundary_euler(shape):
    """Count face holes and periodic seams in the CAD boundary Euler characteristic."""
    from OCP.BRep import BRep_Tool

    edges = sum(not BRep_Tool.Degenerated_s(edge.wrapped) for edge in shape.Edges())
    faces = sum(1 - len(face.innerWires()) for face in shape.Faces())
    return len(shape.Vertices()) - edges + faces


def export_verified(shape, reference, args, *, expected_euler=None, error_limit=None, face_limit=None):
    import cadquery as cq
    from OCP.Interface import Interface_Static
    from OCP.STEPControl import STEPControl_Writer, STEPControl_Reader, STEPControl_AsIs
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.BRepTools import BRepTools
    Interface_Static.SetCVal_s("write.step.schema", "AP214IS")
    Interface_Static.SetCVal_s("write.step.unit", "MM")
    path = args.output/".pending.step"
    writer = STEPControl_Writer()
    if writer.Transfer(shape.wrapped, STEPControl_AsIs) != IFSelect_RetDone or writer.Write(str(path)) != IFSelect_RetDone:
        raise ReconstructionError("STEP writer failed.")
    reader = STEPControl_Reader()
    if reader.ReadFile(str(path)) != IFSelect_RetDone or reader.TransferRoots() < 1:
        raise ReconstructionError("STEP readback failed.")
    back = cq.Shape.cast(reader.OneShape())
    topo = topology_report(back, args.target)
    if not topo["passed"]:
        raise ReconstructionError(f"STEP readback has invalid topology: {topo}")
    if expected_euler is not None and solid_boundary_euler(back) != expected_euler:
        raise ReconstructionError("STEP readback changed the boundary topology.")
    if face_limit is not None and topo["faces"] > face_limit:
        raise ReconstructionError("STEP readback did not preserve the face reduction.")
    # Compare readback to native CAD, independently of the source fitting check.
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    from OCP.gp import gp_Pnt
    points = tessellated(shape, min(.05, args.tolerance*.1)).vertices
    ids = np.linspace(0, len(points)-1, min(500, len(points)), dtype=int)
    distance = BRepExtrema_DistShapeShape()
    distance.LoadS2(back.Shells()[0].wrapped)
    errors = []
    for p in points[ids]:
        distance.LoadS1(BRepBuilderAPI_MakeVertex(gp_Pnt(*p)).Vertex())
        if not distance.Perform():
            raise ReconstructionError("STEP readback distance to native CAD could not be measured.")
        errors.append(distance.Value())
    max_error = float(max(errors))
    if max_error > min(.001, args.tolerance*.01):
        raise ReconstructionError(f"STEP readback moved sampled CAD points by {max_error:.6g} mm.")
    readback_check = bounded_self_check(back, args, ".readback.brep")
    if not readback_check["passed"]:
        raise ReconstructionError("STEP readback has CAD self-interference.")
    readback_quality = deviation_report(back, reference, args, readback=True)
    if not readback_quality["passed"]:
        raise ReconstructionError(f"STEP readback sampled deviation {readback_quality['sampled_max_mm']:.5g} mm exceeds the acceptance budget.")
    if error_limit is not None and readback_quality["sampled_max_mm"] > error_limit:
        raise ReconstructionError("STEP readback sampled deviation exceeds the post-pass accuracy limit.")
    BRepTools.Write_s(back.wrapped, str(args.output/"model.brep"))
    path.replace(args.output/"model.step")
    return topo, {"sampled_max_surface_change_mm": max_error, "points_checked": len(errors),
                  "self_interference": readback_check, "quality": readback_quality}


def write_preview(args):
    """Render the exterior reference and the STEP readback at the same scale."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LightSource
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    import cadquery as cq

    with np.load(args.output/"cleaned.npz", allow_pickle=False) as data:
        reference = trimesh.Trimesh(data["vertices"], data["faces"], process=False)
    shape = cq.importers.importStep(str(args.output/"model.step")).val()
    model = tessellated(shape, max(.05, args.tolerance * .2))
    fig = plt.figure(figsize=(11.5, 5.6), layout="constrained")
    lower = np.minimum(reference.bounds[0], model.bounds[0])
    upper = np.maximum(reference.bounds[1], model.bounds[1])
    span = np.maximum(upper - lower, max(upper - lower) * .02)
    center = (upper + lower) / 2
    for i, (mesh, title) in enumerate(((reference, "STL exterior"), (model, "STEP readback")), 1):
        ax = fig.add_subplot(1, 2, i, projection="3d")
        ax.add_collection3d(Poly3DCollection(mesh.triangles, facecolors="#7793a2",
                                            linewidth=0, shade=True,
                                            lightsource=LightSource(azdeg=290, altdeg=35)))
        for dim, setter in enumerate([ax.set_xlim, ax.set_ylim, ax.set_zlim]):
            setter(center[dim] - .53 * span[dim], center[dim] + .53 * span[dim])
        ax.set_box_aspect(span.copy())
        ax.set_proj_type("ortho")
        ax.view_init(*args.preview_view)
        ax.set_axis_off()
        ax.set_title(title)
    fig.savefig(args.output / "preview.png", dpi=170)
    plt.close(fig)


def try_curved_fit(coarse, reference, args, report):
    """Reduce normal-induced overshoot automatically; all variants remain curved."""
    from OCP.Standard import Standard_Failure

    for strength in [1., .5, .25, .125]:
        attempt = {"method": "curved_patches", "triangles": len(coarse.faces), "curvature_strength": strength}
        report["attempts"].append(attempt)
        try:
            candidate = make_patches(coarse, args, curvature=strength)
            topo = topology_report(candidate, args.target)
            if not topo["passed"]:
                raise ReconstructionError("Candidate failed CAD topology checks.")
            if "BEZIER" not in topo["surface_types"]:
                attempt["rejected"] = "all faces of the patch candidate are planar"
                continue
            attempt["faces"] = len(candidate.Faces())
            crossings = mesh_crossings(tessellated(candidate, min(.025,args.tolerance*.05)))
            if crossings:
                attempt.update(error="curved-patch tessellation has crossing triangles", crossing_face_pairs=crossings)
                continue
            quality = deviation_report(candidate, reference, args)
            attempt["quality"] = quality
            LOG.info("Patch fit (curvature %.3g): maximum sampled deviation %.4g mm", strength, quality["sampled_max_mm"])
            if not quality["passed"]:
                continue
            LOG.info("Checking CAD self interference (%s faces)", len(candidate.Faces()))
            checked = bounded_self_check(candidate, args)
            attempt["self_interference"] = checked
            if not checked["passed"]:
                LOG.info("Candidate interferes with itself; trying another reconstruction")
                continue
            report["self_interference"] = checked
            report["curvature_strength"] = strength
            return candidate, quality
        except (ValueError, RuntimeError, Standard_Failure) as exc:
            # Timeouts/checker failures must fail the run rather than restart a long check.
            if isinstance(exc, ReconstructionError) and ("seconds" in str(exc) or "self-check" in str(exc)):
                raise
            attempt["error"] = str(exc)
    return None


def fit_regions(reference, args, report):
    """Try generic smooth patches, then planar faces with bounded simplification."""
    if args.surface != "planar":
        budget = min(args.max_faces, len(reference.faces))
        if args.surface == "auto":
            budget = min(budget, 750)
        for count in sorted({min(100, budget), min(300, budget), min(750, budget), budget}):
            coarse = (reference.copy() if count == len(reference.faces) else
                      reference.simplify_quadric_decimation(face_count=count, aggression=5))
            screen = {"method": "curved_patch_screen", "target_triangles": count,
                      "coarse_triangles": len(coarse.faces)}
            if len(coarse.faces) > budget or not preserves_topology(coarse, reference, args.target):
                screen["rejected"] = "mesh topology or curved-patch budget"
                report["attempts"].append(screen)
                continue
            if mesh_crossings(coarse, max_pairs=1):
                screen["rejected"] = "crossing triangles in simplified mesh"
                report["attempts"].append(screen)
                continue
            fitted = try_curved_fit(coarse, reference, args, report)
            if fitted is not None:
                save_coarse(args.output, coarse)
                report["method"] = "curved_patches"
                return fitted
    if args.surface != "curved":
        from section_fit import axis_plane_levels, snap_mesh_planes

        snap_budget = min(args.tolerance * .10, .025)
        levels = tuple(axis_plane_levels(reference, snap_budget))
        if args.target == "solid":
            body = manifold_body(reference)
            ratios = (.5, .32, .24, .16, .12, .10, .09, .085, .08, .075, .07,
                      .064, .06, .055, .05, .04, .03, .02, 0.)
            candidates = ((ratio * args.tolerance, mesh_from_manifold(body.simplify(ratio * args.tolerance)))
                          for ratio in ratios)
        else:
            budget = min(args.max_faces, len(reference.faces))
            counts = sorted({min(100, budget), min(300, budget), min(750, budget), budget})
            candidates = ((None, reference.copy() if count == len(reference.faces) else
                           reference.simplify_quadric_decimation(face_count=count, aggression=5))
                          for count in counts)
        for deviation, coarse in candidates:
            details = {"method": "planar_regions", "coarse_triangles": len(coarse.faces),
                       "simplification_mm": deviation}
            if len(coarse.faces) > 2 * args.max_faces or not preserves_topology(coarse, reference, args.target):
                report["attempts"].append(dict(details, rejected="mesh topology or reconstruction budget"))
                continue
            aligned = snap_mesh_planes(coarse, levels, snap_budget) if levels else None
            for candidate_mesh in (aligned, coarse) if aligned is not None else (coarse,):
                attempt = dict(details, axis_planes_snapped=candidate_mesh is aligned)
                report["attempts"].append(attempt)
                fitted = try_planar_mesh(candidate_mesh, reference, args, attempt)
                if fitted is not None:
                    report.update(method="planar_regions", self_interference=attempt["self_interference"])
                    save_coarse(args.output, candidate_mesh)
                    return fitted
    raise ReconstructionError("No candidate passed the topology, deviation and face-budget checks. See report.json.")


def try_planar_mesh(coarse, reference, args, attempt):
    from OCP.Standard import Standard_Failure

    if mesh_crossings(coarse, max_pairs=1):
        attempt["rejected"] = "crossing triangles in simplified mesh"
        return None
    try:
        shape = make_faceted_brep(coarse, args)
        topology = topology_report(shape, args.target)
        attempt["faces"] = topology["faces"]
        if not topology["passed"] or topology["faces"] > args.max_faces:
            attempt["rejected"] = "CAD topology or face budget"
            return None
        quality = deviation_report(shape, reference, args)
    except (ValueError, RuntimeError, Standard_Failure) as exc:
        attempt["rejected"] = str(exc)
        return None
    attempt["quality"] = quality
    LOG.info("Planar region fit: %s faces, sampled deviation %.5g mm",
             topology["faces"], quality["sampled_max_mm"])
    if not quality["passed"]:
        return None
    checked = bounded_self_check(shape, args)
    attempt["self_interference"] = checked
    return (shape, quality) if checked["passed"] else None


def preserves_topology(mesh, reference, target):
    if not len(mesh.faces) or not mesh.is_winding_consistent:
        return False
    if mesh.euler_number != reference.euler_number:
        return False
    if target == "solid" and not mesh.is_watertight:
        return False
    return len(mesh.split(only_watertight=False, repair=False)) == 1


def save_coarse(output, mesh):
    np.savez_compressed(output / "coarse.npz", vertices=mesh.vertices, faces=mesh.faces)


def simplify_surface_candidates(shape, reference, args, baseline, error_limit, section, passes, *, budget):
    """Screen three fits, then bisect toward a tighter fit around the best result."""
    from io import BytesIO
    from OCP.BRepTools import BRepTools
    from OCP.Standard import Standard_Failure
    from OCP.TopTools import TopTools_FormatVersion_CURRENT
    from section_fit import make_section_solid, section_axes, slice_section_bands
    from surface_simplify import SurfaceProposal, planar_region_mesh, unify_domains

    euler = solid_boundary_euler(shape)
    curved = args.surface != "planar"
    mesh = None
    if set(baseline["surface_types"]) == {"PLANE"} and baseline["faces"] > 1:
        mesh = tessellated(shape, min(.025, args.tolerance * .05))
    if section is None and args.target == "solid" and baseline["faces"] > 4:
        axis = next(section_axes(reference), None)
        if axis is not None:
            section = (axis, min(args.tolerance * .10, .0125))

    def project_planes(distance, angle):
        flat = planar_region_mesh(mesh, distance, angle)
        if flat is None or mesh_crossings(flat, max_pairs=1):
            return None
        return make_faceted_brep(flat, args)

    sliced_bands = None

    def fit_sections(distance, _angle):
        nonlocal sliced_bands
        axis, epsilon = section
        if sliced_bands is None:
            sliced_bands = slice_section_bands(reference, axis, epsilon)
        return make_section_solid(reference, axis, epsilon, curved=curved, merge_budget=distance,
                                  sliced_bands=sliced_bands)

    methods = {}
    if mesh is not None:
        methods["fit_planes"] = project_planes
    if section is not None:
        methods["fit_sections"] = fit_sections

    tried = []
    proposals = []
    seen = set()
    for number in range(1, 6):
        parent = None
        if number <= 3:
            distance = budget * (.25, .5, 1.)[number - 1]
        else:
            parent = min(proposals, key=SurfaceProposal.rank) if proposals else None
            anchor = parent.fit_budget if parent else min(tried)
            lower = max((value for value in tried if value < anchor), default=0.)
            distance = (lower + anchor) / 2
        tried.append(distance)
        angle = math.radians(.25 + 1.75 * (distance / budget if budget else 0.))
        fit_pass = {"pass": number, "phase": "fit" if number <= 3 else "refine",
                    "fit_budget_mm": distance, "attempts": []}
        passes.append(fit_pass)
        merge_source = parent.shape if parent else shape
        if parent:
            fit_pass["refines_pass"] = parent.pass_number
        builds = {"merge_domains": lambda d, a: unify_domains(merge_source, d, a), **methods}
        for method, build in builds.items():
            attempt = {"method": method}
            fit_pass["attempts"].append(attempt)
            try:
                candidate = build(distance, angle)
                if candidate is None or len(candidate.Faces()) >= baseline["faces"]:
                    attempt["rejected"] = "no face reduction"
                    continue
                with BytesIO() as stream:
                    BRepTools.Write_s(candidate.wrapped, stream, False, False, TopTools_FormatVersion_CURRENT)
                    signature = hashlib.sha256(stream.getbuffer()).digest()
                if signature in seen:
                    attempt["rejected"] = "same geometry as a previous fit"
                    continue
                seen.add(signature)
                topology = topology_report(candidate, args.target)
                attempt["faces"] = topology["faces"]
                if (not topology["passed"] or solid_boundary_euler(candidate) != euler or
                        topology["closed_shells"] != baseline["closed_shells"] or
                        (args.surface == "curved" and set(topology["surface_types"]) == {"PLANE"})):
                    attempt["rejected"] = "topology or surface mode"
                    continue
                screen_limit = min(args.validation_samples or 2500, 2500)
                screen = deviation_report(candidate, reference, args, sample_limit=screen_limit)
                sampled = screen["sampled_max_mm"]
                attempt["screened_max_mm"] = sampled
                if not screen["passed"] or sampled > error_limit:
                    attempt["rejected"] = "sampled accuracy limit"
                    continue
                proposals.append(SurfaceProposal(candidate, topology, attempt, number, distance, sampled))
            except (ValueError, RuntimeError, Standard_Failure) as exc:
                attempt["rejected"] = str(exc)
    return sorted(proposals, key=SurfaceProposal.rank)


def export_postprocessed(shape, quality, reference, args, report, topology, checked, *, section=None,
                         expected_euler=None):
    """Publish a smaller qualified shape, falling back to the original on rejection."""
    from itertools import groupby
    from OCP.Standard import Standard_Failure

    default_budget = min(args.tolerance * .10, .05)
    extra = default_budget if args.post_pass_budget is None else args.post_pass_budget
    limit = quality["sampled_max_mm"] + extra
    post_pass = {"baseline_faces": topology["faces"], "max_added_deviation_mm": extra,
                 "baseline_sampled_max_mm": quality["sampled_max_mm"], "accuracy_limit_mm": limit,
                 "passes": [], "selected": None}
    report["post_pass"] = post_pass
    proposals = simplify_surface_candidates(shape, reference, args, topology, limit, section,
                                            post_pass["passes"], budget=extra or default_budget)
    for faces, group in groupby(proposals, key=lambda item: item.topology["faces"]):
        qualified = []
        for proposal in group:
            try:
                candidate_quality = deviation_report(proposal.shape, reference, args)
            except (ValueError, RuntimeError, Standard_Failure) as exc:
                proposal.attempt["rejected"] = str(exc)
                continue
            sampled = candidate_quality["sampled_max_mm"]
            proposal.attempt["validated_max_mm"] = sampled
            if not candidate_quality["passed"] or sampled > limit:
                proposal.attempt["rejected"] = "validated accuracy limit"
                continue
            qualified.append((sampled, candidate_quality, proposal))
        for _, candidate_quality, proposal in sorted(qualified, key=lambda item: item[0]):
            try:
                candidate_check = bounded_self_check(proposal.shape, args, ".post-pass.brep")
                if not candidate_check["passed"]:
                    proposal.attempt["rejected"] = "candidate has self-interference"
                    continue
                back, roundtrip = export_verified(proposal.shape, reference, args, error_limit=limit, face_limit=faces,
                                                  expected_euler=solid_boundary_euler(shape))
            except (ValueError, RuntimeError, Standard_Failure) as exc:
                proposal.attempt["rejected"] = str(exc)
                continue
            post_pass["selected"] = {"pass": proposal.pass_number, "method": proposal.attempt["method"],
                                     "faces": back["faces"]}
            LOG.info("Surface post-pass: %s to %s faces, STEP sampled deviation %.5g mm",
                     topology["faces"], back["faces"], roundtrip["quality"]["sampled_max_mm"])
            report.update(quality=candidate_quality, topology_before_export=proposal.topology,
                          self_interference=candidate_check, topology=back, step_roundtrip=roundtrip)
            return
    back, roundtrip = export_verified(shape, reference, args, expected_euler=expected_euler)
    report.update(quality=quality, topology_before_export=topology,
                  self_interference=checked, topology=back, step_roundtrip=roundtrip)


def try_section_fit(reference, args, report):
    """Try analytic profiles before simplification can tilt or facet their supports."""
    from OCP.Standard import Standard_Failure
    from section_fit import make_section_solid, section_axes

    if args.target != "solid":
        return False
    curved = args.surface != "planar"
    method = "analytic_sections" if curved else "planar_sections"
    budget = min(args.tolerance * .10, .0125)
    expected_euler = reference.euler_number
    for axis in section_axes(reference):
        for epsilon in (budget, budget / 2, budget / 4):
            attempt = {"method": method, "axis": "XYZ"[axis], "profile_fit_mm": epsilon}
            report["attempts"].append(attempt)
            try:
                candidate = make_section_solid(reference, axis, epsilon, curved=curved)
                topology = topology_report(candidate, args.target)
                attempt["faces"] = topology["faces"]
                if (not topology["passed"] or topology["faces"] > args.max_faces or
                        solid_boundary_euler(candidate) != expected_euler):
                    attempt["rejected"] = "CAD topology or face budget"
                    continue
                if curved and "CYLINDER" not in topology["surface_types"]:
                    attempt["rejected"] = "no cylindrical surfaces recovered"
                    continue
                quality = deviation_report(candidate, reference, args)
            except (ValueError, RuntimeError, Standard_Failure) as exc:
                attempt["rejected"] = str(exc)
                continue
            attempt["quality"] = quality
            LOG.info("Section fit along %s (profile budget %.4g mm): %s faces, sampled deviation %.5g mm",
                     attempt["axis"], epsilon, topology["faces"], quality["sampled_max_mm"])
            if not quality["passed"]:
                continue
            checked = bounded_self_check(candidate, args)
            attempt["self_interference"] = checked
            if not checked["passed"]:
                continue
            try:
                export_postprocessed(candidate, quality, reference, args, report, topology, checked,
                                     section=(axis, epsilon), expected_euler=expected_euler)
            except ReconstructionError as exc:
                if "seconds" in str(exc) or "self-check" in str(exc):
                    raise
                attempt["rejected"] = str(exc)
                continue
            report["method"] = method
            return True
    return False


def run(args, report):
    if args.prepare_only:
        _, report["input"] = prepare_npz(args.input, args.output, args.units)
        report["status"] = "prepared"
        return
    original, report["input"] = prepare_npz(args.input, args.output, args.units)
    mesh = clean_mesh(original, args, report)
    report["attempts"] = []
    shape = None
    if args.target == "solid" and args.surface != "planar":
        for name, candidate in primitive_candidates(mesh, args):
            if args.surface == "curved" and name == "box":
                continue
            quality = deviation_report(candidate, mesh, args)
            report["attempts"].append({"method": name, "quality": quality})
            if quality["passed"]:
                shape = candidate
                report["method"] = "analytic_" + name
                break
    try_sections = shape is None
    if report.get("method") == "analytic_box":
        from section_fit import AXIS_COSINE

        box_normals = np.array([face.normalAt().toTuple() for face in shape.Faces()])
        # A permissive deviation budget can accept a box around real fillets.
        # Offer the section fit first when the mesh has other face directions.
        try_sections = np.any(np.max(abs(mesh.face_normals @ box_normals.T), axis=1) < AXIS_COSINE)
    if try_sections and try_section_fit(mesh, args, report):
        finish_run(args, report)
        return
    if shape is None:
        shape, quality = fit_regions(mesh, args, report)
    report["quality"] = quality
    if not quality["passed"]:
        raise ReconstructionError(f"Requested {args.tolerance:g} mm deviation not met; sampled maximum is {quality['sampled_max_mm']:.4g} mm.")
    topo = topology_report(shape, args.target)
    report["topology_before_export"] = topo
    if not topo["passed"] or topo["faces"] > args.max_faces:
        raise ReconstructionError("Reconstruction failed solid/shell topology or face-budget checks.")
    if "self_interference" not in report:
        LOG.info("Checking CAD self interference (%s faces)", topo["faces"])
        report["self_interference"] = bounded_self_check(shape, args)
    if not report["self_interference"]["passed"]:
        raise ReconstructionError("Reconstructed CAD has self interference; no STEP published.")
    export_postprocessed(shape, quality, mesh, args, report, topo, report["self_interference"])
    finish_run(args, report)


def finish_run(args, report):
    report["status"] = "success"
    if args.preview:
        try:
            write_preview(args)
            report["preview"] = "preview.png"
        except Exception as exc:
            report["preview_warning"] = str(exc)
            LOG.warning("CAD export succeeded; preview failed: %s", exc)


def parse_args(argv=None):
    cfg_parser = argparse.ArgumentParser(add_help=False)
    cfg_parser.add_argument("--config", type=Path)
    known, _ = cfg_parser.parse_known_args(argv)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("input", type=Path, help="binary or ASCII STL (coordinates have no embedded units)")
    parser.add_argument("--config", type=Path, help="JSON defaults; command-line options take precedence")
    parser.add_argument("--output", type=Path, required=True, help="directory for NPZ, B-rep, STEP and JSON report")
    parser.add_argument("--units", choices=list(SCALES), default="mm", help="input units; all output is mm")
    parser.add_argument("--target", choices=["solid", "shell"], default="solid")
    parser.add_argument("--tolerance", type=float, default=.5, help="maximum accepted sampled deviation in mm")
    parser.add_argument("--post-pass-budget", type=float, metavar="MM", default=argparse.SUPPRESS,
                        help="maximum added sampled deviation during post-processing in mm "
                             "(default: 10%% of --tolerance, capped at 0.05 mm)")
    parser.add_argument("--max-faces", type=int, default=4000, help="upper bound for CAD faces")
    parser.add_argument("--validation-samples", type=int, default=0, help="per-direction validation budget; 0 checks every vertex and face centre plus interior samples")
    parser.add_argument("--check-timeout", type=float, default=600., help="maximum seconds per candidate for the CAD self-interference check")
    parser.add_argument("--crease-angle", type=float, default=40., help="preserve larger dihedral angles as sharp edges, in degrees")
    parser.add_argument("--weld", type=float, default=0., help="optional near-duplicate vertex merge distance in mm")
    parser.add_argument("--drop-component-below", type=float, default=0., help="explicitly discard components with bounding diagonal below this many mm")
    parser.add_argument("--max-hole-diameter", type=float, default=1., help="auto-cap convex planar holes below this bounding diagonal (mm); 0 refuses holes")
    parser.add_argument("--surface", choices=["auto", "curved", "planar"], default="auto",
                        help="candidate surface families; curved requires a curved face")
    parser.add_argument("--prepare-only", action="store_true", help="only parse STL, convert units and save scan.npz")
    parser.add_argument("--preview", action="store_true", help="also render a diagnostic input/output PNG")
    parser.add_argument("--preview-view", nargs=3, type=float, metavar=("ELEV", "AZIM", "ROLL"),
                        default=(22, -65, 0), help="preview camera angles in degrees")
    parser.add_argument("--overwrite", action="store_true", help="replace known files in an existing run directory")
    if known.config:
        try:
            config = json.loads(known.config.read_text())
            valid = {a.dest for a in parser._actions} - {"input", "help", "config"}
            if not isinstance(config, dict) or set(config)-valid:
                parser.error("Configuration must be an object of known option names (use underscores).")
            parser.set_defaults(**config)
        except (OSError, ValueError) as exc:
            parser.error(f"Cannot read configuration: {exc}")
    args = parser.parse_args(argv)
    if args.tolerance <= 0 or not math.isfinite(args.tolerance) or args.max_faces < 4 or args.validation_samples < 0:
        parser.error("tolerance must be finite/positive, max-faces >= 4, validation-samples >= 0")
    budget = getattr(args, "post_pass_budget", None)
    if budget is not None and (type(budget) not in (int, float) or not 0 <= budget < math.inf):
        parser.error("post-pass-budget must be finite and non-negative")
    args.post_pass_budget = budget
    if not 0 < args.crease_angle <= 180 or min(args.weld, args.drop_component_below, args.max_hole_diameter) < 0:
        parser.error("crease-angle must be (0,180]; cleanup distances cannot be negative")
    if args.check_timeout <= 0 or not math.isfinite(args.check_timeout):
        parser.error("check-timeout must be finite and positive")
    if args.units not in SCALES or args.target not in ("solid", "shell") or args.surface not in ("auto", "curved", "planar"):
        parser.error("Invalid units, target or surface in configuration")
    if len(args.preview_view) != 3 or not all(math.isfinite(angle) for angle in args.preview_view):
        parser.error("preview-view requires three finite angles")
    args.input = args.input.resolve()
    args.output = Path(args.output).resolve()
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.output.exists() and any(args.output.iterdir()) and not args.overwrite:
        print("Output directory is not empty; use a new directory or --overwrite.", file=sys.stderr)
        return 2
    args.output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(message)s", handlers=[
        logging.StreamHandler(), logging.FileHandler(args.output/"workflow.log", mode="w")], force=True)
    # Overwrite is explicit. Remove only this program's previous published artifacts.
    if args.overwrite:
        for name in ["model.step", "model.brep", ".pending.step", ".readback.brep", ".post-pass.brep",
                     "candidate.brep", "coarse.npz", "scan.npz", "cleaned.npz", "preview.png"]:
            (args.output/name).unlink(missing_ok=True)
    start = time.monotonic()
    report = {"workflow_version": "2.0.0", "status": "running", "settings": {
        k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "limitations": ["Automatic best-effort reconstruction; success is not guaranteed for arbitrary scans.",
                        "Deviation is a reproducible sampled check, not a certified continuous Hausdorff bound.",
                        "General curved patches have shared C0 boundaries; G1/G2 continuity is not guaranteed."]}
    from importlib.metadata import version
    report["environment"] = {"python": sys.version, "platform": sys.platform,
                              "packages": {k: version(k) for k in ["numpy", "scipy", "cadquery", "cadquery-ocp", "trimesh", "fast-simplification", "rtree", "networkx", "manifold3d"]}}
    code = 0
    try:
        run(args, report)
    except (ReconstructionError, OSError, ValueError) as exc:
        report.update(status="failed", error=str(exc)); LOG.error("FAILED: %s", exc); code = 2
    except Exception as exc:
        report.update(status="error", error=f"{type(exc).__name__}: {exc}")
        LOG.exception("Unexpected failure"); code = 3
    finally:
        (args.output/".pending.step").unlink(missing_ok=True)
        (args.output/".readback.brep").unlink(missing_ok=True)
        (args.output/".post-pass.brep").unlink(missing_ok=True)
        report["elapsed_seconds"] = round(time.monotonic()-start, 3)
        (args.output/"report.json").write_text(json.dumps(report, indent=2)+"\n")
    LOG.info("%s; report: %s", report["status"].upper(), args.output/"report.json")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
