"""Post-fit geometry operations. The controller qualifies each proposed shape."""

from dataclasses import dataclass
import math

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


@dataclass
class SurfaceProposal:
    shape: object
    topology: dict
    attempt: dict
    pass_number: int
    fit_budget: float
    screened_error: float

    def rank(self):
        return self.topology["faces"], self.screened_error, self.fit_budget


def unify_domains(shape, distance, angle):
    """Merge faces on matching analytic supports and remove internal edges."""
    import cadquery as cq
    from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain

    unifier = ShapeUpgrade_UnifySameDomain(shape.wrapped, True, True, False)
    unifier.SetSafeInputMode(True)
    unifier.SetLinearTolerance(distance)
    unifier.SetAngularTolerance(angle)
    unifier.Build()
    return cq.Shape.cast(unifier.Shape())


def planar_region_mesh(mesh, distance, angle):
    """Fit adjacent near-planar triangles and keep shared vertices at intersections."""
    adjacent = mesh.face_adjacency
    normals = mesh.face_normals
    similarity = np.sum(normals[adjacent[:, 0]] * normals[adjacent[:, 1]], axis=1)
    a, b = adjacent[similarity >= math.cos(angle)].T
    graph = coo_matrix((np.ones(len(a)), (a, b)), shape=(len(mesh.faces), len(mesh.faces)))
    _, labels = connected_components(graph, directed=False)

    constraints = {}
    changed = False
    order = np.argsort(labels, kind="stable")
    for group in np.split(order, np.flatnonzero(np.diff(labels[order])) + 1):
        if len(group) < 2:
            continue
        ids = np.unique(mesh.faces[group])
        points = mesh.vertices[ids]
        center = points.mean(axis=0)
        _, _, directions = np.linalg.svd(points - center, full_matrices=False)
        normal = directions[-1]
        # Retain an exact global plane when it accounts for most of a region.
        axis = np.eye(3)[np.argmax(abs(normal))]
        aligned = abs(normals[group] @ axis) > 1 - 1e-12
        if mesh.area_faces[group][aligned].sum() > .5 * mesh.area_faces[group].sum():
            normal = axis
        offsets = (center - points) @ normal
        if np.max(abs(offsets)) > distance or np.min(abs(normals[group] @ normal)) < math.cos(angle):
            continue
        changed |= bool(np.max(abs(offsets)) > 1e-8)
        for vertex, offset in zip(ids, offsets):
            constraints.setdefault(vertex, []).append((normal, offset))

    if not changed:
        return None
    vertices = mesh.vertices.copy()
    for vertex, planes in constraints.items():
        directions, offsets = zip(*planes)
        if len(planes) == 1:
            shift = directions[0] * offsets[0]
        else:
            shift = np.linalg.lstsq(directions, offsets, rcond=1e-10)[0]
            if np.max(abs(directions @ shift - offsets)) > 1e-8:
                return None
        if np.linalg.norm(shift) > distance:
            return None
        vertices[vertex] += shift
    result = mesh.copy()
    result.vertices = vertices
    if np.any(result.area_faces <= 0) or np.any(np.sum(normals * result.face_normals, axis=1) <= 0):
        return None
    return result
