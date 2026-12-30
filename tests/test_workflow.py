import json
from pathlib import Path
import struct
import sys

import cadquery as cq
import numpy as np
import pytest
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import scan_to_step as workflow


def stl(tmp_path, mesh, name="input.stl"):
    path = tmp_path/name
    mesh.export(path)
    return path


def execute(tmp_path, path, *options):
    output = tmp_path/("result_"+str(len(list(tmp_path.glob("result_*")))))
    code = workflow.main([str(path), "--output", str(output), *options])
    return code, output, json.loads((output/"report.json").read_text())


def test_binary_stl_indexes_vertices_without_modifying_positions(tmp_path):
    path = stl(tmp_path, trimesh.creation.icosphere(subdivisions=1))
    # A binary header is allowed to start with 'solid'.
    data = bytearray(path.read_bytes()); data[:5] = b"solid"; path.write_bytes(data)
    vertices, faces, encoding = workflow.read_stl(path)
    n = struct.unpack("<I", data[80:84])[0]
    facets = np.frombuffer(data, dtype=np.dtype([("n","<f4",3),("v","<f4",(3,3)),("a","<u2")]), count=n, offset=84)
    expected, inverse = np.unique(facets["v"].reshape(-1,3),axis=0,return_inverse=True)
    assert encoding == "binary"
    np.testing.assert_array_equal(vertices,expected)
    np.testing.assert_array_equal(faces,inverse.reshape(-1,3))


def test_ascii_stl_to_npz_units_and_no_pickle(tmp_path):
    path = tmp_path/"triangle.stl"
    path.write_text("""solid test
facet normal 0 0 1
outer loop
vertex 0 0 0
vertex 1e0 0 0
vertex 0 1.0 0
endloop
endfacet
endsolid test
""")
    code, output, report = execute(tmp_path,path,"--prepare-only","--units","inch")
    assert code == 0 and report["status"] == "prepared"
    with np.load(output/"scan.npz",allow_pickle=False) as data:
        assert data["vertices"].max() == 25.4
        assert data["faces"].shape == (1,3)
        assert json.loads(str(data["metadata_json"]))["array_units"] == "mm"


@pytest.mark.parametrize("payload", [b"", b"solid empty\nendsolid", b"\0"*83,
                                      b"solid s\nfacet normal 0 0 1\nvertex 0 0 0\nendfacet"])
def test_malformed_input_fails(tmp_path,payload):
    path = tmp_path/"bad.stl"; path.write_bytes(payload)
    code, output, report = execute(tmp_path,path)
    assert code == 2 and report["status"] == "failed"
    assert not (output/"model.step").exists()


def test_default_settings_and_config_override(tmp_path):
    config = tmp_path/"config.json"
    config.write_text(json.dumps({"tolerance":.7,"target":"shell","post_pass_budget":.02}))
    args = workflow.parse_args(["part.stl","--output",str(tmp_path/"out")])
    assert args.tolerance == .5 and args.target == "solid" and args.validation_samples == 0
    assert args.post_pass_budget is None
    args = workflow.parse_args(["part.stl","--output",str(tmp_path/"out"),"--config",str(config),"--tolerance",".2"])
    assert args.tolerance == .2 and args.target == "shell"
    assert args.post_pass_budget == .02
    args = workflow.parse_args(["part.stl", "--output", str(tmp_path/"out"), "--config", str(config),
                                "--post-pass-budget", "0"])
    assert args.post_pass_budget == 0


@pytest.mark.parametrize("budget", ["-0.01", "inf", "nan"])
def test_post_pass_budget_must_be_finite_and_non_negative(tmp_path, budget):
    with pytest.raises(SystemExit, match="2"):
        workflow.parse_args(["part.stl", "--output", str(tmp_path/"out"), "--post-pass-budget", budget])


def test_surface_distance_uses_triangle_interiors_and_edges():
    offset = np.array([430.125, -800.25, 9.5])
    vertices = np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0], [2, 2, 0], [1, 0, 3]])
    mesh = trimesh.Trimesh(vertices + offset, [[0, 1, 2], [1, 3, 2], [0, 4, 1]], process=False)
    points = np.array([[.5, .5, .125], [1, .125, 2], [2, 2, 0], [3, 3, -1], [.25, 1.75, 0]]) + offset
    _, expected, _ = trimesh.proximity.closest_point_naive(mesh, points)
    np.testing.assert_allclose(workflow.distances(mesh, points), expected, atol=1e-12, rtol=0)


def test_box_is_concise_closed_solid_after_step_readback(tmp_path):
    path = stl(tmp_path,trimesh.creation.box([20,30,10]))
    code, output, report = execute(tmp_path, path, "--post-pass-budget", "0")
    assert code == 0, report
    assert report["method"] == "analytic_box"
    assert report["topology"]["faces"] == 6
    assert report["topology"]["volume_mm3"] == pytest.approx(6000)
    assert report["topology"]["free_edges"] == 0
    assert report["self_interference"]["passed"]
    assert cq.importers.importStep(str(output/"model.step")).val().isValid()
    assert report["post_pass"]["max_added_deviation_mm"] == 0
    assert report["post_pass"]["selected"] is None
    assert len(report["post_pass"]["passes"]) == 5


def test_sphere_becomes_one_analytic_face(tmp_path):
    path = stl(tmp_path,trimesh.creation.icosphere(subdivisions=2,radius=10))
    code, output, report = execute(tmp_path,path)
    assert code == 0, report
    assert report["method"] == "analytic_sphere"
    assert report["topology"]["faces"] == 1
    assert report["quality"]["passed"]
    assert report["step_roundtrip"]["sampled_max_surface_change_mm"] < 1e-5


def test_section_prepass_recovers_cylinders_and_aligned_planes(tmp_path):
    from OCP.BRepAdaptor import BRepAdaptor_Surface

    capsule = (cq.Workplane("XY").moveTo(-5, -3).lineTo(5, -3)
               .threePointArc((8, 0), (5, 3)).lineTo(-5, 3)
               .threePointArc((-8, 0), (-5, -3)).close().extrude(12).val())
    mesh = workflow.tessellated(capsule, .01)
    # Add a small shear to emulate the loss of axis alignment in the input scan.
    mesh.vertices[:, 1] += .0015 * mesh.vertices[:, 0] + .001 * mesh.vertices[:, 2]
    code, output, report = execute(tmp_path, stl(tmp_path, mesh), "--tolerance", "1.5")
    assert code == 0, report
    assert any(attempt["method"] == "box" and attempt["quality"]["passed"]
               for attempt in report["attempts"])
    assert report["method"] == "analytic_sections"
    assert report["step_roundtrip"]["quality"]["passed"]
    assert report["step_roundtrip"]["quality"]["sampled_max_mm"] < .03
    assert report["post_pass"]["baseline_faces"] == 7
    assert report["post_pass"]["selected"]["method"] == "fit_sections"
    assert report["post_pass"]["selected"]["faces"] == 6
    shape = cq.importers.importStep(str(output / "model.step")).val()
    cylinders = [face for face in shape.Faces() if face.geomType() == "CYLINDER"]
    assert len(cylinders) == 2
    assert sum(face.Area() for face in cylinders) == pytest.approx(2 * np.pi * 3 * 12, rel=.01)
    assert all(BRepAdaptor_Surface(face.wrapped).Cylinder().Radius() == pytest.approx(3, abs=.08)
               for face in cylinders)
    planes = [face for face in shape.Faces() if face.geomType() == "PLANE"]
    assert len(planes) == 4
    assert all(np.count_nonzero(abs(np.asarray(face.normalAt().toTuple())) > 1e-9) == 1
               for face in planes)


def test_planar_shell_snaps_only_supported_axis_planes(tmp_path):
    vertices = [[0, 0, 0], [4, 0, .008], [4, 4, .008], [0, 4, 0], [8, 0, 1], [8, 4, 1]]
    mesh = trimesh.Trimesh(vertices, [[0, 1, 2], [0, 2, 3], [1, 4, 5], [1, 5, 2]], process=False)
    code, output, report = execute(tmp_path, stl(tmp_path, mesh), "--surface", "planar", "--target", "shell")
    assert code == 0, report
    assert any(attempt.get("axis_planes_snapped") for attempt in report["attempts"])
    shape = cq.importers.importStep(str(output / "model.step")).val()
    assert len(shape.Faces()) == 2
    slopes = sorted(abs(face.normalAt().x) for face in shape.Faces())
    assert slopes[0] == pytest.approx(0, abs=1e-10)
    assert slopes[1] > .2


def test_post_pass_fits_one_oblique_plane_through_noisy_triangles(tmp_path):
    vertices = [[0, 0, 0], [10, 0, 5], [10, 10, 5], [0, 10, 0], [5, 5, 2.52]]
    triangles = [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]]
    mesh = trimesh.Trimesh(vertices, triangles, process=False)
    path = stl(tmp_path, mesh)
    options = ("--surface", "planar", "--target", "shell")
    code, output, report = execute(tmp_path, path, *options)
    assert code == 0, report
    post = report["post_pass"]
    assert [step["phase"] for step in post["passes"]] == ["fit"] * 3 + ["refine"] * 2
    assert len({step["fit_budget_mm"] for step in post["passes"]}) == 5
    assert post["baseline_faces"] == 4
    assert post["selected"]["faces"] == 1
    shape = cq.importers.importStep(str(output / "model.step")).val()
    face, = shape.Faces()
    assert face.geomType() == "PLANE"
    assert len(face.outerWire().Edges()) == 4
    assert report["step_roundtrip"]["quality"]["sampled_max_mm"] < .02

    code, _, tight = execute(tmp_path, path, *options, "--post-pass-budget", ".003")
    assert code == 0, tight
    assert tight["post_pass"]["max_added_deviation_mm"] == .003
    assert len(tight["post_pass"]["passes"]) == 5
    assert tight["post_pass"]["selected"] is None
    assert tight["topology"]["faces"] == 4


def test_open_surface_refuses_invented_solid_and_supports_shell(tmp_path):
    mesh = trimesh.Trimesh([[0,0,0],[10,0,0],[10,10,0],[0,10,0]],[[0,1,2],[0,2,3]],process=False)
    path = stl(tmp_path,mesh)
    code, output, report = execute(tmp_path,path)
    assert code == 2 and "Open boundary" in report["error"]
    assert not (output/"model.step").exists()
    code, output, report = execute(tmp_path,path,"--target","shell")
    assert code == 0, report
    assert report["topology"]["solids"] == 0
    assert report["topology"]["shells"] == 1
    assert report["topology"]["faces"] == 1


def test_nonmanifold_and_disconnected_bodies_are_rejected(tmp_path):
    nonmanifold = trimesh.Trimesh([[0,0,0],[2,0,0],[0,2,0],[0,-2,0],[0,0,2]],
                                  [[0,1,2],[1,0,3],[0,1,4]],process=False)
    path = stl(tmp_path,nonmanifold)
    code, _, report = execute(tmp_path,path)
    assert code == 2 and "Non-manifold" in report["error"]
    a = trimesh.creation.box(); b = a.copy(); b.apply_translation([5,0,0])
    path = stl(tmp_path,trimesh.util.concatenate([a,b]),"two.stl")
    code, _, report = execute(tmp_path,path)
    assert code == 2 and "do not join" in report["error"]


def test_tight_tolerance_and_face_budget_do_not_publish_bad_step(tmp_path):
    path = stl(tmp_path,trimesh.creation.icosphere(subdivisions=2,radius=10))
    code, output, report = execute(tmp_path,path,"--surface","curved","--max-faces","20","--tolerance",".001","--validation-samples","500")
    assert code == 2 and report["attempts"]
    assert not (output/"model.step").exists()


def test_curved_patches_are_watertight_and_not_flat_triangles(tmp_path):
    args = workflow.parse_args(["x.stl","--output",str(tmp_path)])
    mesh = trimesh.creation.icosphere(subdivisions=1,radius=10)
    shape = workflow.make_patches(mesh,args)
    topo = workflow.topology_report(shape,"solid")
    assert topo["passed"] and topo["free_edges"] == 0
    assert "BEZIER" in topo["surface_types"]
    assert workflow.mesh_crossings(mesh) == []
    assert workflow.mesh_crossings(workflow.tessellated(shape,.025)) == []



def test_touching_closed_shells_join_to_one_solid(tmp_path):
    # The opposing contact faces share an area and are internal after union.
    first = trimesh.creation.box([4, 4, 4])
    second = trimesh.creation.box([2, 2, 4])
    second.apply_translation([3, 0, 0])
    path = stl(tmp_path, trimesh.util.concatenate([first, second]))
    code, output, report = execute(tmp_path, path, "--surface", "planar")
    assert code == 0, report
    assert report["cleanup"]["union"]["input_shells"] == 2
    assert report["topology"]["solids"] == 1
    assert report["topology"]["volume_mm3"] == pytest.approx(80)
    assert report["step_roundtrip"]["self_interference"]["passed"]
    assert (output / "cleaned.npz").is_file()


def test_fast_crossing_screen_detects_nonadjacent_intersections():
    a = trimesh.creation.box([10,10,10])
    b = a.copy()
    b.apply_transform(trimesh.transformations.rotation_matrix(.4,[1,1,1]))
    b.apply_translation([4,1,0])
    assert workflow.mesh_crossings(trimesh.util.concatenate([a,b]))


def test_self_interference_check_detects_overlapping_solids():
    a = cq.Workplane("XY").box(10,10,10).val()
    b = a.translate((5,0,0))
    assert workflow.self_interference(a)["passed"]
    assert not workflow.self_interference(cq.Compound.makeCompound([a,b]))["passed"]


def test_rerun_requires_explicit_overwrite(tmp_path):
    path = stl(tmp_path,trimesh.creation.box())
    code, output, _ = execute(tmp_path,path)
    assert code == 0
    assert workflow.main([str(path),"--output",str(output)]) == 2
    assert (output/"model.step").exists()
