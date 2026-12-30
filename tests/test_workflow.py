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
    config.write_text(json.dumps({"tolerance":.7,"target":"shell"}))
    args = workflow.parse_args(["part.stl","--output",str(tmp_path/"out")])
    assert args.tolerance == .5 and args.target == "solid" and args.validation_samples == 0
    args = workflow.parse_args(["part.stl","--output",str(tmp_path/"out"),"--config",str(config),"--tolerance",".2"])
    assert args.tolerance == .2 and args.target == "shell"


def test_box_is_concise_closed_solid_after_step_readback(tmp_path):
    path = stl(tmp_path,trimesh.creation.box([20,30,10]))
    code, output, report = execute(tmp_path,path)
    assert code == 0, report
    assert report["method"] == "analytic_box"
    assert report["topology"]["faces"] == 6
    assert report["topology"]["volume_mm3"] == pytest.approx(6000)
    assert report["topology"]["free_edges"] == 0
    assert report["self_interference"]["passed"]
    assert cq.importers.importStep(str(output/"model.step")).val().isValid()


def test_sphere_becomes_one_analytic_face(tmp_path):
    path = stl(tmp_path,trimesh.creation.icosphere(subdivisions=2,radius=10))
    code, output, report = execute(tmp_path,path)
    assert code == 0, report
    assert report["method"] == "analytic_sphere"
    assert report["topology"]["faces"] == 1
    assert report["quality"]["passed"]
    assert report["step_roundtrip"]["sampled_max_surface_change_mm"] < 1e-5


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
