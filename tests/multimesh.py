# SPDX-License-Identifier: GPL-3.0-or-later
"""Run in a Blender factory-startup background process."""
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import bpy

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cherry_shader_loader as addon
from cherry_shader_loader.transfer import source_mesh_names, preflight, transfer
from cherry_shader_loader.compact import build

addon.register()
ctx = bpy.context
wm = ctx.window_manager
bpy.ops.object.armature_add()
rig = ctx.object
rig.data.bones[0].name = 'Pivot'
bpy.ops.mesh.primitive_cube_add()
obj = ctx.object
obj.name = 'Part A'
obj.modifiers.new('Any bind', 'ARMATURE').object = rig
obj.data.materials.append(bpy.data.materials.new('A'))
other = obj.copy()
other.data = obj.data.copy()
other.name = 'Part B'
other.data.materials[0] = bpy.data.materials.new('B')
ctx.scene.collection.objects.link(other)
# An unrelated missing image must not block the other mesh.
mat = other.data.materials[0]
mat.use_nodes = True
img = bpy.data.images.new('Missing', 8, 8)
img.source = 'FILE'
img.filepath = '//missing_file_for_test.png'
mat.node_tree.nodes.new('ShaderNodeTexImage').image = img
with TemporaryDirectory() as tmp:
    source = Path(tmp) / 'scene.blend'
    preset = Path(tmp) / 'part.aha'
    bpy.data.libraries.write(str(source), {ctx.scene})
    wm.csl_render_source = str(source)
    before = set(bpy.data.user_map())
    assert source_mesh_names(source) == ['Part A', 'Part B']
    assert before == set(bpy.data.user_map())
    for action in (lambda: preflight(ctx, str(source)), lambda: build(source, preset, include_rig=False)):
        try:
            action()
        except ValueError as exc:
            assert '网格' in str(exc), exc
        else:
            raise AssertionError('ambiguous input accepted')
        assert before == set(bpy.data.user_map())
    wm.csl_source_object = 'Part B'
    try:
        preflight(ctx, str(source))
    except ValueError as exc:
        assert '贴图缺失' in str(exc), exc
    else:
        raise AssertionError('missing asset ignored')
    # Bundle all meshes only after both materials are usable.
    mat.node_tree.nodes.clear()
    fixed = Path(tmp) / 'fixed.blend'
    bundle = Path(tmp) / 'bundle.aha'
    bpy.data.libraries.write(str(fixed), {ctx.scene})
    build(fixed, bundle)
    report = preflight(ctx, str(bundle))
    assert report['mesh_count']==2 and report['source_mesh']=='Part A'
    wm.csl_source_object = 'Part A'
    assert preflight(ctx, str(source))['source_mesh'] == 'Part A'
    build(source, preset, 'Part A', include_rig=False)
    assert transfer(ctx, str(source), clean_suffix=False)
    assert obj.data.materials[0].name.startswith('A.')
    wm.csl_render_source = str(preset)
    assert not wm.csl_source_object
    ctx.view_layer.objects.active = other
    other.select_set(True)
    assert transfer(ctx, str(preset), clean_suffix=False)
    assert other.data.materials[0].name.startswith('A.')
addon.unregister()
print('PASS ambiguity, explicit selection, dependency isolation, compact roundtrip')
