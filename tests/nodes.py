# SPDX-License-Identifier: GPL-3.0-or-later
"""在 Blender 独立后台进程中生成最小测试场景，检查任意名称的节点、接口及属性。"""
from pathlib import Path
from tempfile import TemporaryDirectory
import sys

import addon_utils
import bpy
import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
assert addon_utils.enable('cherry_shader_loader', default_set=False)
import cherry_shader_loader as ext
from cherry_shader_loader.mesh import read
from cherry_shader_loader.portable import attributes, values
from cherry_shader_loader.compact import build

B, C = bpy.data, bpy.context


def test(folder):
    target, src, preset = [folder / name for name in ('base.blend', 'source.blend', 'unseen.aha')]
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2)
    obj = C.object
    obj.name = 'Test Target'
    m = obj.data
    m.materials.append(B.materials.new('原始材质'))
    bpy.ops.object.armature_add()
    rig = C.object
    rig.data.bones[0].name = 'NewHead'
    obj.modifiers.new('绑定', 'ARMATURE').object = rig
    obj.select_set(True)
    C.view_layer.objects.active = obj
    bpy.ops.wm.save_as_mainfile(filepath=str(target))
    m.materials[0] = B.materials.new('New Toon')
    m.materials[0].use_nodes = True
    shader = m.materials[0].node_tree
    attr = shader.nodes.new('ShaderNodeAttribute')
    attr.attribute_name = '自定义颜色'
    bsdf = next(n for n in shader.nodes if n.type=='BSDF_PRINCIPLED')
    shader.links.new(attr.outputs[0], bsdf.inputs[0])
    for name, kind, domain, prop, width, dtype in [
        ('自定义颜色','FLOAT_COLOR','CORNER','color',4,np.float32),
        ('自定义切线','FLOAT_VECTOR','POINT','vector',3,np.float32),
        ('mask','FLOAT','EDGE','value',1,np.float32),
        ('zone','INT','FACE','value',1,np.int32),
        ('toggle','BOOLEAN','FACE','value',1,np.bool_),
        ('tint','BYTE_COLOR','POINT','color_srgb',4,np.float32),
    ]:
        attribute = m.attributes.new(name,kind,domain)
        array = (np.arange(width*len(attribute.data))%5)
        if dtype==np.float32:
            array=array/4
        attribute.data.foreach_set(prop,array.astype(dtype))
    expected = {a.name:values(a) for a in attributes(m)}
    group=B.node_groups.new('未预设的节点组','GeometryNodeTree')
    socket=group.interface.new_socket
    socket(name='Geometry',in_out='INPUT',socket_type='NodeSocketGeometry')
    socket(name='Geometry',in_out='OUTPUT',socket_type='NodeSocketGeometry')
    port=socket(name='我的偏移',in_out='INPUT',socket_type='NodeSocketVector')
    output=socket(name='颜色系数',in_out='OUTPUT',socket_type='NodeSocketFloat')
    inp=group.nodes.new('NodeGroupInput')
    dest=group.nodes.new('NodeGroupOutput')
    trans=group.nodes.new('GeometryNodeTransform')
    group.links.new(inp.outputs[0],trans.inputs[0])
    group.links.new(inp.outputs[1],trans.inputs[1])
    group.links.new(trans.outputs[0],dest.inputs[0])
    mod=obj.modifiers.new('新建位移效果','NODES')
    mod.node_group=group
    key=port.identifier
    attr_key=output.identifier
    getattr(mod.properties.inputs,key).value=(0.25,0.75,1.5)
    out=getattr(mod.properties.outputs,attr_key)
    print('out',list(out.bl_rna.properties.keys()))
    out.attribute_name='my_output'
    C.view_layer.update()
    reference=read(obj.evaluated_get(C.evaluated_depsgraph_get()).data.vertices,'co',3,np.float32)
    bpy.ops.wm.save_as_mainfile(filepath=str(src))
    for path in (src,preset):
        bpy.ops.wm.open_mainfile(filepath=str(target),load_ui=False,use_scripts=False)
        obj=B.objects['Test Target']
        obj.select_set(True)
        C.view_layer.objects.active=obj
        if path==preset:
            build(src,preset)
        C.window_manager.csl_render_source=str(path)
        before=set(B.user_map())
        assert bpy.ops.csl.check_source()=={'FINISHED'}
        assert before==set(B.user_map())
        assert bpy.ops.csl.transfer_render()=={'FINISHED'}
        assert all(np.array_equal(values(obj.data.attributes[k]),v) for k,v in expected.items())
        assert np.array_equal(read(obj.evaluated_get(C.evaluated_depsgraph_get()).data.vertices,'co',3,np.float32),reference)
        assert getattr(obj.modifiers[-1].properties.outputs,attr_key).attribute_name=='my_output'
        assert obj[ext.MARK]['mode']=='通用同拓扑'
        print('PASS',path.name,list(expected))


with TemporaryDirectory() as tmp:
    test(Path(tmp))
addon_utils.disable('cherry_shader_loader',default_set=False)
