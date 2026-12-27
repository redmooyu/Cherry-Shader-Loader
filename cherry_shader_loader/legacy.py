# SPDX-License-Identifier: GPL-3.0-or-later
"""读取旧原神插件生成的 fix46 点云预设，无需旧插件或原成品。"""
from collections import defaultdict

import numpy as np

from .mesh import read, require, shared, signature, uv

# 由 fix46 PMX 导入结果和旧成品交叉验证。点云本身不提供面序和 UV。
FINGERPRINTS = {
    "面角顺序": "a2584659ad528e132765472e061071f0b822aeb8680a02d66a842fb8acc55e38",
    "面材质索引": "53efffe295b4d269c25579fa6c7e9fec284a61940c13de5c843585b8b4d484d5",
    "UVMap": "ef09c0b7260c79c188d651115212005d5c72d58028c4d9c9de8d9356fe2a7ebe",
    "UV1": "4830828920a94aa701396943876110954f3f2980209e0d9166bdf7710bf2475c",
}
GROUPS = ("Outline输出", "Outline权重")


def verify_preset(src, obj, compact=False):
    a, b = src.data, obj.data
    require(len(b.vertices) == 46735 and len(b.polygons) == 76634,
            "此点云预设仅适用于 fix46 对应网格（46,735 顶点、76,634 面）")
    require(compact or np.array_equal(read(a.vertices, 'co', 3, np.float32),
                           read(b.vertices, 'co', 3, np.float32)),
            "与旧预设的基础坐标或顶点顺序不同，请检查 PMX 比例和合并顶点选项")
    require(len(b.materials) == 35 and len(a.materials) == 46,
            "fix46 需要 35 个基础材质槽及 V6 的 46 个预设槽")
    # V6 的 35 号槽为空，随后十个描边槽的下标必须保持原样。
    require(all(slot.link == 'DATA' and (slot.material is None) == (i == 35)
                for o in (src, obj) for i, slot in enumerate(o.material_slots)),
            "材质绑定或 V6 的空槽位置不符合预期")
    faces = read(b.polygons, 'material_index')
    counts = np.bincount(faces, minlength=len(b.materials))
    for i, n in enumerate(counts):
        require(a['gra_slot_faces'].get(str(i)) == int(n), f"第 {i} 号槽面数与 V6 不符")
    for key, values in (("面角顺序", read(b.loops, 'vertex_index')), ("面材质索引", faces)):
        require(signature(values) == FINGERPRINTS[key], "fix46 " + key + "不一致")
    for name in ("UVMap", "UV1"):
        require(name in b.uv_layers and signature(uv(b, name)) == FINGERPRINTS[name],
                "fix46 " + name + " 不一致")
    require(b.has_custom_normals, "目标缺少 PMX 自定义法线，请保留导入时的法线")
    attr = a.attributes.get('OutlineN')
    require(compact or (attr and attr.domain == 'POINT' and attr.data_type == 'FLOAT_VECTOR'),
            "旧预设没有顶点描边法线 OutlineN，请使用 V6")
    require("OutlineN" not in b.attributes, "目标已有 OutlineN，请选用未套用的 fix46")
    for name in GROUPS:
        require((compact or name in src.vertex_groups) and name not in obj.vertex_groups,
                "源顶点组缺失或目标已有同名组 " + name)
    require([m.type for m in src.modifiers] == ['SOLIDIFY', 'NODES'], "旧预设的描边修改器不完整")
    if compact:
        require(all(len(a[k]) == 4 * len(b.vertices) for k in GROUPS)
                and len(a['OutlineN']) == 12 * len(b.vertices), "V6 描边数据长度不符")
        return np.frombuffer(a['OutlineN'], np.float32).copy()
    return read(attr.data, 'vector', 3, np.float32)


def restore_slots(mesh, materials):
    while len(mesh.materials) > len(materials):
        mesh.materials.pop(index=len(mesh.materials) - 1)
    for i, material in enumerate(materials):
        mesh.materials[i] = material


def apply_preset(src, obj, normals, undo):
    mesh = obj.data
    if shared(mesh):
        undo.callback(setattr, obj, "data", mesh)
        mesh = obj.data = mesh.copy()
    undo.callback(restore_slots, mesh, list(mesh.materials))
    for i, material in enumerate(src.data.materials):
        if i < len(mesh.materials):
            mesh.materials[i] = material
        else:
            mesh.materials.append(material)
    attr = mesh.attributes.new("OutlineN", 'FLOAT_VECTOR', 'POINT')
    undo.callback(mesh.attributes.remove, attr)
    attr.data.foreach_set("vector", normals)
    active = obj.vertex_groups.active_index
    undo.callback(setattr, obj.vertex_groups, 'active_index', active)
    for name in GROUPS:
        group = obj.vertex_groups.new(name=name)
        undo.callback(obj.vertex_groups.remove, group)
        if 'csl_schema' in src.data:
            values = np.frombuffer(src.data[name], np.float32)
            order = np.argsort(values)
            order = order[values[order] >= 0]
            if len(order):
                for part in np.split(order, np.flatnonzero(np.diff(values[order])) + 1):
                    group.add(part.tolist(), float(values[part[0]]), 'REPLACE')
            continue
        idx = src.vertex_groups[name].index
        weights = defaultdict(list)
        for v in src.data.vertices:
            for g in v.groups:
                if g.group == idx:
                    weights[g.weight].append(v.index)
        for weight, indices in weights.items():
            group.add(indices, weight, 'REPLACE')
    obj.vertex_groups.active_index = active
    mesh.update()
