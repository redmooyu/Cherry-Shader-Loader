# SPDX-License-Identifier: GPL-3.0-or-later
"""同拓扑网格的校验与面、面角数据迁移。"""
import hashlib
import re

import bpy
import numpy as np


# 从 数据/达妮卡网格.npz 记录输入基线，不在安装包中分发模型数据。
DANICA_LOOPS = "56ed4a194a4f7feaaecfdf16da3f38f3864a16518360cbf9c6559235f4191692"
DANICA_FACES = "4f98e7ee9fa254339bab82315704757adcf4d33c250d646020e2d1cc8d8ed59f"
DANICA_UV = "23eb891e2bad67b27f694eb91be4d93e8fdf6e3a1bdbab0e3971c07cac768f4d"
BACKUP = "MMD原始UV"
FIELDS = ("GI_VertexColor", "GI_LineWidth", "GI_OutlineID", "GI_Dress", "GI_Crown")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(items, field, size=1, dtype=np.int32):
    values = np.empty(len(items) * size, dtype)
    items.foreach_get(field, values)
    return values


def uv(mesh, name):
    return read(mesh.uv_layers[name].uv, "vector", 2, np.float32)


def signature(values):
    return hashlib.sha256(values).hexdigest()


def slot_key(name):
    return re.sub(r"\.\d{3,}$", "", name.rsplit("·", 1)[-1])


def counts(mesh):
    return len(mesh.vertices), len(mesh.polygons), len(mesh.loops)


def check_slots(src, dst):
    a, b = src.data, dst.data
    require(len(a.materials) == len(b.materials) > 0, "材质槽数量不同")
    for n, (left, right) in enumerate(zip(src.material_slots, dst.material_slots)):
        require(left.material and right.material and left.link == right.link == 'DATA',
                f"第 {n} 号材质槽为空或绑定到物体")
        require(slot_key(left.name) == slot_key(right.name),
                f"第 {n} 号槽不匹配，来源为 {left.name}，目标为 {right.name}")


def verify_mesh(src, dst):
    a, b = src.data, dst.data
    require(counts(a) == counts(b), "顶点、面或面角数量不一致")
    check_slots(src, dst)
    loops = read(a.loops, "vertex_index")
    require(np.array_equal(loops, read(b.loops, "vertex_index")), "面角顶点顺序不同")
    require(np.array_equal(read(a.polygons, "loop_start"), read(b.polygons, "loop_start")),
            "面起始索引不同")
    require(np.array_equal(read(a.vertices, "co", 3, np.float32),
                           read(b.vertices, "co", 3, np.float32)), "基础顶点坐标或顺序不同")
    require("UVMap" in a.uv_layers and "UVMap" in b.uv_layers, "缺少 UVMap")
    original = uv(a, BACKUP if BACKUP in a.uv_layers else "UVMap")
    current = uv(b, "UVMap")
    require(np.array_equal(original, current), "目标 UVMap 与原始 UV 不符")
    if BACKUP in b.uv_layers:
        require(np.array_equal(current, uv(b, BACKUP)), "已存在不同的 MMD原始UV，停止以免覆盖")
    for layer in a.uv_layers:
        if layer.name not in (BACKUP, "UVMap"):
            require(layer.name in b.uv_layers and np.array_equal(uv(a, layer.name), uv(b, layer.name)),
                    f"辅助 UV 不一致：{layer.name}")
    faces = read(b.polygons, "material_index")
    if signature(loops) == DANICA_LOOPS:
        require(signature(faces) == DANICA_FACES, "目标面材质分区偏离达妮卡输入基线")
        require(signature(current) == DANICA_UV, "目标 UV 偏离达妮卡输入基线")
        require({"GI_VertexColor", "GI_LineWidth", "GI_OutlineID", "GI_Dress", "GI_Crown"}
                <= set(a.attributes.keys()), "来源缺少达妮卡渲染属性")
    else:
        require(np.array_equal(faces, read(a.polygons, "material_index")), "未知模型的面材质分区不同")
    require(np.array_equal(read(a.corner_normals, "vector", 3, np.float32),
                           read(b.corner_normals, "vector", 3, np.float32)), "面角法线不一致")
    for attr in a.attributes:
        if attr.name in FIELDS:
            require(attr.data_type in {'FLOAT_COLOR', 'FLOAT'}, "不支持的属性类型 " + attr.name)
            require(attr.name not in b.attributes, "已有同名渲染属性 " + attr.name)
    return current, faces


def rollback_mesh(mesh, old_uv, faces, materials, active, render, created):
    for name in reversed(created):
        if name in mesh.uv_layers:
            mesh.uv_layers.remove(mesh.uv_layers[name])
        elif name in mesh.attributes:
            mesh.attributes.remove(mesh.attributes[name])
    for i, material in enumerate(materials):
        mesh.materials[i] = material
    mesh.uv_layers["UVMap"].uv.foreach_set("vector", old_uv)
    mesh.uv_layers.active = mesh.uv_layers[active]
    mesh.uv_layers[render].active_render = True
    mesh.polygons.foreach_set("material_index", faces)
    mesh.update()


def shared(mesh):
    # MMD 根空物体也可能通过自定义属性引用网格。仅真正的网格实例需要隔离。
    return mesh.users > 1 and sum(1 for o in bpy.data.objects if o.data == mesh) > 1


def transfer_mesh(src, dst, baseline, undo):
    a, b = src.data, dst.data
    old_uv, faces = baseline
    created = []
    if shared(b):
        undo.callback(setattr, dst, "data", b)
        b = dst.data = b.copy()
    else:
        undo.callback(rollback_mesh, b, old_uv, faces, list(b.materials), b.uv_layers.active.name,
                      next(u.name for u in b.uv_layers if u.active_render), created)
    if BACKUP not in b.uv_layers:
        layer = b.uv_layers.new(name=BACKUP, do_init=False)
        require(layer is not None, "无法新建原始 UV 备份")
        created.append(layer.name)
        require(layer.name == BACKUP, "UV 备份名称冲突")
        layer.uv.foreach_set("vector", old_uv)
    for i, material in enumerate(a.materials):
        b.materials[i] = material
    if 'csl_schema' in a:
        from .compact import apply_patch_data
        apply_patch_data(a, b, old_uv, created)
        b.update()
        return
    b.polygons.foreach_set("material_index", read(a.polygons, "material_index"))
    b.uv_layers["UVMap"].uv.foreach_set("vector", uv(a, "UVMap"))
    b.uv_layers.active = b.uv_layers[a.uv_layers.active.name]
    b.uv_layers[next(u.name for u in a.uv_layers if u.active_render)].active_render = True
    for attr in a.attributes:
        if attr.name not in FIELDS:
            continue
        field, size = ("color", 4) if attr.data_type == 'FLOAT_COLOR' else ("value", 1)
        new = b.attributes.new(attr.name, attr.data_type, attr.domain)
        created.append(new.name)
        require(new.name == attr.name, "属性名称冲突 " + attr.name)
        new.data.foreach_set(field, read(attr.data, field, size, np.float32))
    b.update()
