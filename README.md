# Cherry-Shader-Loader

一款用于一键套用 Blender 渲染预设的插件，仅适配玄厘制作的渲染预设。

将预设中的材质、几何节点、灯光、世界环境、色彩管理和合成效果应用到对应角色。保留目标工程的骨架、动作、形态键、相机、画幅与输出路径。

## 安装

需要 Blender 5.3.0 或更高版本，渲染引擎为 EEVEE。当前版本在 Blender 5.3.1 上测试。

1. 在本仓库的 **Releases** 中下载 `cherry_shader_loader-0.2.0.zip`，无需解压。GitHub 自动生成的 Source code 压缩包仅供开发。
2. 在 Blender 打开「编辑 → 偏好设置 → 获取扩展」，点击右上角菜单，选择「从磁盘安装」。
3. 选择下载的 ZIP 并启用 Cherry-Shader-Loader。若已安装旧版「角色渲染移植」，建议先停用旧版。
4. 在 3D 视图按 **N**，打开 **Cherry Shader** 侧栏。

## 套用预设

1. 打开目标角色的工程副本。在物体模式下选中角色主体网格。
2. 在「套用渲染」中选择玄厘发布的 `.aha` 或 `.blend` 预设。只加载可信来源的文件。
3. 点击「检查匹配」，核对网格、材质槽和缺少的配件。
4. 点击「移植渲染」，在渲染视图或相机渲染中确认效果后另存工程。可以按 **Ctrl + Z** 撤销。

### 匹配与限制

- 默认严格校验。通用预设会检查顶点、面序、UV、法线和材质分区等数据。
- **强行套用会改写材质槽、面分区和渲染属性。** 仅在确认角色版本对应、预设说明允许时使用。缺少空间映射数据的发布版预设尤其依赖原面序。
- 多网格预设可以同时匹配同骨架下的主体和配件。目标缺少独立配件时，不会自动生成几何。
- 灯光、世界环境和合成设置影响整个场景。已有灯光仍会参与渲染。需要预览合成效果时，请开启视图合成器。
- 默认清理新增材质的编号后缀。已有同名材质可能被改名为「.旧」，可在面板中关闭此功能。

## 从源码构建

在仓库根目录执行以下命令。请确保 Blender 可通过命令行启动。

```sh
blender --command extension build --source-dir cherry_shader_loader --output-dir .
blender --command extension validate cherry_shader_loader-0.2.0.zip
```

在独立后台进程中运行测试。测试会创建临时场景，无需角色模型。

```sh
blender -b --factory-startup -Y --python-exit-code 1 -P tests/nodes.py
blender -b --factory-startup -Y --python-exit-code 1 -P tests/multimesh.py
```

## 许可

插件源码采用 [GPL-3.0-or-later](cherry_shader_loader/LICENSE)。本仓库不包含角色模型、贴图或预设。另行发布的资源请遵守各自的使用说明。
