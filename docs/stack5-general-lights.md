# 通用灯光接口 · 参考与设计

| 参考 | V2R 采用的约定 |
| --- | --- |
| glTF `KHR_lights_punctual` | 点灯、聚光灯、方向光共用位置、方向、线性 RGB 和强度。点灯与聚光灯用坎德拉，方向光用勒克斯。聚光灯有内外锥角，局部光可限定有效距离。 [Khronos 规范](https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Khronos/KHR_lights_punctual/README.md) |
| Filament | 灯跟随场景实体，能单独设置强度和阴影。环境光单独维护亮度与旋转。 [LightManager](https://github.com/google/filament/blob/main/filament/include/filament/LightManager.h) · [IndirectLight](https://github.com/google/filament/blob/main/filament/include/filament/IndirectLight.h) |
| Unreal、Unity HDRP | 有面积的发光体用米表示尺寸。矩形灯用发光面的亮度，单位为坎德拉每平方米。导入材质原有的发光强度可单独乘以无量纲系数。 [Unreal 灯光单位](https://dev.epicgames.com/documentation/unreal-engine/using-physical-lighting-units-in-unreal-engine) · [Unity HDRP 灯光单位](https://github.com/Unity-Technologies/Graphics/blob/master/Packages/com.unity.render-pipelines.high-definition/Documentation~/Physical-Light-Units.md) |

**给模型的接口。** `list_lights` 返回解析灯、发光材质和环境光。导入灯和材质沿用导入顺序分配稳定 ID，新灯由程序显式命名。使用 `add_light`、`set_light`、`remove_light` 和 `enable_light` 修改，操作按原顺序存入程序。灯的字段包括名称、类型、位置和方向、颜色或色温、强度和单位、有效距离、锥角、尺寸、阴影开关和启用状态。环境光可改强度及旋转。发光材质沿用导入的纹理，可启停或设置强度倍率。

**渲染接线。** 驱动和渲染程序提交同一组灯光操作。场景灯列表负责表面直射、阴影和烟火受光。矩形灯复用逐像素固定抖动采样。环境光旋转与增益进入环境采样，发光材质变化进入材质数据和发光几何采样。接触暗影描述几何遮挡，合成时作用于环境贡献。保留冻结题目已有的闪电接口，新灯光题使用场景灯工具。

**验收。** 用两到三个开发用高质量场景检查关灯、移动、聚光扇形、日光方向、窗形软影、材质发光与环境旋转。用路径追踪或 Blender 对照，记录照度、软影局部误差与重复回放哈希。联合认证用相同程序检查表面与烟雾。模型工具的字段名和布尔值随 C 的接口图一起审核。
