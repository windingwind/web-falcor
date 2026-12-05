# 物理题编写交接

题目用可多选的 `物理` 标签。场景尺度和光照按现行题目规则标注。以下例子是自建庭院里的 DEV 草稿，可用于联调。庭院底图来自训练侧项目自建快照。

## 一道题要固定什么

- 固定场景文件及其 SHA-256、渲染图和物理图、每秒帧数、采样帧、相机、初态、随机种子和按提交顺序排列的动作。时间和空间统一用秒和米。用 `physicsStep` 将题目的帧显式对到固定物理步。
- 用 `beginSeq(renderGraph, { width, height, fps, physics: { graph, bindings } })` 开始。物理图声明类型、输入、输出和缓冲区。用 `bindings` 把物理缓冲区接到场景中的网格。它的 `mesh` 是导入后的三角网格实例编号，`stride` 和 `previous` 以 32 位浮点数为单位。网格绑定示例见各庭院脚本。
- 用 `stepSeq({ time, physicsStep, camera, cut, state, physicsReadback, readback })` 采样。`state` 给出求解器的简明状态，`physicsReadback` 取原始状态字节，`readback` 取画面或渲染通道。当前步和上一物理步的位置可以用来判断轨迹；切镜需要传 `cut: true`。
- 初始值写在通道的 `params`。开始后用 `physicsAction(passId, step, action)` 在该步积分前应用动作。同一步按提交顺序执行。修改已经经过的时刻后，下次采样会从初态重新计算。D35 的粒子挡板使用 `movePhysicsBaffle(passId, step, center)`。
- 要写代码的题用驱动的 `/pass` 提交 TypeScript 和 Slang。新通道在反射接口里声明布局、大小和绑定，自己实现绝对步采样和重置，需要接收动作时实现 `schedulePhysicsAction`。可从 [physics-code-edit.mjs](v2r/examples/physics-code-edit.mjs) 的两个小改动出发。
- 先用 `checkPhysics(graph, { finalStep, fps, actions })` 检查通道能否编译、输出大小、资源预算和回放。它比对逐步运行、跳过中间帧和倒回重放得到的原始字节。带画面的题另外在评分卡上核对镜头切换前后的物理状态、同机位画面和所需渲染通道。开发阶段建议同时保存原始字节摘要和物理指标，正式目标按项目的评分设备、跨机抽查及冷启动规则验收。

## DEV 题目草稿

| 草稿 | 给模型的任务 | 对照与核对 |
| --- | --- | --- |
| 庭院布幔 | 第 13 帧只松开右上角，并把风改向水池。`Cloth` 用动作 `{kind:"pins",mask:1}` 和 `{kind:"wind",acceleration:[0.1,0,4.4]}`。 | 对照组两边固定。第 46 帧读 `Cloth.vertices`。右角应下降，左角应保持固定，同机位看布和影子的变化。 |
| 球撞箱堆 | 第 11 帧给蓝球一次朝箱堆方向的冲量。`Bodies` 用 `{kind:"impulse",body:0,momentum:[19,0,0]}`。 | 对照组的球静止。第 47 帧读 `Bodies.bodies`，核对底箱位移和顶箱下降。 |
| 打开水闸 | 第 9 帧开闸，并保留可计算的水面。`Water` 用 `{kind:"gate"}`，把 `Water.particles` 连到 `Surface.particles`。 | 关闸对照组没有粒子越线。第 38 帧统计越线粒子数，检查 `Surface.vertices` 的有效三角面，并保留同机位画面。 |

运行及字段布局见 [GPU 物理说明](docs/gpu-physics.md)。庭院来源在 NAS 的 `/data/nas/ac146902/v2r/scenes/2026-11-25_physics-world/batch-02/physics_plaza_fountain/frames/0016.glb`。三个 DEV 样例分别由 `v2r/examples/xpbd-cloth.mjs`、`rigid-bodies.mjs` 和 `sph-liquid.mjs` 生成。

## 旋转与光追接入

刚体题可用 `RigidBodies` 的 `rotation: true`。初始朝向用四个数 `[x,y,z,w]` 表示，初始角速度用 `angularVelocity`，单位为弧度每秒。想从物体一侧推时，在冲量动作加 `arm`，表示施力点相对质心的偏移，单位为米。网格用 `stride: 24, previous: 4, body: i, orientation: [12,16]` 绑定。庭院样例 `v2r/examples/rigid-rotation.mjs` 给出转倒和滚动的画面与状态读回。

固定三角网格会默认由显卡更新光追索引。已有动画或曲线的场景可沿用自动选择，或显式传 `physics.bvh: "cpu"`。一道题的两次复核需使用相同模式。

液面题要固定网格尺寸。`sph-liquid.mjs` 默认使用 36×12×15 的平滑网格与整数压力求解。液面网格和粒子状态可以分别读回。

## HQ 场景的物理 DEV 模板

这一批只用 v2r-v2items 确认的三个场景。G02 是 Bistro Interior，D03 是 CARLA Town03，I10 是 ReplicaCAD 公寓。每个模板都记录 `split: "dev"`、`physical` 标签、原场景组和 `v1Exposure`。场景组随登记保留。尺度按题目的最终机位测量，灯光按该题使用的灯光判断。

| 模板 | 场景 | 给模型的任务 | 复核指标 |
| --- | --- | --- | --- |
| `bistro-curtain` | G02 | 第 13 步松开布帘右角，再给布帘吹风。 | 右角下降，左角固定。 |
| `bistro-bottles` | G02 | 第 10 步从瓶颈侧面推绿瓶。 | 绿瓶倾倒。 |
| `bistro-chair` | G02 | 改椅子的初始速度，让椅子朝过道滑动。 | 椅子沿过道移开。 |
| `replica-cups` | I10 | 给珊瑚色杯子一次推力，带动蓝绿色杯子。 | 第二只杯子因接触移位。 |
| `replica-carton` | I10 | 从箱体靠上的位置推纸箱。 | 纸箱越过台沿并下降。 |
| `replica-sink` | I10 | 第 7 步提隔板，第 13 步提高水的黏度。 | 水跨过隔板，并有水面数据可读。 |
| `town-spring` | D03 | 新增 TypeScript 和 Slang 计算阶段，让缓冲板受力后压缩并回弹。 | 第 21 步压缩，第 36 步回弹。 |

使用本地 `feat/gpu-physics` 上的 [模板入口](v2r/examples/physics-dev/run.mjs)。在 web-falcor 根目录启动驱动，再用对应的 NAS 原场景重跑。

```sh
node v2r/driver.mjs --api-port 8765
V2R_PHYSICS_BVH=gpu node v2r/examples/physics-dev/run.mjs replica-sink /path/to/dev-output /path/to/I10/scene.glb
```

[原场景清单](v2r/examples/physics-dev/scenes.json) 给出批次、相对路径、SHA-256、许可和署名。入口检查源文件散列，再生成临时的合成场景。生成的 `template.json` 固定合成场景散列、相机、帧、灯光、对照和目标阶段、动作顺序及网格绑定。输出 `result.json` 记录原始数据散列和物理指标。新增阶段的 [TypeScript](v2r/examples/physics-dev/DevSpringBuffer.ts) 声明缓冲区， [Slang](v2r/examples/physics-dev/DevSpringBuffer.cs.slang) 计算弹簧。入口用 `/pass` 加载，再用 `checkPhysics` 检查编译、缓冲区预算和回放。

纸箱台面与水槽边壁用简化的碰撞形状。街边缓冲板沿一条轴移动，接触时间由题目设定。交接包提供 DEV 模板、同帧对照和评分卡回放记录，正式 E 收录时由题目构建器测尺度、可见性、起始分和难度。

七份模板的台账和对照图放在 NAS 的 `/data/nas/ac146902/v2r/runs/2026-11-25_a6000_physics-dev-templates/`。从 `index.json` 进入每份模板。编写器用 `control` 作为起始状态，用 `target` 和 `actions` 复现作者结果。街边题的起始状态用普通静止刚体，目标改接新增弹簧阶段。

### DEV 兼容 harness 导出

`v2r-physics-dev-template/1` 的新增字段可以和旧字段一同读取。顶层 `renderGraph` 是传给 `beginSeq` 的显示图。每一侧分别取 `control` 或 `target` 完整对象作为 `physics`，含 `graph`、`bindings` 以及显式的 `bvh: "gpu" | "cpu"`。模板入口默认选 `gpu`，也可用 `V2R_PHYSICS_BVH=cpu` 复跑后导出 CPU 版。

两侧使用同一份有序的 `sequence.samples`，每项直接传给 `stepSeq`。同一 `physicsStep` 可以出现多次，也可在同一步换机位。回退会让步号变小，所以不要按步号排序或去重。计划先采样主机位的相邻两步，保留一次 `cut: false` 的运动读回。随后以 `cut: true` 换机位和回退。空数组表示该采样无需读回。把顶层 `actions` 保持原顺序，仅提交到目标侧的 `physicsAction(pass, step, action)`。对照侧采用 `control` 里的初值。

自定义阶段保留 `customPass.ts`、`customPass.slang` 两个相对文件名，增加 `name` 和源码原始字节的 `tsSha256`、`slangSha256`。两个源文件和 `template.json` 同目录。校验摘要后，`/pass` 接收 `{ name, ts, slang }`，其中后两项是 UTF-8 源码文本。弹簧阶段的注册名是 `DevSpringBuffer`，文件名是 `DevSpringBuffer.ts` 与 `DevSpringBuffer.cs.slang`。载入源场景时按 `source.sha256` 查原文件。网格绑定使用合成后场景里的索引，所以需要按 `compositionSha256` 核对合成的 `scene.glb`。

显示图的读回名为 `Display.dst`、`G.mvec`、`Ray.posW`。物理读回名取对应物理图的 `outputs`。驱动限制物理图最多 16 个阶段、32 条边、8 个输出和 16 MiB 原始缓冲区。网格绑定最多 32 个、合计 100,000 个顶点。相机和采样接口以驱动代码为准。

## stack/5 新物理能力的 DEV 参考

这些参考在本地物理分支可运行。以下新增求解器通过显式参数选择，已有的七份模板继续按原参数重放。计分要等联合版本核验，再按独立的物理行登记。

- 凸包。给 `RigidBodies` 传 `rotation: true, contactManifold: true, solver: "xpbd"`。刚体声明 `shape: "hull"`，`hull` 内为 4–24 个局部顶点与 4–44 个闭合三角面。求解器以体积质心为旋转轴，显示网格的原点需与之相同。读 `Bodies.bodies` 的原旋转布局。[斜坡参考](v2r/examples/physics-reference/rigid-convex-ramp.mjs)。
- 高速小球。相同求解模式下，`staticTriangles` 接受最多 512 个静止世界空间三角面。运动球会查询它在一个子步内走过的路径；球的位置和反弹速度从同一刚体状态读取。[台面薄板参考](v2r/examples/physics-reference/rigid-static-mesh.mjs)。
- 三维软体。`XPBDSoftBody` 接受以米为单位的四面体网格、材料密度、刚度、阻尼与平地高度。按时刻执行 `{kind: "platen", height: 1.03}` 移动压板。原始 `vertices` 每顶点 12 个 float32，依次为当前坐标、上一坐标、速度，各带一项对齐；`platen` 返回当前和上一平面高度对应的变换位置，8 个 float32。可量压缩厚度、释放后回弹和球形软体自由落体。当前碰撞限定为平地和按时刻移动的平面压板。[压板参考](v2r/examples/physics-reference/soft-body-platen.mjs)。
