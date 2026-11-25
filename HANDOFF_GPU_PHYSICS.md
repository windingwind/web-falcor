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

液面题可选择 24×10×11 的细档。`sph-liquid.mjs` 使用环境变量 `V2R_LIQUID_FINE=1`。默认仍是 18×8×9。评分配置需锁定网格尺寸，粗细两档可以复用同一份粒子对照。
