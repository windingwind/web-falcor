# Stack/5 通用灯光协议

本文件定义 renderer 与 Harness 的共同接口。

## 程序与模型工具

Harness 保存的 `final_program.json` 形如 `{ "ir": {...}, "code": ... }`。灯光实际落在 **`ir.lighting`**，与 `ir.passes`、`ir.edges`、`ir.outputs` 并列。传给 `run` 和 `beginSeq` 的第一个参数都是该 `ir`。Harness 按顺序保存编辑，并随每轮记录完整程序快照及其哈希。

| 模型工具 | 持久程序记录 | 成功响应 |
| --- | --- | --- |
| `list_lights()` | 无写入。Harness 把当前程序的编辑交给 `listLights`。 | `{ "lights": [...] }` |
| `add_light(light)` | `{ "op": "add_light", "light": {"id": "user:window", ...} }` | `{ "light": {...} }`，含模型提供的 ID |
| `set_light(light_id, patch)` | `{ "op": "set_light", "light_id": light_id, "patch": {...} }` | `{ "light": {...} }` |
| `remove_light(light_id)` | `{ "op": "remove_light", "light_id": light_id }` | `{ "id": light_id, "removed": true }` |
| `enable_light(light_id, enabled)` | `{ "op": "enable_light", "light_id": light_id, "enabled": enabled }` | `{ "light": {...} }` |

`add_light` 的 `light` 由模型填写 `id`、类型和参数。Harness 用只读 RPC 校验追加后的程序，成功后才保存编辑。新增、设置和启停的成功响应取自求值后的列表。公开的 `list_lights()` 无参，超过反馈上限时由 Harness 使用现有的按编号读取全文机制。

## 稳定 ID

| ID | 分配和生命周期 |
| --- | --- |
| `scene:<index>` | 导入解析灯。renderer 在场景加载后按导入顺序、从 0 分配。改名、移动、启停和移除其它灯都保留该 ID。 |
| `user:<name>` | 模型显式选择，如 `user:window`。后缀匹配 `[A-Za-z0-9._-]{1,64}`。同一编辑历史中唯一，删除后也不复用。 |
| `emissive:<materialIndex>` | 导入的发光材质，renderer 使用零起始材质索引。对应 `SensorAOV.materialId` 等于索引加一。禁用后仍可列出。 |
| `env:world` | 单例环境光。renderer 始终返回此条目。无环境来源时返回 `present: false`、`enabled: false`。 |

ID 作用域为同一资产版本和导入配置。渲染过程中使用解析灯 ID 映射到底层光源。名称可以重名。移除解析灯后，它不再出现在列表中。发光材质和环境光通过保留 ID 设置或启停。`add_light` 和 `remove_light` 用于解析灯。

## 字段和单位

| 类型 | 强度与单位 | 专用字段 |
| --- | --- | --- |
| `point` | `intensity`，`cd` | `position`、`range` |
| `spot` | `intensity`，`cd` | `position`、`direction`、`range`、`innerConeDeg`、`outerConeDeg` |
| `directional` / `sun` | `intensity`，`lx` | `direction`；`sun` 可设 `angularDiameterDeg`，默认 0.53 度 |
| `rectangle` | `intensity`，`cd/m2` | `position`、`direction`、`up`、`size: [width, height]`，使用全宽全高 |
| `disc` / `sphere` | `intensity`，`cd/m2` | `position`、`radius`；圆盘还用 `direction` 和 `up` |
| `emissive` | `intensity`，`multiplier` | 相对导入发光强度，默认 1。响应含只读 `materialIndex`，禁用后保留强度设置。 |
| `environment` | `intensity`，`multiplier` | 相对导入环境强度。可设置 `rotationDeg: [x, y, z]`，也可用线性 RGB `color` 指定纯色来源，再加 `groundColor` 变成上下两色半球（`color` 为地平线以上的天空，`groundColor` 为以下的地面），或用 `hdri` 换成预置 CC0 HDRI（`v2r/hdri-presets.ts` 列出 ID）。响应含只读 `present`。 |

- 共有响应字段为 `id`、`name`、`type`、`enabled`、`intensity` 和 `unit`。解析灯还返回 `castShadow` 和 `color`，可带 `colorTemperatureK`。新增时必填 `id`、`type`、`intensity`，以及下列各类型必填的几何字段。名称默认用 ID，颜色默认白色，启用和投影默认开启，`range` 默认 `null`。
- `direction` 是光线传播的世界方向，灯面朝此前方。非零方向归一化。圆盘和矩形的 `up` 不能与 `direction` 共线。使用世界坐标，不依赖相机或灯名。距离以场景单位表示，米制资产为米。角度为度，聚光灯用半角，范围为 `0 ≤ inner ≤ outer ≤ 90`。`range: null` 表示无距离截断。
- 颜色是有限的线性 RGB，范围 0–1。色温支持 1667–25000 K，驱动换算成线性 RGB。补丁中的 `colorTemperatureK` 替换先前颜色，补丁中的 `color` 清除先前色温；同一编辑同时指定两者返回错误。列表始终可以读取生效的 RGB，采用色温时附原始 K 值。导入灯没有色温标记时保留其原始光色。
- `intensity` 可为 0，尺寸和有限距离必须为正。解析灯禁用时保留设置。光源的 `castShadow` 控制其遮挡计算。接触暗影继续由几何决定。编辑环境强度或旋转会沿用原环境。无环境来源时，提供 `color` 即可建立纯色环境，再启用和调强度。`hdri` 与 `color` 互斥，后设的一个取代前者；两者都以 `intensity` 作为绝对倍数，不再乘导入环境强度。预置文件需暂存在 renderer 的 `v2r/hdri/` 下，renderer 首次使用时校验 SHA-256，缺文件或校验不符都是暂存错误，不是模型输入错误。不设 `hdri` 时路径与之前完全相同。`groundColor` 必须与 `color` 同时存在（可在之前的编辑里设 `color`），与 `hdri` 互斥，设 `hdri` 会清除它；两色半球随 `rotationDeg` 一起旋转。不设 `groundColor` 时纯色路径与之前完全相同。

必填几何字段：

| 新灯类型 | 新增和切换到该类型时需明确提供 |
| --- | --- |
| `point` | `position` |
| `spot` | `position`、`direction`、`innerConeDeg`、`outerConeDeg` |
| `directional`、`sun` | `direction` |
| `rectangle` | `position`、`direction`、`up`、`size` |
| `disc` | `position`、`direction`、`up`、`radius` |
| `sphere` | `position`、`radius` |

发光材质和环境光通过 `set_light` 或 `enable_light` 操作，没有新增必填字段。无来源的 `env:world` 需先用 `set_light` 提供 `color` 才能启用。

## 驱动请求、响应与错误

使用现有 `POST /call`。列表 RPC 是 **`listLights({ lighting })`**，成功时响应固定为 `out: { lights: [...] }`。可省略选项对象或传空数组来读导入场景。列表按导入顺序保留解析灯，按编辑顺序附加新增灯，随后按材质索引列发光材质，最后是环境光。已删除项省略，已禁用项保留。求值是只读操作，当前渲染进度与上一次光照结果都不参与。

请求示例：

```json
{
  "fn": "listLights",
  "args": [{
    "lighting": [
      {"op": "enable_light", "light_id": "scene:0", "enabled": false},
      {"op": "add_light", "light": {"id": "user:window", "type": "rectangle", "name": "Window", "position": [1, 2, 3], "direction": [0, -1, 0], "up": [0, 0, 1], "size": [1.8, 1.2], "intensity": 500}},
      {"op": "set_light", "light_id": "emissive:2", "patch": {"intensity": 0.5}},
      {"op": "set_light", "light_id": "env:world", "patch": {"intensity": 0.8, "rotationDeg": [0, 45, 0]}}
    ]
  }]
}
```

响应示例，场景恰有一盏导入灯和一个发光材质：

```json
{
  "out": {
    "lights": [
      {"id": "scene:0", "name": "Key", "type": "point", "enabled": false, "castShadow": true, "position": [1, 3, 4], "color": [1, 1, 1], "range": null, "intensity": 150, "unit": "cd"},
      {"id": "user:window", "name": "Window", "type": "rectangle", "enabled": true, "castShadow": true, "position": [1, 2, 3], "direction": [0, -1, 0], "up": [0, 0, 1], "size": [1.8, 1.2], "color": [1, 1, 1], "intensity": 500, "unit": "cd/m2"},
      {"id": "emissive:2", "name": "Screen", "type": "emissive", "enabled": true, "materialIndex": 2, "intensity": 0.5, "unit": "multiplier"},
      {"id": "env:world", "name": "Environment", "type": "environment", "present": true, "enabled": true, "intensity": 0.8, "unit": "multiplier", "rotationDeg": [0, 45, 0]}
    ]
  }
}
```

`patch` 仅修改提供的字段，向量或数组整项替换。空补丁返回拒绝，提供字段但值与当前一致则成功。`null` 只用于 `range`。改解析灯的 `type` 时保留共有字段，丢弃原类型的所有专用字段。即使某个几何字段也存在于原类型，同一补丁仍须明确提供表中新类型的所有必填几何字段。强度单位变化时，必须同时提供新单位下的 `intensity`。保留 ID 的类型固定。

未知或已删除 ID、重复添加、非法字段、缺少必填值、越界值以及无场景均为常规请求拒绝。依次验证完整编辑列表，失败时不保存任何一项，并以 HTTP 200 返回 `out: { ok: false, errors: [...] }`。错误字符串带零起始编辑序号和字段路径。该响应由 Harness 作为工具拒绝处理。超时、浏览器退出和设备初始化失败走驱动基础设施错误路径。如调用方传 `withScene: false`，仅接受空编辑。

```json
{
  "out": {
    "ok": false,
    "errors": ["lighting[1].light_id: unknown light user:missing"]
  }
}
```

## run、beginSeq 和回放边界

```json
{
  "fn": "run",
  "args": [
    {
      "passes": [{"id": "G", "type": "GBufferRaster"}],
      "edges": [],
      "outputs": ["G.posW"],
      "lighting": [{"op": "enable_light", "light_id": "scene:0", "enabled": false}]
    },
    {"width": 256, "height": 256, "frames": 1, "warmup": 0, "readback": ["G.posW"]}
  ]
}
```

- `beginSeq(graph, options)` 复用相同的顶层字段。两者先从 `loadScene` 基线求值并校验完整列表，再开始渲染。成功返回维持现有帧或序列响应。光照校验错误走同一 `out: { ok: false, errors: [...] }`，保留原序列与场景状态。
- `beginSeq` 成功后将灯光编辑固定为该序列的输入。`stepSeq`、切镜、跳步、回退只改变各自的帧状态。对未被编辑覆盖的动画字段，仍按场景加载时的动画约定采样。编辑覆盖的字段在该序列内保持给定值。
- 下一次 `run` 或 `beginSeq` 从原导入基线重新求值。置空或省略 `lighting` 都回到导入灯、原发光材质和原环境。同一图按相同输入重放应得到相同字节。单次渲染、序列结束或错误退出都不会把编辑写回基线。
- 旧图无该字段时沿用原先的加载和图内照明路径，包括旧图自身的 `SceneLighting` 和 `LightningLight`。冻结图和配套渲染 pin 继续按原版本使用。


## 接线与验收

模型保存并重放 `ir.lighting`。给光照图接入 `GBufferRaster.vbuffer` 和 `GBufferRaster.viewW`，由 `DeferredLighting` 读取场景灯。烟火在 `PlaceableVolume` 使用场景灯时也读同一列表。矩形灯采样、相机与原始通道见 [Renderer controls](stack5-renderer-controls.md)。Harness 启用前按 [Stack/5 认证](stack5-certification.md) 核对引擎提交、协议版本和回放凭证。
