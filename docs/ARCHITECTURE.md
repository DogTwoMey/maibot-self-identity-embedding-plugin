# 架构与接口

## 模块边界

| 模块 | 责任 | 不负责 |
| --- | --- | --- |
| `manifest.py` | 样本角色、来源组、散列、训练/评估隔离 | 判断图片身份 |
| `worker_client.py` | 隔离进程生命周期、协议、超时、自动重启和本地模型缓存 | 身份门控 |
| `worker/ccip_worker.py` | NumPy 1.x 环境中的人物检测、CCIP 与官方距离模型 | MaiBot SDK |
| `detector.py` | 调用 worker 检测多人并在主进程完成单角色裁切 | 角色命名 |
| `backend.py` | 把 worker 的 CCIP 特征与距离适配为核心接口 | 阈值业务决策 |
| `index.py` | 增量特征缓存、原子落盘、安全读取 | VLM 或聊天 |
| `engine.py` | 原型、近邻、困难负样本余量与门控 | MaiBot SDK |
| `vlm.py` | 灰区三分项复核 Prompt 和 JSON 解析 | 高置信样本重复调用 VLM |
| `maibot_adapter.py` | Tool/API、消息取图、配置、LLM 调用 | 改写系统或人格 Prompt |

核心包可在没有 MaiBot 的进程中运行。MaiBot adapter 是唯一依赖 `maibot_sdk` 的层；hash-only 消息缓存读取也被隔离在 `image_io.py`，便于未来由正式 SDK 图片二进制能力替换。

## 依赖隔离

MaiBot 当前约束 `numpy>=2.2.6`，`dghs-imgutils 0.19.0` 则约束 `numpy<2`。两者无法由同一个 Python 环境求解。插件把这个冲突放在明确的进程 seam 上：

```text
MaiBot / NumPy 2
  -> CcipWorkerClient.request(method, payload)
  -> stdin/stdout JSON-lines
  -> worker / Python 3.12 / NumPy 1.26 / imgutils / ONNX Runtime CPU
```

worker 是持久进程，模型只在第一次实际调用时加载；stdout 只用于协议，第三方库输出全部转到 stderr。每次请求有唯一 ID、启动超时和调用超时。进程退出、管道断开或超时会完整暴露错误并回收进程，下一次调用重新启动，不把失败伪装成识别结果。

## 在线决策

CCIP 输出的是差异距离，越小越像。每个候选角色计算：

- `nearest_positive_distance`：最近正样本距离；
- `prototype_distance`：查询与加权正样本原型的距离；
- `positive_distance`：前两者的加权组合；
- `hard_negative_distance`：最近困难负样本距离；
- `contrast_margin = hard_negative_distance - positive_distance`。

门控优先级：困难负样本明显更近 -> 拒绝；正样本距离超过拒绝线 -> `unlikely`；绝对距离、支持数和余量都达标 -> `confirmed`；其余近邻区域 -> `likely/possible` 并进入 VLM。未经复核的 `likely` 保持 `is_self=false`；只有 VLM 分项通过后才变为 `is_self=true`。灰区 VLM 最多把结果提升到 `likely`，不能单独制造 `confirmed`。

## 并发与缓存

adapter 使用单进程异步锁保护首次索引构建、ONNX 推理、配置热重载和卸载，避免并发消息重复下载模型、同时写索引或在推理中途关闭 worker。同步核心通过 `asyncio.to_thread` 离开事件循环；worker client 再以线程锁保证 JSON-lines 请求顺序。每代 worker 持有独立响应队列，旧进程退出时产生的 EOF 不会污染重启后的新队列。VLM RPC 不占用推理锁，并使用发起该次分析时的引擎和样本快照完成复核。

索引采用两个文件：

- `features.npz`：纯 `float32` 数组，读取时强制 `allow_pickle=false`；
- `metadata.json`：模型指纹、manifest digest、样本 SHA-256、角色和来源组。

模型、尺寸或图片散列变化时只重算受影响特征。写入先落到同目录临时文件，再原子替换，异常不会留下半份有效索引。

## MaiBot 接口契约

外部调用只需要知道三项接口：

- `identify_self_with_embedding` Tool：Planner 面向单次对话的入口；输入图片引用或真实聊天流中的消息 ID。
- `self_identity_embedding_identify` Public API：视频抽帧、搜图和其他插件复用结构化判定。
- `self_identity_embedding_status` Public API：样本计数、索引状态、worker 路径和可用性；不启动模型。

识别接口返回稳定的 `match_level`、`is_self`、`confidence`、候选框、正负距离、余量、近邻和 VLM 分项。调用方不需要知道 worker、CCIP 缓存或门控顺序。工具错误返回 `success=false`，不得被 Planner 当作“不是本人”。

外部搜图负责给出候选角色和来源，并通过 `context_hint` 进入灰区复核。该文本永远不改变嵌入距离；即使标题写着“这是挽昼”，可见锚点冲突仍应拒绝。识别为他人后，`suggested_reply` 会要求回到用户原话题，除非用户主动要求比较，否则不讨论“和我像不像”。

## 故障模式

| 故障 | 行为 | 恢复 |
| --- | --- | --- |
| worker 未安装 | Tool 返回明确安装命令，Bot 进程继续运行 | 执行 `scripts/bootstrap_worker.ps1` |
| 首次模型下载失败 | 保留完整 worker stderr，不写伪索引 | 修复网络后重试；缓存可断点复用 |
| worker 超时或退出 | 回收子进程，本次 `success=false` | 下一次调用自动拉起 |
| VLM 灰区复核失败 | 保留 CCIP 的 `likely/possible` 与错误字段 | 不升级为 `confirmed` |
| 索引元数据损坏 | 安全读取失败并重建 | 原始图片和 manifest 不受影响 |

## 兼容策略

新 Tool 名不会覆盖旧插件的 `identify_self_in_image`。迁移期可以在系统 Prompt 中把精确图片或复杂多人图导向新 Tool；确认稳定后，再决定是否保留旧 VLM Tool。公共 API 让视频插件能够直接对抽帧结果调用核心识别，而无需复制 Prompt。
