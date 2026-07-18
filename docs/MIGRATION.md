# 从单仓 Phase 2 迁移

## 目录变化

| 旧路径 | 新位置 |
| --- | --- |
| `identity_embedding/backend.py` 等核心模块 | `core/persona_identity/` |
| `worker/` | `core/worker/` |
| 核心架构、学习和成本文档 | `core/docs/` |
| `identity_embedding/maibot_adapter.py` | `maibot_identity_adapter/plugin.py` |
| MaiBot hash 图片读取 | `maibot_identity_adapter/image_input.py` |
| `samples/` | 私有 `runtime/samples/`，不进入公开仓库 |

## 配置变化

- `config_version` 从 `0.1.0` 升为 `0.2.0`。
- worker 默认路径改为 `core/worker/...`。
- 样本默认路径改为 `runtime/samples/...`。
- Public API 版本升为 v2；Tool 名保持不变。

旧样本先复制到新私有路径，再启动 adapter。不要把本地角色图片提交到公开仓库。拆分前的完整代码仍保留在历史功能分支，且本机另有时间戳备份。
