# Self Identity Embedding Plugin

面向 MaiBot 的二阶段 ACGN 角色自我识别插件。它把重型视觉识别从人格 Prompt 中拆出来，先检测单个角色，再使用 CCIP 嵌入检索受控正样本和困难负样本；只有灰区才调用 MaiBot 已配置的 VLM。

本插件由 **DogTwoMey** 开发和维护。本仓库是独立实现，受到 SengokuCola 的 MIT `self_identity_plugin` 启发，但不依赖旧插件运行。两者可以并存：旧插件继续负责自我信息和图库浏览，本插件使用唯一工具名 `identify_self_with_embedding` 负责高精度视觉判定。上游归属和许可通知见 [NOTICE.md](NOTICE.md) 与 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

## 处理链路

```text
图片/消息 -> 精确 SHA-256 -> ACGN 人物/头部检测 -> 单角色裁切
          -> CCIP 特征 -> 正样本近邻 + 加权原型 + 困难负样本近邻
          -> 距离/余量门控 -> 高置信结果
                            -> 灰区 VLM 分项复核 -> 最终结构化结果
```

视觉判断只使用画面可见证据。角色名、作品名、标题、用户断言和“龙/智能构造体”等设定词只能提出候选，不能提高身份分数。

## MaiBot Adapter

插件暴露：

- Tool `identify_self_with_embedding`：供 Planner 调用，支持路径、URL、Base64、`message_id + chat_id`。
- Public API `self_identity_embedding_identify`：供其他插件复用同一结构化结果。
- Public API `self_identity_embedding_status`：查看样本、后端和索引状态，不触发模型下载。

对于 QQ 消息，adapter 先使用 SDK 的 `message.get_by_id`；若消息只有图片 hash，则通过隔离在 `image_io.py` 的 MaiBot 本地缓存兼容层读取。核心包不导入 MaiBot 主程序模块。

Tool 返回 `match_level`、`confidence`、多人候选框、CCIP 距离、正负余量、近邻、VLM 分项和自然回复建议。若识别为其他角色且用户没有要求比较，回复建议会要求围绕实际角色或当前话题回答，不强行讨论“像不像我”。

## 安装与首次运行

MaiBot 主环境要求 NumPy 2，而 `dghs-imgutils 0.19` 要求 NumPy 1.x。插件不会降级主环境，也不会让 MaiBot 的依赖流水线安装 `dghs-imgutils`；人物检测和 CCIP 被放在 `worker/.venv` 的持久子进程中，主插件只通过 JSON-lines 协议交换图片、向量和结构化结果。

公开仓库不附带任何角色图片，`samples/samples.json` 因而默认是空清单。首次构建索引前，请按 [样本治理](samples/README.md) 将你有权使用的图片放入本地 `samples/images`，并填写样本清单；该目录已被 Git 忽略，不会被误提交。

先安装一次隔离 worker：

```powershell
powershell -ExecutionPolicy Bypass -File scripts/bootstrap_worker.ps1
uv run --extra dev python -m identity_embedding.cli --config config.toml doctor
```

脚本严格使用 `worker/uv.lock`，并把 uv 下载缓存放到已忽略的 `runtime/uv-cache`。模型由 imgutils/Hugging Face 在第一次构建索引时下载到 `runtime/model-cache`。默认 `prebuild_on_load=false`，避免 Bot 启动时同步等待模型下载。

独立开发环境：

```powershell
uv sync --extra dev
uv run --extra dev python -m identity_embedding.cli --config config.toml inspect
uv run --extra dev python -m identity_embedding.cli --config config.toml build --whole-image
uv run --extra dev python -m identity_embedding.cli --config config.toml evaluate
uv run --extra dev python -m identity_embedding.cli --config config.toml identify <image-path>
uv run --extra dev pytest -q
uv run --extra dev ruff check .
```

第一次 `build` 需要网络和模型下载；之后未变更样本会直接复用 `runtime/index/features.npz`。缓存不使用 pickle，移动或审阅更安全。`doctor` 只检查 worker 版本和协议，不下载模型；`status` API 也不会启动 worker。

插件目录位于 MaiBot 的第三方插件目录即可加载，不要求修改 MaiBot 主程序。`config.toml` 的 `[worker]`、`[samples]`、`[detection]`、`[gate]` 和 `[review]` 都会显示在插件配置界面。

## 默认精度策略

- 精确命中人工正样本：直接 `confirmed`，不加载 CCIP 或 VLM。
- 非精确图片：必须同时参考正样本最近邻和加权原型。
- 有困难负样本时：正样本必须比负样本更近至少 `min_contrast_margin`。
- 当前样本库没有可靠困难负样本，因此默认禁止非精确图片直接 `confirmed`；最多先进入 `likely` 并由 VLM 复核。
- `evaluation_*` 样本不进入在线索引，且 `source_group` 不得同时出现在训练和评估侧。

## 文档

- [架构与接口](docs/ARCHITECTURE.md)
- [样本效率、工程成本和校准](docs/LEARNING_ENGINEERING_COST.md)
- [样本治理](samples/README.md)

## 许可与图片边界

DogTwoMey 持有的代码和项目文档采用 MIT 许可，见 [LICENSE](LICENSE)。上游归属见 [NOTICE.md](NOTICE.md) 和 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。MIT **不覆盖** `samples/images` 中的第三方图片；图片版权仍归原作者或权利方。来源待补或没有明确再分发授权的图片必须在公开仓库发布前移除。
