# MaiBot Multimodal Persona Identity Adapter

这是 [Multimodal Persona Identity](https://github.com/DogTwoMey/multimodal-persona-identity) 的 MaiBot adapter。仓库只负责把 MaiBot 消息、配置、VLM 和 Tool/API 转换为核心 interface；人物检测、媒体处理、向量化、索引、学习、匹配和门控全部位于 `core/` submodule。

项目作者与维护者为 **MeyLin**，GitHub 仓库由账号 `DogTwoMey` 托管。adapter 与核心源代码采用 [MPL-2.0](LICENSE)。第三方模型、用户样本和角色图片不在该许可范围内。

## 仓库关系

```text
maibot-self-identity-embedding-plugin
  |- core/                         # git submodule，固定核心 commit
  |- maibot_identity_adapter/      # MaiBot SDK adapter
  |- plugin.py                     # MaiBot entrypoint
  |- config.studio.example.toml    # 工作台桥接配置示例
  `- scripts/bootstrap_worker.ps1  # 转调核心 worker 安装
```

开发重心在核心仓库。adapter 不复制 detector、embedding backend、vector store、learning policy 或 decision gate。

## 工作台模式

核心提供本地 Web、素材导入与增量嵌入、审核历史、记忆编辑、向量近邻、逐人物识别和按来源回归。推荐工作台模式让管理页面和聊天使用同一个库。

```powershell
.\scripts\start_studio.ps1 -Config D:\path\pretrain.toml -Workspace D:\path\studio
```

打开 <http://127.0.0.1:8799>。在 MaiBot 插件配置中启用插件，将 `studio.mode` 设为 `studio`，`studio.base_url` 设为本机工作台地址，`studio.token_file` 指向该 workspace 的 `access-token.txt`。
`config.studio.example.toml` 提供最小配置；本地 `config.toml` 由宿主管理且不进入公开仓库。更换已有配置前先留档，不覆盖原有配置项。

工具 `identify_self_with_embedding` 查询已审核视觉参考，`search_persona_memory` 查询已审核文本资料；API v2 保留原入口。工作台模式不调用宿主付费 VLM，灰区以待核验结果返回。
服务离线时显式返回错误，不改用旧库，也不把失败当作“不是自己”。若需旧内嵌路径，显式选择 `embedded` 并配置旧样本库。
模型服务不会随每次工具调用创建。训练与识别当前串行访问 worker，大视频训练应安排在维护窗口。

完整接口、模型选择和已知边界见 [core 工作台文档](core/docs/IDENTITY_STUDIO.md) 与 [调研报告](core/docs/IDENTITY_STUDIO_RESEARCH.md)。

前端「导入素材」支持分模态正负标注和批量审核。也可在本仓库运行 `submit-materials.bat "D:\Materials" --role positive --train`，或通过 `--manifest` 提交含来源信息的正负样本清单。入口直接转调 submodule 的工作台客户端，说明见 [素材投入与审核](core/docs/MATERIAL_INTAKE.md)。

## 安装

```powershell
git clone --recurse-submodules git@github.com:DogTwoMey/maibot-self-identity-embedding-plugin.git
cd maibot-self-identity-embedding-plugin
.\scripts\bootstrap_worker.ps1

New-Item -ItemType Directory -Force runtime\samples\images
Copy-Item core\samples\samples.example.json runtime\samples\samples.json
```

公开仓库不分发角色图片。把已获授权或合法持有的私有样本放入 `runtime/samples/images/`，并维护 `runtime/samples/samples.json`。原 phase-2 样本在本机拆分备份中保留，不进入公开 Git 历史。

## MaiBot 接口

- Tool `identify_self_with_embedding`：从图片引用或真实聊天消息调用核心图片 recognizer。
- Public API `self_identity_embedding_identify` v2：供视频抽帧、搜图和其他插件复用。
- Public API `self_identity_embedding_status` v2：返回 adapter 版本及核心 modality 状态。

灰区复核由 adapter 实现核心的 `EvidenceReviewer` interface，并转交 MaiBot `ctx.llm.generate`。文字标题、用户断言和世界观设定只进入复核上下文，不能覆盖核心的视觉反证。

## 开发与验证

```powershell
git submodule update --init --recursive
uv sync --extra dev
uv run ruff format --check .
uv run ruff check .
uv run pytest -q

uv run --project core ruff format --check .
uv run --project core ruff check .
uv run --project core pytest -q
```

详见 [adapter 架构](docs/ARCHITECTURE.md) 与 [迁移说明](docs/MIGRATION.md)。核心文档、论文来源、学习流程、测试和成本模型位于 `core/docs/`。

## 工作台启动与资料包 SDK

双击根目录 `start-studio.bat` 启动固定 core submodule 的工作台。只读部署可在插件的 `[studio]` 选择 `mode = "pack"`，填写 `pack_path` 与 `runtime_config`，无需 HTTP 服务。
参见 [资料包部署](docs/PERSONA_PACK.md)；当前配置不会被示例文件自动覆盖。
