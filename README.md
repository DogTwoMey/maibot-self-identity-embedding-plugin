# MaiBot Multimodal Persona Identity Adapter

这是 [Multimodal Persona Identity](https://github.com/DogTwoMey/multimodal-persona-identity) 的 MaiBot adapter。仓库只负责把 MaiBot 消息、配置、VLM 和 Tool/API 转换为核心 interface；人物检测、媒体处理、向量化、索引、学习、匹配和门控全部位于 `core/` submodule。

项目作者与维护者为 **MeyLin**，GitHub 仓库由账号 `DogTwoMey` 托管。adapter 与核心源代码采用 [MPL-2.0](LICENSE)。第三方模型、用户样本和角色图片不在该许可范围内。

## 仓库关系

```text
maibot-self-identity-embedding-plugin
  |- core/                         # git submodule，固定核心 commit
  |- maibot_identity_adapter/      # MaiBot SDK adapter
  |- plugin.py                     # MaiBot entrypoint
  |- config.toml                   # 前端配置模板
  `- scripts/bootstrap_worker.ps1  # 转调核心 worker 安装
```

开发重心在核心仓库。adapter 不复制 detector、embedding backend、vector store、learning policy 或 decision gate。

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
