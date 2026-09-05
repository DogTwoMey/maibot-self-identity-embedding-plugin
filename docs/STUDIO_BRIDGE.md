# 工作台桥接

核心仓库通过 `core` Git submodule 固定版本。不要复制核心源码到 adapter，升级时先验证核心回归，再提交 gitlink。

## 边界

`StudioBridge` 只处理本机 HTTP、令牌和 JSON。消息图片解析继续由 `image_input.py` 与宿主的 `message.get_by_id` 负责，真实聊天流 ID 由调用方传入。
`studio.mode=studio` 时调用工作台 `/api/identify` 和 `/api/search`，不同时初始化内嵌 CCIP worker。旧的 `samples`、`gate`、`review` 配置只在 `embedded` 模式生效；工作台的模型和阈值分别由 pretrain 配置与 Web 决策配置维护。
工具只给 planner/replyer 提供证据，不发送消息，也不强制回复身份归属。尚未验证自然 QQ 消息经 planner 自动选择新工具的端到端过程。

## 验证

```powershell
uv sync --extra dev --extra maibot
uv run pytest -q
uv run --project core --extra dev --extra web pytest -q core/tests
```

接口测试使用临时本机 HTTP 服务验证鉴权、图片 Base64、记忆查询、SDK 生命周期与停用状态。实际部署还应检查宿主日志中的 `身份工作台已连接`，并通过识别工具发送一张已知正例和一张已知反例。

## 发布与回滚

分别提交核心与 adapter。先推送核心提交，再提交/推送 adapter 的 gitlink；公开仓库不包含模型、素材、token 或本地配置。
回滚应先保存工作区与数据库快照，切换到另一个已初始化的仓库副本/工作树验证，而不是强制重置带本地数据的目录。不同模型的库与阈值须一起切换。
