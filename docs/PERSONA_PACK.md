# 单角色资料包部署

Adapter 0.4.0 通过固定 core submodule 提供 `pack` 模式；格式由核心维护，宿主只处理消息取图与 Tool/API 输出。

## 启动工作台

双击插件根目录 `start-studio.bat`。它调用 `core/start-studio.bat`，读取核心的 `runtime/studio-launcher.json`。
该本机配置不上传仓库；可复制 `core/config/studio-launcher.example.json` 后填入自己的预训练配置和工作台目录。
详细启动行为与 SDK 规范参见 [核心资料包文档](../core/docs/PERSONA_PACK.md)。

## 从工作台发布到只读 SDK

1. 在工作台确认正例、困难负例、文本资料与阈值。
2. 点击右上角包图标下载 `.persona.zip`，或运行核心 `export` 命令。
3. 本机保留匹配的模型 worker、模型缓存与 pretrain TOML。
4. 备份实际插件 `config.toml` 后，仅按 `config.pack.example.toml` 修改 `[studio]` 相关字段。
5. 重新加载插件，检查 `self_identity_embedding_status` 的 mode 为 pack。

```toml
[studio]
mode = "pack"
pack_path = "runtime/identity.persona.zip"
runtime_config = "core/config/pretrain.toml"
```

这两个路径按插件根目录解析，也可使用绝对路径。pack 模式不读取工作台 token，不访问 8799，不调用 VLM。
`identify_self_with_embedding`、`self_identity_embedding_identify`、`search_persona_memory` 的宿主工具接口保持不变。
image 返回逐人物证据，text 返回已审核记忆。模型不匹配将明确报错，不自动换模型或转成其他模式。
`on_unload` 和配置切换释放本实例 SDK worker；开发工作台可以继续独立运行。

## 外部服务

无需 MaiBot 时直接安装核心包并使用 `PersonaLibrary.open(...).identify(...)`，适配层没有额外识别算法。
参考包不含模型权重，也不等于离线运行环境；首次部署按核心训练文档安装 worker 并准备缓存。
源素材和实例 prompt 不随核心/adapter Git 提交，导出包也应在核对许可及隐私后单独分发。

## 日常聊天接入

- 启用插件后，先确认宿主日志出现“身份资料已加载 (pack)”，不能只看组件已注册。
- 规划器通过 `tool_search` 发现 `identify_self_with_embedding`；传入目标图片引用，或图片消息的 `message_id`。宿主会补入当前真实 `chat_id`，跨聊天调用必须显式提供正确聊天流。
- 适配器通过 `message.get_by_id(include_binary_data=True)` 读取宿主图片，并支持 SDK 已解包的消息字典。读取失败属于工具错误，不是身份否定。
- 工具 `content` 包含逐人物结论、独立来源支持、正负距离和复核状态；同一结构仍保留在 API 返回值中。`uncertain` 不等于 `not_self`，距离不能当作概率。
- `search_persona_memory` 的文本证据及来源也写入 `content`，供规划器和回复器读取。本地检索不替代最新事实的联网核实。
- 若从旧自我信息插件迁移，应备份实例配置与有效 Prompt，然后将识别指引中的旧工具名替换为新工具。原插件仍可负责图库浏览、头像与资料介绍。
- 普通聊天不自动比较所有人物是否是自己。仅在用户询问或话题需要身份归属时调用；回复自然围绕用户问题，不机械宣告识别结论。

工作台适用于实时管理，pack 适用于独立于管理前端的常驻部署。工作台的新增标注不会自动写回已有 pack：审核后重新导出、备份配置、切换 `pack_path`，再验证并重载。

验收应覆盖独立来源正例、困难负例、未知结果，以及真实聊天中的工具发现、消息取图、证据回填和最终回复。SDK 单测通过不代表聊天链路已经验证。
