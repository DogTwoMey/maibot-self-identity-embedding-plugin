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

这两个路径按插件根目录解析，也可使用绝对路径。pack 模式不读取工作台 token，不访问 7999，不调用 VLM。
`identify_self_with_embedding`、`self_identity_embedding_identify`、`search_persona_memory` 的宿主工具接口保持不变。
image 返回逐人物证据，text 返回已审核记忆。模型不匹配将明确报错，不自动换模型或转成其他模式。
`on_unload` 和配置切换释放本实例 SDK worker；开发工作台可以继续独立运行。

## 外部服务

无需 MaiBot 时直接安装核心包并使用 `PersonaLibrary.open(...).identify(...)`，适配层没有额外识别算法。
参考包不含模型权重，也不等于离线运行环境；首次部署按核心训练文档安装 worker 并准备缓存。
源素材和实例 prompt 不随核心/adapter Git 提交，导出包也应在核对许可及隐私后单独分发。
