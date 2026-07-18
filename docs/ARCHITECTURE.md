# Adapter 架构

## 唯一职责

adapter 把 MaiBot host interface 转换成核心 interface：

```text
MaiBot message/config/ctx.llm
  -> maibot_identity_adapter
  -> MediaAsset + RecognitionContext + EvidenceReviewer
  -> core/PersonaIdentitySystem
  -> RecognitionResult
  -> MaiBot Tool/API payload
```

`core_loader.py` 只验证 submodule 并把其仓库根目录加入 Python import path。`image_input.py` 只处理 MaiBot 消息段和 hash-only 图片缓存。`plugin.py` 管理前端配置、生命周期、Tool/API 和 VLM reviewer。

## 禁止反向耦合

- 核心不得 import `maibot_sdk` 或 `src.*`。
- adapter 不得实现 embedding、向量索引、样本学习、阈值门控或媒体模型。
- 核心更新通过 submodule gitlink 审阅，不跟随远端浮动分支自动升级。
- VLM 失败保留核心 embedding 结果，不伪装成 `not_self`。

## 发布顺序

1. 在核心仓库开发并运行核心测试。
2. 提交、推送核心，记录 commit SHA。
3. adapter 更新 `core` gitlink。
4. 运行 adapter 单元测试、导入冒烟和 MaiBot Manifest 校验。
5. 推送 adapter；使用者递归初始化 submodule。
