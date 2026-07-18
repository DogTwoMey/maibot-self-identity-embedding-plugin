# 样本效率、工程性与成本

## 这里的“学习”是什么

当前系统不在线微调模型。学习发生在三个低风险层次：

1. **样本库学习**：人工复核的新图片进入 `positive/variant` 或 `hard_negative`，只重算新增特征。
2. **阈值校准**：在留出集上调整正样本距离、正负余量和拒绝线，不改变基础模型参数。
3. **主动学习队列**：把高频灰区、误报和高不确定样本交给人工标注，优先补充最有信息量的反例。

这比少量样本直接微调稳定：不会因一张错误二创图改变整个模型，也能逐条撤销样本。只有在跨多个身份积累数千个高质量样本后，才值得评估度量学习或 LoRA。

## 提高样本效率

- 优先覆盖“新视觉条件”，而不是继续添加近乎重复的官方截图。
- 正样本按官方 3D、官方 2D、不同画师、换装、闭眼、局部裁切分层；每层先保留 2-4 张代表图。
- 困难负样本优先来自真实误报：相似刘海、发饰、瞳色或服装结构，但身份已经由来源确认。
- 每个 `source_group` 只能出现在在线库或评估集一侧。同图压缩、水印、裁切和视频相邻帧属于同组。
- 主动学习按“调用频率 × 不确定性 × 误报风险”排序；重复近邻只保留一个代表，减少标注和索引膨胀。
- 新样本先进入 `unreviewed`，经来源核对和视觉复核后再晋级；失败样本不能立即加入训练侧，否则评估会失真。

建议起步门槛仍是至少 30 张独立正评估和 60 张困难负评估。达到前，重点观察误报案例和 `abstention_rate`，不要为了提高召回贸然放宽确认线。

## 主动学习闭环

不要把用户一句“这是你”直接变成正样本。推荐队列状态：

```text
线上灰区/用户纠正 -> unreviewed -> 来源核验 -> 去重与 source_group 归并
                    -> 人工标注 -> online positive/hard_negative
                               -> held-out evaluation_positive/evaluation_negative
```

队列优先级可按下式排序，不需要训练新模型：

```text
priority = frequency * uncertainty * false_positive_harm * (1 - neighbor_redundancy)
```

- `frequency`：同类输入或同一视觉簇出现次数；
- `uncertainty`：越靠近门控边界越高；
- `false_positive_harm`：错认他人通常高于暂时不认；
- `neighbor_redundancy`：与现有样本过近时降低，避免连续视频帧挤占标注预算。

每轮只加入一小批有信息量的样本，重建增量索引，在固定留出集上比较指标后再发布。若 precision 或 FPR 变差，撤销本轮 manifest 条目即可回滚，不需要恢复模型权重。

## 阈值校准与发布门槛

CCIP 官方阈值只能作为冷启动基线。实际部署应在来源分组后的评估集上搜索 `positive_threshold`、`min_contrast_margin` 和灰区倍数。推荐目标函数优先惩罚误认：

```text
loss = 5 * false_positive_rate + 2 * false_negative_rate + 0.5 * abstention_rate
```

系数应按产品风险调整，但不能只最大化 recall。候选配置必须同时报告全局和分桶结果；若“其他作品银发角色”“同作品相似角色”任一桶回归，则不能发布。`evaluation_*` 永远不进入在线索引，也不能在调参后继续当作最终测试集；多轮调参后应再准备一次未见测试集。

## 运行成本模型

| 阶段 | 触发频率 | 主要成本 | 控制手段 |
| --- | --- | --- | --- |
| SHA-256 精确命中 | 每次 | 极低 CPU/I/O | 命中后短路，不加载模型 |
| 人物/头部检测 | 非精确图 | ONNX CPU/GPU、模型常驻内存 | 最多 4 个候选；单人已裁切图可用 `whole` |
| CCIP 特征 | 每个候选 | 384px ONNX 推理 | 样本特征缓存；候选批量推理 |
| CCIP 距离 | 每次 | 小矩阵 ONNX 推理 | 当前样本量无需 FAISS/Qdrant |
| VLM 复核 | 仅灰区 | 网络延迟、图像 token 和计费 | 高置信正/负不调用；最多 3 正 2 负参考 |
| 索引构建 | 样本变化时 | 模型下载、一次性嵌入 | SHA 增量复用；默认不阻塞 Bot 启动 |

第一轮模型下载通常是最大的一次性网络和磁盘成本。实际大小由 imgutils 选择的 CCIP、人物和头部检测模型决定，应在部署机上记录 Hugging Face 缓存增量，而不是把估计值写死。长期主要可变成本来自 VLM，因此应重点监控 `review_called / total_calls`。

### 2026-07-18 本机实测基线

这些数字用于容量规划，不是跨硬件性能承诺：

| 项目 | 实测 |
| --- | ---: |
| 隔离 worker 环境 | 486.33 MiB |
| CCIP + person 检测模型缓存 | 241.96 MiB |
| 11 张、768 维 `float32` 索引和元数据 | 38,591 B（约 0.04 MiB） |
| uv 下载缓存 | 449.80 MiB，可删除后重新下载，不是运行必需 |
| 首次 11 样本构建 | 约 85 秒，含首次模型下载/初始化 |
| 未变更样本再次构建 | 约 0.4 秒，`reused=11, embedded=0` |
| 冷启动自动检测 + 单图 CCIP | 核心记录约 21.4 秒；常驻 worker 稳态应单独压测 |

首次 `doctor` 不加载模型。MaiBot 常驻时 worker 会复用模型，因此不能用每次新建 CLI 进程的冷启动延迟外推在线 P95。建议上线后分别记录 `worker_start_ms`、`detect_ms`、`embed_ms`、`gate_ms` 和 `vlm_ms`。

磁盘可粗略估算为：

```text
fixed_cost = worker_environment + model_cache
index_cost ~= sample_count * embedding_dimension * 4B + metadata
variable_cost = gray_zone_calls * VLM_unit_price
```

当前 768 维向量即使达到 1,000 张，纯特征矩阵也只有约 2.93 MiB；在此规模前，引入独立向量数据库的运维成本通常高于收益。

## 建议指标

离线：`precision`、`recall`、`false_positive_rate`、`abstention_rate`，并按官方/二创/换装/低清/多人/相似角色分桶。

在线：

- 每日工具调用量和命中来源；
- 检测候选数、CCIP P50/P95 延迟；
- VLM 复核率、失败率和模型费用；
- 用户纠正后的误报/漏报数量；
- 索引样本数、重复来源组和缓存重建数。

优先目标是 precision，而不是让 Bot 尽量多地认领图片。对于角色人格表现，可靠地说“不确定”比自然地认错人代价更低。

## 工程扩展点

- 样本超过数百张或需要多个身份时，再把 `IndexStore` 替换为 FAISS/Qdrant；现有 `EmbeddingBackend` 和结果结构无需改变。
- 视频插件可按镜头变化抽帧，对每个 tracklet 先聚合 CCIP 特征，再调用公共 API，避免每帧 VLM。
- 未来 SDK 若提供图片二进制读取能力，只替换 `image_io.py` 的 hash 缓存兼容层。
- 若引入 WD tagger，它只应解释发型、瞳色、服装标签，不得替代 CCIP 身份距离。

## 工程发布清单

1. `samples.json` 通过散列、路径和 `source_group` 泄漏检查。
2. `doctor` 报告协议 1、Python 3.12、NumPy 1.x 和锁定的 imgutils 版本。
3. 首次 `build` 生成 768 维特征；第二次 `build` 必须为全量缓存命中。
4. 单元测试覆盖精确散列短路、增量复用、无困难负样本禁确认、负样本压制、VLM 不得制造 `confirmed`，以及 worker 重启的响应队列隔离。
5. 评估报告至少包含正负样本和分桶；只有一个正样本的 `precision=1` 不具有发布意义。
6. MaiBot Manifest 校验通过，插件导入不要求主程序安装 imgutils。
7. 启用前备份 manifest、配置和索引元数据；模型缓存无需纳入 Git。
