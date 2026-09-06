"""MaiBot adapter for the host-neutral persona identity core."""

from __future__ import annotations

from asyncio import Lock, to_thread
from json import dumps
from pathlib import Path
from typing import Any, Literal

from maibot_sdk import API, Field, MaiBotPlugin, PluginConfigBase, Tool
from maibot_sdk.types import ToolParameterInfo, ToolParamType

from .core_loader import ensure_core_importable
from .studio_bridge import StudioBridge

ensure_core_importable()

from persona_identity import (  # noqa: E402
    CoreSettings,
    EmbeddingSettings,
    ImageSettings,
    MediaAsset,
    PersonaIdentitySystem,
    RecognitionContext,
    ReviewRequest,
    SampleSettings,
    WorkerSettings,
    create_persona_identity_system,
)
from persona_identity.detector import DetectorConfig  # noqa: E402
from persona_identity.engine import GateConfig  # noqa: E402
from persona_identity.image_io import ImageInputError, read_image_reference  # noqa: E402
from persona_identity.vlm import DEFAULT_REVIEW_PROMPT, parse_review_response  # noqa: E402

from .image_input import extract_image_from_message  # noqa: E402
from .pack_bridge import PackBridge  # noqa: E402


def _tool_param(name: str, param_type: ToolParamType, description: str, required: bool) -> ToolParameterInfo:
    return ToolParameterInfo(name=name, param_type=param_type, description=description, required=required)


class PluginSectionConfig(PluginConfigBase):
    __ui_label__ = "插件设置"

    enabled: bool = Field(default=False, description="是否启用多模态人格身份识别 adapter")
    config_version: str = Field(default="0.4.0", description="配置版本")


class SamplesSectionConfig(PluginConfigBase):
    __ui_label__ = "样本与索引"

    manifest: str = Field(default="runtime/samples/samples.json", description="私有受控样本清单路径")
    image_dir: str = Field(default="runtime/samples/images", description="私有样本图片目录")
    cache_dir: str = Field(default="runtime/index", description="核心向量索引目录")
    embedding_batch_size: int = Field(default=8, ge=1, le=64, description="索引构建时的嵌入批大小")
    prebuild_on_load: bool = Field(default=False, description="加载 adapter 时预构建核心索引")


class EmbeddingSectionConfig(PluginConfigBase):
    __ui_label__ = "图片嵌入"

    backend: Literal["ccip"] = Field(default="ccip", description="核心当前内置的 ACGN 角色嵌入后端")
    model: str = Field(default="ccip-caformer-24-randaug-pruned", description="CCIP 模型名称")
    image_size: int = Field(default=384, ge=64, le=1024, description="CCIP 输入尺寸")


class WorkerSectionConfig(PluginConfigBase):
    __ui_label__ = "核心 Worker"

    python_path: str = Field(
        default="core/worker/.venv/Scripts/python.exe",
        description="核心 submodule 的隔离 worker Python",
    )
    script_path: str = Field(default="core/worker/ccip_worker.py", description="核心 JSON-lines worker 脚本")
    model_cache_dir: str = Field(default="runtime/model-cache", description="模型与 Hugging Face 缓存目录")
    startup_timeout_seconds: float = Field(default=30.0, ge=1.0, le=180.0, description="worker 启动握手超时")
    request_timeout_seconds: float = Field(default=240.0, ge=5.0, le=900.0, description="单次检测或嵌入超时")


class DetectionSectionConfig(PluginConfigBase):
    __ui_label__ = "图片角色检测"

    mode: Literal["auto", "person", "head", "whole"] = Field(default="auto", description="图片候选检测模式")
    person_level: Literal["n", "s", "m", "x"] = Field(default="m", description="人物检测速度/精度档位")
    head_model: str = Field(default="head_detect_v2.0_s", description="动漫头部检测模型")
    confidence_threshold: float = Field(default=0.35, ge=0.05, le=0.95, description="检测置信度门槛")
    iou_threshold: float = Field(default=0.60, ge=0.05, le=0.95, description="检测 NMS IoU 门槛")
    crop_margin: float = Field(default=0.12, ge=0.0, le=0.8, description="人物裁切外扩比例")
    max_candidates: int = Field(default=4, ge=1, le=12, description="单图最多分析角色数")
    fallback_whole_image: bool = Field(default=True, description="检测不到角色时是否分析整张图")


class GateSectionConfig(PluginConfigBase):
    __ui_label__ = "核心身份门控"

    positive_threshold: float = Field(default=0.0, ge=0.0, le=1.0, description="0 使用模型默认正样本门槛")
    possible_threshold_multiplier: float = Field(default=1.40, ge=1.0, le=3.0, description="灰区上界倍数")
    reject_threshold_multiplier: float = Field(default=2.00, ge=1.0, le=5.0, description="明确不相似距离倍数")
    min_contrast_margin: float = Field(default=0.06, ge=0.0, le=1.0, description="困难负样本最小余量")
    hard_negative_override_margin: float = Field(default=0.02, ge=0.0, le=1.0, description="负样本否定余量")
    min_positive_support: int = Field(default=2, ge=1, le=20, description="确认所需近邻正样本数")
    prototype_weight: float = Field(default=0.30, ge=0.0, le=1.0, description="正样本原型距离权重")
    allow_confirm_without_hard_negatives: bool = Field(default=False, description="无困难负样本时允许直接确认")
    nearest_neighbors: int = Field(default=3, ge=1, le=10, description="返回和复核的近邻数")


class ReviewSectionConfig(PluginConfigBase):
    __ui_label__ = "MaiBot VLM 复核"

    enabled: bool = Field(default=True, description="只对核心灰区调用 MaiBot 视觉模型")
    model: str = Field(default="vlm", description="MaiBot 视觉模型任务名或模型名")
    temperature: float = Field(default=0.1, ge=0.0, le=1.0, description="复核温度")
    max_tokens: int = Field(default=650, ge=128, le=2048, description="单次复核最大输出 token")
    rpc_timeout_ms: int = Field(default=180000, ge=1000, le=600000, description="复核超时毫秒数")
    prompt: str = Field(default=DEFAULT_REVIEW_PROMPT, description="核心灰区证据复核 Prompt")


class AdapterSectionConfig(PluginConfigBase):
    __ui_label__ = "MaiBot Adapter"

    max_image_bytes: int = Field(default=15 * 1024 * 1024, ge=1024, le=50 * 1024 * 1024, description="输入图片字节上限")
    max_image_pixels: int = Field(default=40_000_000, ge=1_000_000, le=100_000_000, description="解码后像素上限")
    url_timeout_seconds: float = Field(default=12.0, ge=1.0, le=60.0, description="图片 URL 下载超时")


class StudioSectionConfig(PluginConfigBase):
    __ui_label__ = "身份资料工作台"

    mode: Literal["embedded", "studio", "pack"] = Field(
        default="embedded", description="原始索引、工作台或只读资料包 SDK"
    )
    base_url: str = Field(default="http://127.0.0.1:7999", description="工作台地址")
    token_file: str = Field(default="runtime/studio/access-token.txt", description="工作台访问令牌文件路径")
    timeout_seconds: float = Field(default=120.0, ge=1, le=600, description="工作台请求超时")
    pack_path: str = Field(default="runtime/identity.persona.zip", description="单角色资料包路径")
    runtime_config: str = Field(default="core/config/pretrain.toml", description="资料包 SDK 的本机模型配置")


class IdentityEmbeddingPluginConfig(PluginConfigBase):
    plugin: PluginSectionConfig = Field(default_factory=PluginSectionConfig)
    samples: SamplesSectionConfig = Field(default_factory=SamplesSectionConfig)
    embedding: EmbeddingSectionConfig = Field(default_factory=EmbeddingSectionConfig)
    worker: WorkerSectionConfig = Field(default_factory=WorkerSectionConfig)
    detection: DetectionSectionConfig = Field(default_factory=DetectionSectionConfig)
    gate: GateSectionConfig = Field(default_factory=GateSectionConfig)
    review: ReviewSectionConfig = Field(default_factory=ReviewSectionConfig)
    adapter: AdapterSectionConfig = Field(default_factory=AdapterSectionConfig)
    studio: StudioSectionConfig = Field(default_factory=StudioSectionConfig)


class _MaiBotEvidenceReviewer:
    def __init__(self, plugin: SelfIdentityEmbeddingPlugin) -> None:
        self.plugin = plugin

    async def review(self, request: ReviewRequest) -> dict[str, Any]:
        config = self.plugin.config.review
        result = await self.plugin.ctx.llm.generate(
            prompt=request.messages,
            model=config.model,
            temperature=config.temperature,
            max_tokens=config.max_tokens,
            rpc_timeout_ms=config.rpc_timeout_ms,
        )
        if not isinstance(result, dict) or result.get("success") is False:
            error = result.get("error") if isinstance(result, dict) else "VLM 返回格式异常"
            raise RuntimeError(str(error))
        response_text = str(result.get("response") or result.get("content") or "").strip()
        review = parse_review_response(response_text)
        review["model"] = str(result.get("model") or result.get("model_name") or config.model)
        return review


class SelfIdentityEmbeddingPlugin(MaiBotPlugin):
    """Thin Tool/API adapter around the multimodal persona identity core."""

    config_model = IdentityEmbeddingPluginConfig

    async def on_load(self) -> None:
        self._system_lock = Lock()
        self._system: PersonaIdentitySystem | None = None
        self._bridge: StudioBridge | PackBridge | None = None
        if not self.config.plugin.enabled:
            self.ctx.logger.info("人格身份 adapter 未启用；配置私有样本后再启用。")
            return
        if self.config.studio.mode in {"studio", "pack"}:
            self._bridge = await to_thread(self._create_bridge)
            status = await to_thread(self._bridge.request, "status")
            self.ctx.logger.info("身份资料已加载 (%s)：%s", self.config.studio.mode, status["identity"]["name"])
            return
        self._system = self._create_system()
        if self.config.samples.prebuild_on_load:
            await self._system.learn("image")
        self.ctx.logger.info("人格身份 adapter 已加载：%s", self._system.status())

    async def on_unload(self) -> None:
        async with self._system_lock:
            if isinstance(self._bridge, PackBridge):
                await to_thread(self._bridge.close)
            self._bridge = None
            if self._system is not None:
                await self._system.close()
                self._system = None

    async def on_config_update(self, scope: str, config_data: dict[str, Any], version: str) -> None:
        del config_data
        del version
        if scope == "self":
            async with self._system_lock:
                if isinstance(self._bridge, PackBridge):
                    await to_thread(self._bridge.close)
                if self._system is not None:
                    await self._system.close()
                    self._system = None
                if self.config.plugin.enabled:
                    self._bridge = None
                    if self.config.studio.mode in {"studio", "pack"}:
                        self._bridge = await to_thread(self._create_bridge)
                    else:
                        self._system = self._create_system()
                else:
                    self._bridge = None
            if self._system is None and self._bridge is None:
                self.ctx.logger.info("人格身份 adapter 已停用。")
            else:
                self.ctx.logger.info("人格身份 adapter 配置已重载，核心索引将在下次调用时校验。")

    @property
    def plugin_dir(self) -> Path:
        return Path(__file__).resolve().parent.parent

    @Tool(
        "identify_self_with_embedding",
        description=(
            "调用人格身份核心逐人检索视觉证据，与已审核的正样本和困难负样本比较。"
            "不确定结果需要继续核验；工作台模式不调用付费视觉复核。"
            "标题、用户断言和世界观设定只作为候选上下文，不能覆盖视觉反证。"
        ),
        parameters=[
            _tool_param("image_reference", ToolParamType.STRING, "图片路径、file/http URL、data URL 或 Base64", False),
            _tool_param("message_id", ToolParamType.STRING, "包含目标图片的消息 ID", False),
            _tool_param("chat_id", ToolParamType.STRING, "message_id 所属真实聊天流 ID", False),
            _tool_param("context_hint", ToolParamType.STRING, "搜图候选、标题、正文和来源；只作复核上下文", False),
        ],
    )
    async def handle_identify_self_with_embedding(
        self,
        image_reference: str = "",
        message_id: str = "",
        chat_id: str = "",
        context_hint: str = "",
        **kwargs: Any,
    ) -> dict[str, Any]:
        del kwargs
        if not self.config.plugin.enabled:
            return _error_result("人格身份 adapter 未启用。")
        try:
            return await self._identify(image_reference, message_id, chat_id, context_hint)
        except Exception as exc:
            self.ctx.logger.error("人格身份识别失败：%s", exc, exc_info=True)
            return _error_result(f"人格身份识别失败：{type(exc).__name__}: {exc}")

    @API("self_identity_embedding_identify", description="结构化人格图片身份识别 API", version="2", public=True)
    async def api_identify(
        self,
        image_reference: str = "",
        message_id: str = "",
        chat_id: str = "",
        context_hint: str = "",
    ) -> dict[str, Any]:
        if not self.config.plugin.enabled:
            return _error_result("人格身份 adapter 未启用。")
        return await self._identify(image_reference, message_id, chat_id, context_hint)

    @API("self_identity_embedding_status", description="返回 adapter 与核心状态", version="2", public=True)
    async def api_status(self) -> dict[str, Any]:
        if self._bridge is not None:
            return {
                "success": True,
                "enabled": True,
                "mode": self.config.studio.mode,
                "core": await to_thread(self._bridge.request, "status"),
            }
        return {
            "success": True,
            "adapter_version": "0.4.0",
            "enabled": self._system is not None,
            "core": self._system.status() if self._system is not None else None,
        }

    async def _identify(
        self,
        image_reference: str,
        message_id: str,
        chat_id: str,
        context_hint: str,
    ) -> dict[str, Any]:
        if self._bridge is not None:
            image_bytes, debug = await self._resolve_image(image_reference, message_id, chat_id)
            result = await to_thread(self._bridge.identify, image_bytes)
            result["input_debug"] = debug
            result["content"] = _bridge_evidence_content(result)
            return result
        if self._system is None:
            return _error_result("人格身份 adapter 未启用。")
        image_bytes, input_debug = await self._resolve_image(image_reference, message_id, chat_id)
        async with self._system_lock:
            result = await self._system.identify(
                MediaAsset("image", image_bytes, "image/*", source_id=message_id),
                RecognitionContext(hint=context_hint, metadata={"chat_id": chat_id}),
            )
        payload = dict(result.evidence)
        best = _best_candidate(payload)
        review = best.get("vlm_review") if isinstance(best.get("vlm_review"), dict) else {}
        payload.update(
            {
                "content": _content_summary(best),
                "suggested_reply": _suggested_reply(best),
                "context_hint_present": bool(context_hint.strip()),
                "review_called": bool(review),
                "review_error": str(review.get("error") or ""),
                "input_debug": input_debug,
                "core_modality": result.modality,
            }
        )
        if best:
            payload.update(
                {
                    "positive_similarity": _distance_similarity(best.get("positive_distance")),
                    "hard_negative_similarity": _distance_similarity(best.get("hard_negative_distance")),
                    "component_scores": review.get("component_scores", {}),
                }
            )
        return payload

    async def _resolve_image(
        self,
        image_reference: str,
        message_id: str,
        chat_id: str,
    ) -> tuple[bytes, dict[str, Any]]:
        max_bytes = self.config.adapter.max_image_bytes
        normalized_reference = image_reference.strip()
        if normalized_reference:
            image_bytes = await to_thread(
                read_image_reference,
                normalized_reference,
                max_bytes,
                self.config.adapter.url_timeout_seconds,
            )
            return image_bytes, {"source": "image_reference", "byte_count": len(image_bytes)}
        normalized_message_id = message_id.strip()
        normalized_chat_id = chat_id.strip()
        if not normalized_message_id or not normalized_chat_id:
            raise ImageInputError("请提供 image_reference，或同时提供 message_id 与 chat_id。")
        raw_lookup = await self.ctx.call_capability(
            "message.get_by_id",
            message_id=normalized_message_id,
            chat_id=normalized_chat_id,
            include_binary_data=True,
        )
        image_bytes, debug = await to_thread(extract_image_from_message, _extract_message(raw_lookup), max_bytes)
        if image_bytes is None:
            raise ImageInputError(f"指定消息没有可读取图片；解析详情：{debug}")
        debug.update({"source": "message", "byte_count": len(image_bytes)})
        return image_bytes, debug

    def _create_system(self):
        reviewer = _MaiBotEvidenceReviewer(self) if self.config.review.enabled else None
        return create_persona_identity_system(self._core_settings(), reviewer=reviewer)

    def _create_bridge(self) -> StudioBridge | PackBridge:
        if self.config.studio.mode == "pack":
            return PackBridge(
                self._resolve_path(self.config.studio.pack_path), self._resolve_path(self.config.studio.runtime_config)
            )
        token = self._resolve_path(self.config.studio.token_file).read_text(encoding="ascii").strip()
        return StudioBridge(self.config.studio.base_url, token, self.config.studio.timeout_seconds)

    @Tool(
        "search_persona_memory",
        description="检索经过本地工作台维护的角色资料与记忆，依据来源参与当前话题。",
        parameters=[_tool_param("query", ToolParamType.STRING, "角色、概念或待核验资料", True)],
    )
    async def handle_search_persona_memory(self, query: str, **kwargs: Any) -> dict[str, Any]:
        if not self.config.plugin.enabled or self._bridge is None:
            return _error_result("请启用身份资料工作台或资料包 SDK。")
        result = await to_thread(self._bridge.search, query)
        evidence = [
            {key: row[key] for key in ("title", "text", "source_uri", "source_group") if key in row}
            for row in result.get("results", [])
        ]
        result["content"] = dumps({"query": query, "evidence": evidence}, ensure_ascii=False)
        return result

    def _core_settings(self) -> CoreSettings:
        return CoreSettings(
            samples=SampleSettings(
                manifest_path=self._resolve_path(self.config.samples.manifest),
                image_dir=self._resolve_path(self.config.samples.image_dir),
                cache_dir=self._resolve_path(self.config.samples.cache_dir),
                embedding_batch_size=self.config.samples.embedding_batch_size,
            ),
            image=ImageSettings(
                embedding=EmbeddingSettings(
                    model=self.config.embedding.model, image_size=self.config.embedding.image_size
                ),
                worker=WorkerSettings(
                    python_path=self._resolve_path(self.config.worker.python_path),
                    script_path=self._resolve_path(self.config.worker.script_path),
                    model_cache_dir=self._resolve_path(self.config.worker.model_cache_dir),
                    startup_timeout_seconds=self.config.worker.startup_timeout_seconds,
                    request_timeout_seconds=self.config.worker.request_timeout_seconds,
                ),
                detection=DetectorConfig(
                    mode=self.config.detection.mode,
                    person_level=self.config.detection.person_level,
                    head_model=self.config.detection.head_model,
                    confidence_threshold=self.config.detection.confidence_threshold,
                    iou_threshold=self.config.detection.iou_threshold,
                    crop_margin=self.config.detection.crop_margin,
                    max_candidates=self.config.detection.max_candidates,
                    fallback_whole_image=self.config.detection.fallback_whole_image,
                ),
                gate=GateConfig(
                    positive_threshold=self.config.gate.positive_threshold,
                    possible_threshold_multiplier=self.config.gate.possible_threshold_multiplier,
                    reject_threshold_multiplier=self.config.gate.reject_threshold_multiplier,
                    min_contrast_margin=self.config.gate.min_contrast_margin,
                    hard_negative_override_margin=self.config.gate.hard_negative_override_margin,
                    min_positive_support=self.config.gate.min_positive_support,
                    prototype_weight=self.config.gate.prototype_weight,
                    allow_confirm_without_hard_negatives=self.config.gate.allow_confirm_without_hard_negatives,
                    nearest_neighbors=self.config.gate.nearest_neighbors,
                ),
                max_image_pixels=self.config.adapter.max_image_pixels,
                review_prompt=self.config.review.prompt,
            ),
        )

    def _resolve_path(self, configured_path: str) -> Path:
        path = Path(configured_path.strip())
        if not path.is_absolute():
            path = self.plugin_dir / path
        return path.expanduser().resolve()


def _extract_message(payload: Any) -> dict[str, Any]:
    current = payload
    visited: set[int] = set()
    while isinstance(current, dict):
        if isinstance(current.get("raw_message"), list) and "message_id" in current:
            return current
        direct_message = current.get("message")
        if isinstance(direct_message, dict):
            return direct_message
        current_id = id(current)
        if current_id in visited:
            break
        visited.add(current_id)
        nested = current.get("result") if isinstance(current.get("result"), dict) else current.get("data")
        if not isinstance(nested, dict):
            break
        current = nested
    raise RuntimeError("message.get_by_id 未返回 message 对象。")


def _bridge_evidence_content(result: dict[str, Any]) -> str:
    """将资料包证据写入宿主传给规划器的文本字段。"""
    keys = (
        "match_level",
        "is_self",
        "reason",
        "requires_review",
        "positive_distance",
        "hard_negative_distance",
        "contrast_margin",
        "independent_sources",
    )
    evidence = {key: result[key] for key in keys if key in result}
    evidence["identity"] = result.get("identity", {})
    evidence["candidates"] = [
        {key: candidate[key] for key in ("index", *keys) if key in candidate}
        for candidate in result.get("candidates", [])
    ]
    evidence["reply_guidance"] = (
        "confirmed 支持身份相关；uncertain/unknown 尚不能确定，不等于明确否定。"
        "not_self 不能用于推断另一个角色的名字。距离不是概率。"
        "按用户当前话题自然回复，只在身份相关时提及归属。"
    )
    return dumps(evidence, ensure_ascii=False)


def _best_candidate(payload: dict[str, Any]) -> dict[str, Any]:
    best_index = payload.get("best_candidate_index")
    candidates = payload.get("candidates")
    if not isinstance(candidates, list):
        return {}
    for candidate in candidates:
        if isinstance(candidate, dict) and candidate.get("index") == best_index:
            return candidate
    return {}


def _content_summary(candidate: dict[str, Any]) -> str:
    if not candidate:
        return "未检测到可供身份判断的 ACGN 角色。"
    return (
        f"人格身份识别完成：{candidate.get('match_level', 'unknown')}，"
        f"置信度 {float(candidate.get('confidence', 0.0)):.2f}。{candidate.get('reason', '')}"
    )


def _suggested_reply(candidate: dict[str, Any]) -> str:
    level = str(candidate.get("match_level") or "unknown")
    if level == "confirmed" or (level == "likely" and candidate.get("is_self") is True):
        return "自然围绕当前图片和话题回应；无需生硬重复‘这是我’，也不要展示识别流程。"
    if level in {"likely", "possible"}:
        return "坦诚说明画面仍不够确定；需要时结合搜图来源继续核实，不要武断认领。"
    return "围绕实际角色、作品或用户原问题回应；除非用户要求比较，否则不要讨论和自己的相似度。"


def _distance_similarity(distance: Any) -> float | None:
    if distance is None:
        return None
    return round(min(1.0, max(0.0, 1.0 - float(distance))), 6)


def _error_result(reason: str) -> dict[str, Any]:
    return {
        "success": False,
        "content": reason,
        "match_level": "unknown",
        "confidence": 0.0,
        "is_self": False,
        "suggested_reply": "工具不可用，不能据此完成身份判断。",
    }
