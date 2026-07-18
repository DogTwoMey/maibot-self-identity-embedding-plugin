"""Thin MaiBot SDK adapter around the standalone identity engine."""

from __future__ import annotations

from asyncio import Lock, to_thread
from pathlib import Path
from typing import Any, Literal

from maibot_sdk import API, Field, MaiBotPlugin, PluginConfigBase, Tool
from maibot_sdk.types import ToolParameterInfo, ToolParamType

from .backend import CcipEmbeddingBackend
from .detector import DetectorConfig, WorkerCharacterDetector
from .engine import GateConfig, IdentityEngine
from .image_io import ImageInputError, extract_image_from_message, read_image_reference
from .index import IndexBuilder, IndexStore
from .manifest import IdentitySampleLibrary
from .models import CandidateAnalysis
from .vlm import DEFAULT_REVIEW_PROMPT, build_review_messages, parse_review_response, select_review_samples
from .worker_client import CcipWorkerClient


def _tool_param(name: str, param_type: ToolParamType, description: str, required: bool) -> ToolParameterInfo:
    return ToolParameterInfo(name=name, param_type=param_type, description=description, required=required)


class PluginSectionConfig(PluginConfigBase):
    __ui_label__ = "插件设置"

    enabled: bool = Field(default=True, description="是否启用嵌入式自我识别插件")
    config_version: str = Field(default="0.1.0", description="配置版本")


class SamplesSectionConfig(PluginConfigBase):
    __ui_label__ = "样本与索引"

    manifest: str = Field(default="samples/samples.json", description="受控样本清单路径")
    image_dir: str = Field(default="samples/images", description="样本图片目录")
    cache_dir: str = Field(default="runtime/index", description="NPZ/JSON 嵌入索引目录")
    embedding_batch_size: int = Field(default=8, ge=1, le=64, description="索引构建时的嵌入批大小")
    prebuild_on_load: bool = Field(
        default=False,
        description="启动时构建索引；关闭可避免首次部署时阻塞 Bot 启动，索引将在第一次工具调用时构建",
    )


class EmbeddingSectionConfig(PluginConfigBase):
    __ui_label__ = "CCIP 嵌入"

    backend: Literal["ccip"] = Field(default="ccip", description="角色身份嵌入后端")
    model: str = Field(default="ccip-caformer-24-randaug-pruned", description="CCIP 模型名称")
    image_size: int = Field(default=384, ge=64, le=1024, description="CCIP 输入尺寸")


class WorkerSectionConfig(PluginConfigBase):
    __ui_label__ = "隔离 Worker"

    python_path: str = Field(
        default="worker/.venv/Scripts/python.exe",
        description="隔离 worker 的 Python；由 scripts/bootstrap_worker.ps1 创建",
    )
    script_path: str = Field(default="worker/ccip_worker.py", description="JSON-lines worker 脚本路径")
    model_cache_dir: str = Field(default="runtime/model-cache", description="worker 模型与 Hugging Face 缓存目录")
    startup_timeout_seconds: float = Field(default=30.0, ge=1.0, le=180.0, description="worker 启动握手超时")
    request_timeout_seconds: float = Field(default=240.0, ge=5.0, le=900.0, description="单次检测或嵌入超时")


class DetectionSectionConfig(PluginConfigBase):
    __ui_label__ = "角色检测"

    mode: Literal["auto", "person", "head", "whole"] = Field(
        default="auto",
        description="auto 先检测全身，失败后检测头部；whole 仅适合已裁切单人图",
    )
    person_level: Literal["n", "s", "m", "x"] = Field(default="m", description="人物检测速度/精度档位")
    head_model: str = Field(default="head_detect_v2.0_s", description="动漫头部检测模型")
    confidence_threshold: float = Field(default=0.35, ge=0.05, le=0.95, description="检测置信度门槛")
    iou_threshold: float = Field(default=0.60, ge=0.05, le=0.95, description="检测 NMS IoU 门槛")
    crop_margin: float = Field(default=0.12, ge=0.0, le=0.8, description="人物裁切外扩比例")
    max_candidates: int = Field(default=4, ge=1, le=12, description="单图最多分析角色数")
    fallback_whole_image: bool = Field(default=True, description="检测不到角色时是否分析整张图")


class GateSectionConfig(PluginConfigBase):
    __ui_label__ = "身份门控"

    positive_threshold: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="CCIP 正样本距离门槛；0 使用模型官方默认值",
    )
    possible_threshold_multiplier: float = Field(default=1.40, ge=1.0, le=3.0, description="灰区上界倍数")
    reject_threshold_multiplier: float = Field(default=2.00, ge=1.0, le=5.0, description="明确不相似距离倍数")
    min_contrast_margin: float = Field(
        default=0.06,
        ge=0.0,
        le=1.0,
        description="困难负样本需比正样本更远的最小距离余量",
    )
    hard_negative_override_margin: float = Field(
        default=0.02,
        ge=0.0,
        le=1.0,
        description="困难负样本明显更近时直接否定的余量",
    )
    min_positive_support: int = Field(default=2, ge=1, le=20, description="进入确认档所需近邻正样本数")
    prototype_weight: float = Field(default=0.30, ge=0.0, le=1.0, description="正样本原型距离在综合距离中的权重")
    allow_confirm_without_hard_negatives: bool = Field(
        default=False,
        description="无困难负样本时是否允许非精确图片直接 confirmed；建议保持关闭",
    )
    nearest_neighbors: int = Field(default=3, ge=1, le=10, description="返回和送入灰区复核的近邻数")


class ReviewSectionConfig(PluginConfigBase):
    __ui_label__ = "灰区 VLM 复核"

    enabled: bool = Field(default=True, description="只对 likely/possible 灰区调用视觉模型")
    model: str = Field(default="vlm", description="MaiBot 视觉模型任务名或模型名")
    temperature: float = Field(default=0.1, ge=0.0, le=1.0, description="复核温度")
    max_tokens: int = Field(default=650, ge=128, le=2048, description="单次复核最大输出 token")
    rpc_timeout_ms: int = Field(default=180000, ge=1000, le=600000, description="复核超时毫秒数")
    prompt: str = Field(default=DEFAULT_REVIEW_PROMPT, description="只描述可见外形分项的灰区复核 Prompt")


class AdapterSectionConfig(PluginConfigBase):
    __ui_label__ = "MaiBot Adapter"

    max_image_bytes: int = Field(default=15 * 1024 * 1024, ge=1024, le=50 * 1024 * 1024, description="输入图片字节上限")
    max_image_pixels: int = Field(default=40_000_000, ge=1_000_000, le=100_000_000, description="解码后像素数上限")
    url_timeout_seconds: float = Field(default=12.0, ge=1.0, le=60.0, description="图片 URL 下载超时")


class IdentityEmbeddingPluginConfig(PluginConfigBase):
    plugin: PluginSectionConfig = Field(default_factory=PluginSectionConfig)
    samples: SamplesSectionConfig = Field(default_factory=SamplesSectionConfig)
    embedding: EmbeddingSectionConfig = Field(default_factory=EmbeddingSectionConfig)
    worker: WorkerSectionConfig = Field(default_factory=WorkerSectionConfig)
    detection: DetectionSectionConfig = Field(default_factory=DetectionSectionConfig)
    gate: GateSectionConfig = Field(default_factory=GateSectionConfig)
    review: ReviewSectionConfig = Field(default_factory=ReviewSectionConfig)
    adapter: AdapterSectionConfig = Field(default_factory=AdapterSectionConfig)


class SelfIdentityEmbeddingPlugin(MaiBotPlugin):
    """MaiBot Tool/API facade for the phase-2 embedding engine."""

    config_model = IdentityEmbeddingPluginConfig

    async def on_load(self) -> None:
        self._inference_lock = Lock()
        self._engine = self._create_engine()
        if self.config.samples.prebuild_on_load:
            await self._ensure_index(force=False)
        self.ctx.logger.info(
            "Self Identity Embedding 已加载：identity=%s prebuild=%s",
            self._engine.library.identity.name,
            self.config.samples.prebuild_on_load,
        )

    async def on_unload(self) -> None:
        async with self._inference_lock:
            self._worker_client.close()

    async def on_config_update(self, scope: str, config_data: dict[str, Any], version: str) -> None:
        del config_data
        del version
        if scope == "self":
            async with self._inference_lock:
                self._worker_client.close()
                self._engine = self._create_engine()
            self.ctx.logger.info("Self Identity Embedding 配置已重载，索引将在下次调用时校验。")

    @property
    def plugin_dir(self) -> Path:
        return Path(__file__).resolve().parent.parent

    @Tool(
        "identify_self_with_embedding",
        description=(
            "使用动漫人物检测、CCIP 正/困难负样本检索和灰区 VLM 复核，判断图片或消息中的角色是否为 Bot 自己。"
            "当标题、用户断言或银发外观可能误导时应使用；如有 AnimeTrace/搜图结果，"
            "请先搜索并把候选角色、作品和来源写入 context_hint。"
            "世界观设定不会作为视觉加分。该工具与旧 identify_self_in_image 可并存，优先用于需要高精度或多人图的场景。"
        ),
        parameters=[
            _tool_param("image_reference", ToolParamType.STRING, "图片路径、file/http URL、data URL 或 Base64", False),
            _tool_param("message_id", ToolParamType.STRING, "包含目标图片的消息 ID", False),
            _tool_param("chat_id", ToolParamType.STRING, "message_id 所属真实聊天流 ID", False),
            _tool_param("context_hint", ToolParamType.STRING, "搜图候选、标题、卡片正文和来源；只作候选信息", False),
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
            return _error_result("Self Identity Embedding 插件未启用。")
        try:
            return await self._identify(
                image_reference=image_reference,
                message_id=message_id,
                chat_id=chat_id,
                context_hint=context_hint,
            )
        except Exception as exc:
            self.ctx.logger.error("嵌入式自我识别失败：%s", exc, exc_info=True)
            return _error_result(f"嵌入式自我识别失败：{type(exc).__name__}: {exc}")

    @API(
        "self_identity_embedding_identify",
        description="供其他插件调用的结构化动漫角色自我识别 API",
        version="1",
        public=True,
    )
    async def api_identify(
        self,
        image_reference: str = "",
        message_id: str = "",
        chat_id: str = "",
        context_hint: str = "",
    ) -> dict[str, Any]:
        return await self._identify(
            image_reference=image_reference,
            message_id=message_id,
            chat_id=chat_id,
            context_hint=context_hint,
        )

    @API(
        "self_identity_embedding_status",
        description="返回样本、模型和索引状态，不触发模型下载",
        version="1",
        public=True,
    )
    async def api_status(self) -> dict[str, Any]:
        engine = self._engine
        return {
            "success": True,
            "identity": engine.library.identity.name,
            "sample_roles": engine.library.role_counts(),
            "backend": engine.backend.fingerprint,
            "detector": engine.detector.name,
            "index_loaded": engine.index_loaded,
            "worker_available": self._worker_client.available,
            "worker_running": self._worker_client.running,
            "worker_python": str(self._worker_client.python_path),
            "worker_model_cache": str(self._worker_client.model_cache_dir),
            "manifest_digest": engine.library.manifest_digest,
        }

    async def _identify(
        self,
        *,
        image_reference: str,
        message_id: str,
        chat_id: str,
        context_hint: str,
    ) -> dict[str, Any]:
        image_bytes, input_debug = await self._resolve_image(
            image_reference=image_reference,
            message_id=message_id,
            chat_id=chat_id,
        )
        async with self._inference_lock:
            engine = self._engine
            analysis = await to_thread(engine.analyze, image_bytes)

        review_error = ""
        review_called = False
        best_candidate = analysis.best_candidate
        if best_candidate is not None and best_candidate.requires_vlm_review and self.config.review.enabled:
            review_called = True
            try:
                review = await self._review_candidate(engine, best_candidate, context_hint)
                analysis = engine.apply_vlm_review(analysis, review)
            except Exception as exc:
                review_error = f"{type(exc).__name__}: {exc}"
                self.ctx.logger.error("灰区 VLM 复核失败，保留嵌入门控结果：%s", review_error, exc_info=True)

        result = analysis.to_dict()
        best_candidate = analysis.best_candidate
        result.update(
            {
                "content": _content_summary(best_candidate),
                "suggested_reply": _suggested_reply(best_candidate),
                "context_hint_present": bool(context_hint.strip()),
                "review_called": review_called,
                "review_error": review_error,
                "input_debug": input_debug,
            }
        )
        if best_candidate is not None:
            result.update(
                {
                    "positive_distance": best_candidate.positive_distance,
                    "hard_negative_distance": best_candidate.hard_negative_distance,
                    "contrast_margin": best_candidate.contrast_margin,
                    "positive_similarity": _distance_similarity(best_candidate.positive_distance),
                    "hard_negative_similarity": _distance_similarity(best_candidate.hard_negative_distance),
                    "component_scores": (
                        best_candidate.vlm_review.get("component_scores", {}) if best_candidate.vlm_review else {}
                    ),
                }
            )
        return result

    async def _review_candidate(
        self,
        engine: IdentityEngine,
        candidate: CandidateAnalysis,
        context_hint: str,
    ) -> dict[str, Any]:
        sample_by_file = {sample.file: sample for sample in engine.library.online_samples}
        reference_samples = select_review_samples(candidate, sample_by_file)
        messages = build_review_messages(
            candidate=candidate,
            reference_samples=reference_samples,
            context_hint=context_hint,
            prompt=self.config.review.prompt,
        )
        result = await self.ctx.llm.generate(
            prompt=messages,
            model=self.config.review.model,
            temperature=self.config.review.temperature,
            max_tokens=self.config.review.max_tokens,
            rpc_timeout_ms=self.config.review.rpc_timeout_ms,
        )
        if not isinstance(result, dict) or result.get("success") is False:
            raise RuntimeError(str(result.get("error") if isinstance(result, dict) else "VLM 返回格式异常"))
        response_text = str(result.get("response") or result.get("content") or "").strip()
        review = parse_review_response(response_text)
        review["model"] = str(result.get("model") or result.get("model_name") or self.config.review.model)
        return review

    async def _resolve_image(
        self,
        *,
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
        )
        message = _extract_message(raw_lookup)
        image_bytes, debug = await to_thread(extract_image_from_message, message, max_bytes)
        if image_bytes is None:
            raise ImageInputError(f"指定消息没有可读取图片；解析详情：{debug}")
        debug.update({"source": "message", "byte_count": len(image_bytes)})
        return image_bytes, debug

    async def _ensure_index(self, force: bool) -> None:
        async with self._inference_lock:
            await to_thread(self._engine.ensure_index, force)

    def _create_engine(self) -> IdentityEngine:
        manifest_path = self._resolve_path(self.config.samples.manifest)
        image_dir = self._resolve_path(self.config.samples.image_dir)
        cache_dir = self._resolve_path(self.config.samples.cache_dir)
        library = IdentitySampleLibrary.load(manifest_path, image_dir)
        self._worker_client = CcipWorkerClient(
            python_path=self._resolve_path(self.config.worker.python_path),
            worker_script=self._resolve_path(self.config.worker.script_path),
            model_cache_dir=self._resolve_path(self.config.worker.model_cache_dir),
            model=self.config.embedding.model,
            image_size=self.config.embedding.image_size,
            startup_timeout_seconds=self.config.worker.startup_timeout_seconds,
            request_timeout_seconds=self.config.worker.request_timeout_seconds,
        )
        backend = CcipEmbeddingBackend(self._worker_client)
        detector = WorkerCharacterDetector(
            DetectorConfig(
                mode=self.config.detection.mode,
                person_level=self.config.detection.person_level,
                head_model=self.config.detection.head_model,
                confidence_threshold=self.config.detection.confidence_threshold,
                iou_threshold=self.config.detection.iou_threshold,
                crop_margin=self.config.detection.crop_margin,
                max_candidates=self.config.detection.max_candidates,
                fallback_whole_image=self.config.detection.fallback_whole_image,
            ),
            self._worker_client,
        )
        gate = GateConfig(
            positive_threshold=self.config.gate.positive_threshold,
            possible_threshold_multiplier=self.config.gate.possible_threshold_multiplier,
            reject_threshold_multiplier=self.config.gate.reject_threshold_multiplier,
            min_contrast_margin=self.config.gate.min_contrast_margin,
            hard_negative_override_margin=self.config.gate.hard_negative_override_margin,
            min_positive_support=self.config.gate.min_positive_support,
            prototype_weight=self.config.gate.prototype_weight,
            allow_confirm_without_hard_negatives=self.config.gate.allow_confirm_without_hard_negatives,
            nearest_neighbors=self.config.gate.nearest_neighbors,
        )
        return IdentityEngine(
            library=library,
            backend=backend,
            detector=detector,
            index_builder=IndexBuilder(
                backend,
                IndexStore(cache_dir),
                batch_size=self.config.samples.embedding_batch_size,
            ),
            gate=gate,
            max_image_pixels=self.config.adapter.max_image_pixels,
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


def _content_summary(candidate) -> str:
    if candidate is None:
        return "未检测到可供身份判断的 ACGN 角色。"
    return f"嵌入式自我识别完成：{candidate.match_level}，置信度 {candidate.confidence:.2f}。{candidate.reason}"


def _suggested_reply(candidate) -> str:
    if candidate is None:
        return "说明当前画面不足以识别角色，不要猜测。"
    if candidate.match_level == "confirmed" or (candidate.match_level == "likely" and candidate.is_self):
        return "自然围绕当前图片和话题回应；无需生硬重复‘这是我’，也不要把识别流程说给用户。"
    if candidate.match_level in {"likely", "possible"}:
        return "坦诚说明画面仍不够确定；需要时结合搜图来源继续核实，不要武断认领。"
    return "围绕实际角色、作品或用户原问题回应；除非用户明确要求比较，否则不要展开和自己的相似度。"


def _distance_similarity(distance: float | None) -> float | None:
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
