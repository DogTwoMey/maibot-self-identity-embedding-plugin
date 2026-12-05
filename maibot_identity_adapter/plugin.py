"""MaiBot adapter for the host-neutral persona identity core."""

from __future__ import annotations

from asyncio import Lock, to_thread
from base64 import b64encode
from collections import OrderedDict
from io import BytesIO
from json import dumps
from pathlib import Path
from time import time
from typing import Any, Literal

from maibot_sdk import API, Field, MaiBotPlugin, PluginConfigBase, Tool
from maibot_sdk.types import ToolParameterInfo, ToolParamType
from PIL import Image, ImageDraw, ImageOps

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


# region Config
class PluginSectionConfig(PluginConfigBase):
    __ui_label__ = "插件设置"

    enabled: bool = Field(default=False, description="是否启用多模态人格身份识别 adapter")
    config_version: str = Field(default="0.5.0", description="配置版本")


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
    base_url: str = Field(default="http://127.0.0.1:8799", description="工作台地址（避开 MaiBot WebUI 7999）")
    token_file: str = Field(default="runtime/studio/access-token.txt", description="工作台访问令牌文件路径")
    timeout_seconds: float = Field(default=120.0, ge=1, le=600, description="工作台请求超时")
    pack_path: str = Field(default="runtime/identity.persona.zip", description="单角色资料包路径")
    runtime_config: str = Field(default="core/config/pretrain.toml", description="资料包 SDK 的本机模型配置")
    enable_memory_search: bool = Field(
        default=False,
        description="是否开放资料包文本检索工具（启用 canon-memory 原作证据库时建议保持关闭）",
    )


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
# endregion


# region Evidence Reviewer & SoM Crops
class _MaiBotEvidenceReviewer:
    def __init__(self, plugin: SelfIdentityEmbeddingPlugin) -> None:
        self.plugin = plugin

    async def review(self, request: ReviewRequest) -> dict[str, Any]:
        return await self.plugin._call_vlm_messages(request.messages)


def build_som_review_crops(image_bytes: bytes, bbox: Any) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """生成带 [1] Set-of-Mark 框的全景缩略图与目标角色裁切图。"""
    with Image.open(BytesIO(image_bytes)) as raw:
        src = ImageOps.exif_transpose(raw).convert("RGB")
    w, h = src.size
    if w < 16 or h < 16:
        return None
    overview = ImageOps.contain(src, (768, 768))
    if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
        x1, y1, x2, y2 = (int(float(v)) for v in bbox)
        x1, y1 = max(0, min(w - 1, x1)), max(0, min(h - 1, y1))
        x2, y2 = max(x1 + 1, min(w, x2)), max(y1 + 1, min(h, y2))
        sx, sy = overview.width / w, overview.height / h
        draw = ImageDraw.Draw(overview)
        bx1, by1, bx2, by2 = int(x1 * sx), int(y1 * sy), int(x2 * sx), int(y2 * sy)
        draw.rectangle((bx1, by1, bx2, by2), outline=(38, 198, 138), width=3)
        tag_y = max(0, by1 - 20)
        draw.rectangle((bx1, tag_y, bx1 + 32, tag_y + 20), fill=(38, 198, 138))
        draw.text((bx1 + 5, tag_y + 3), "[1]", fill=(16, 20, 22))
        crop = ImageOps.contain(src.crop((x1, y1, x2, y2)), (640, 640))
    else:
        crop = overview
    return _jpeg_message_part(overview), _jpeg_message_part(crop)


def _jpeg_message_part(image: Image.Image) -> dict[str, Any]:
    buf = BytesIO()
    image.save(buf, format="JPEG", quality=90, optimize=True)
    return {"type": "image", "image_format": "jpeg", "image_base64": b64encode(buf.getvalue()).decode("ascii")}
# endregion


# region Plugin Lifecycle & Tools
class SelfIdentityEmbeddingPlugin(MaiBotPlugin):
    """Thin Tool/API adapter around the multimodal persona identity core."""

    config_model = IdentityEmbeddingPluginConfig

    def __init__(self) -> None:
        super().__init__()
        self._system_lock = Lock()
        self._system: PersonaIdentitySystem | None = None
        self._bridge: StudioBridge | PackBridge | None = None
        self._observations: OrderedDict[str, dict[str, Any]] = OrderedDict()

    async def on_load(self) -> None:
        if not self.config.plugin.enabled:
            self.ctx.logger.info("人格身份 adapter 未启用；配置私有样本后再启用。")
            return
        async with self._system_lock:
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
            await self._close_unlocked()

    async def on_config_update(self, scope: str, config_data: dict[str, Any], version: str) -> None:
        del config_data, version
        if scope != "self":
            return
        async with self._system_lock:
            await self._close_unlocked()
            if self.config.plugin.enabled:
                if self.config.studio.mode in {"studio", "pack"}:
                    self._bridge = await to_thread(self._create_bridge)
                else:
                    self._system = self._create_system()
        if self._system is None and self._bridge is None:
            self.ctx.logger.info("人格身份 adapter 已停用。")
        else:
            self.ctx.logger.info("人格身份 adapter 配置已重载。")

    async def _close_unlocked(self) -> None:
        if isinstance(self._bridge, PackBridge):
            await to_thread(self._bridge.close)
        self._bridge = None
        if self._system is not None:
            await self._system.close()
            self._system = None

    @property
    def plugin_dir(self) -> Path:
        return Path(__file__).resolve().parent.parent

    @Tool(
        "identify_self_with_embedding",
        description=(
            "调用人格身份核心逐人检索视觉证据，与已审核的正样本和困难负样本比较；灰区自动启用视觉锚点复核。"
            "标题、用户断言和世界观设定不能覆盖视觉反证。"
        ),
        parameters=[
            _tool_param("image_reference", ToolParamType.STRING, "图片路径、file/http URL、data URL 或 Base64", False),
            _tool_param("message_id", ToolParamType.STRING, "包含目标图片的消息 ID", False),
            _tool_param("chat_id", ToolParamType.STRING, "message_id 所属真实聊天流 ID", False),
            _tool_param("context_hint", ToolParamType.STRING, "搜图候选、标题、正文和来源；不参与视觉打分", False),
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

    @API("multimodal_observation_get", description="按会话与消息获取结构化视觉身份观测信封", version="1", public=True)
    async def api_get_observation(self, chat_id: str = "", message_id: str = "") -> dict[str, Any]:
        key = f"{chat_id.strip()}:{message_id.strip()}"
        obs = self._observations.get(key)
        if obs is None:
            return {"success": False, "found": False}
        return {"success": True, "found": True, "observation": obs}

    @API("self_identity_embedding_status", description="返回 adapter 与核心状态", version="2", public=True)
    async def api_status(self) -> dict[str, Any]:
        async with self._system_lock:
            if self._bridge is not None:
                return {
                    "success": True,
                    "adapter_version": "0.5.0",
                    "enabled": True,
                    "mode": self.config.studio.mode,
                    "core": await to_thread(self._bridge.request, "status"),
                }
            return {
                "success": True,
                "adapter_version": "0.5.0",
                "enabled": self._system is not None,
                "core": self._system.status() if self._system is not None else None,
            }

    @Tool(
        "search_persona_memory",
        description="仅在开启工作台辅助记忆检索时查询资料条目；日常原作剧情与设定无需调用此工具。",
        parameters=[_tool_param("query", ToolParamType.STRING, "待检索辅助资料关键词", True)],
    )
    async def handle_search_persona_memory(self, query: str, **kwargs: Any) -> dict[str, Any]:
        del kwargs
        if not self.config.plugin.enabled or not self.config.studio.enable_memory_search:
            return _error_result("工作台文本记忆检索未启用；原作剧情与设定请依据会话内置记忆。")
        async with self._system_lock:
            bridge = self._bridge
            if bridge is None:
                return _error_result("请启用身份资料工作台或资料包 SDK。")
            result = await to_thread(bridge.search, query)
        evidence = [
            {key: row[key] for key in ("title", "text", "source_uri", "source_group") if key in row}
            for row in result.get("results", [])
        ]
        result["content"] = dumps({"query": query, "evidence": evidence}, ensure_ascii=False)
        return result

    async def _identify(
        self,
        image_reference: str,
        message_id: str,
        chat_id: str,
        context_hint: str,
    ) -> dict[str, Any]:
        image_bytes, input_debug = await self._resolve_image(image_reference, message_id, chat_id)
        async with self._system_lock:
            if self._bridge is not None:
                result = await to_thread(self._bridge.identify, image_bytes)
                mode_tag = self.config.studio.mode
            elif self._system is not None:
                sys_res = await self._system.identify(
                    MediaAsset("image", image_bytes, "image/*", source_id=message_id),
                    RecognitionContext(hint=context_hint, metadata={"chat_id": chat_id}),
                )
                result = dict(sys_res.evidence)
                mode_tag = "embedded"
            else:
                return _error_result("人格身份 adapter 未启用。")

        if mode_tag in {"pack", "studio"}:
            await self._maybe_review_bridge_gray_zone(image_bytes, result)
            result["input_debug"] = input_debug
            result["context_hint_present"] = bool(context_hint.strip())
            observation = _build_observation_envelope(chat_id, message_id, result)
            self._store_observation(chat_id, message_id, observation)
            result["observation"] = observation
            result["content"] = _bridge_evidence_content(result)
            return result

        best = _best_candidate(result)
        review = best.get("vlm_review") if isinstance(best.get("vlm_review"), dict) else {}
        result.update(
            {
                "content": _content_summary(best),
                "suggested_reply": _suggested_reply(best),
                "context_hint_present": bool(context_hint.strip()),
                "review_called": bool(review),
                "review_error": str(review.get("error") or ""),
                "input_debug": input_debug,
                "core_modality": "image",
            }
        )
        if best:
            result.update(
                {
                    "positive_similarity": _distance_similarity(best.get("positive_distance")),
                    "hard_negative_similarity": _distance_similarity(best.get("hard_negative_distance")),
                    "component_scores": review.get("component_scores", {}),
                }
            )
        observation = _build_observation_envelope(chat_id, message_id, result)
        self._store_observation(chat_id, message_id, observation)
        result["observation"] = observation
        return result

    async def _maybe_review_bridge_gray_zone(self, image_bytes: bytes, result: dict[str, Any]) -> None:
        if not self.config.review.enabled or not result.get("requires_review"):
            return
        ctx_obj = getattr(self, "_ctx", None)
        if ctx_obj is None or getattr(ctx_obj, "llm", None) is None:
            return
        candidates = result.get("candidates")
        if not isinstance(candidates, list) or not candidates:
            return
        policy = result.get("policy") if isinstance(result.get("policy"), dict) else {}
        threshold = float(policy.get("threshold") or 0.18)
        pos_dist = result.get("positive_distance")
        if pos_dist is None or float(pos_dist) > threshold * 1.45:
            return
        som_pair = await to_thread(build_som_review_crops, image_bytes, result.get("bbox"))
        if som_pair is None:
            return
        overview_img, crop_img = som_pair
        identity_name = str((result.get("identity") or {}).get("name") or "目标角色")
        # NOTE: 阶段 A 视觉锚点复核严禁拼入 context_hint，阻断文本先验劫持。
        prompt_text = (
            f"{self.config.review.prompt.strip() or DEFAULT_REVIEW_PROMPT}\n\n"
            f"目标身份：{identity_name}。全景图中绿框 [1] 标出了待核验人物。"
            f"嵌入距离：positive_distance={pos_dist}, hard_negative_distance={result.get('hard_negative_distance')}, "
            f"contrast_margin={result.get('contrast_margin')}。"
        )
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt_text},
                    {"type": "text", "text": "带 [1] 标记的全景图："},
                    overview_img,
                    {"type": "text", "text": "[1] 目标角色局部裁切："},
                    crop_img,
                ],
            }
        ]
        try:
            review = await self._call_vlm_messages(messages)
        except Exception as exc:
            result["vlm_review"] = {"error": str(exc)}
            return
        result["vlm_review"] = review
        result["component_scores"] = review.get("component_scores", {})
        vlm_level = str(review.get("match_level") or "")
        margin = result.get("contrast_margin")
        if vlm_level in {"not_self", "unlikely"}:
            result["match_level"] = "not_self"
            result["is_self"] = False
            result["requires_review"] = False
            result["reason"] = f"灰区视觉复核排除：{review.get('reason') or vlm_level}"
        elif vlm_level in {"confirmed", "likely"} and (margin is None or float(margin) >= 0.0):
            result["match_level"] = "likely"
            result["requires_review"] = False
            result["reason"] = f"灰区视觉锚点吻合（{vlm_level}）：{review.get('reason') or ''}".strip("：")

    async def _call_vlm_messages(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        config = self.config.review
        result = await self.ctx.llm.generate(
            prompt=messages,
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

    def _store_observation(self, chat_id: str, message_id: str, observation: dict[str, Any]) -> None:
        if not chat_id.strip() or not message_id.strip():
            return
        key = f"{chat_id.strip()}:{message_id.strip()}"
        self._observations[key] = observation
        self._observations.move_to_end(key)
        while len(self._observations) > 128:
            self._observations.popitem(last=False)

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
# endregion


# region Payload & Observation Helpers
def _extract_message(payload: Any) -> dict[str, Any]:
    current = payload
    for _ in range(4):
        if not isinstance(current, dict):
            break
        if isinstance(current.get("raw_message"), list) and "message_id" in current:
            return current
        direct_message = current.get("message")
        if isinstance(direct_message, dict):
            return direct_message
        current = current.get("result") if isinstance(current.get("result"), dict) else current.get("data")
    raise RuntimeError("message.get_by_id 未返回 message 对象。")


def _build_observation_envelope(chat_id: str, message_id: str, result: dict[str, Any]) -> dict[str, Any]:
    raw_candidates = result.get("candidates") if isinstance(result.get("candidates"), list) else []
    subjects = [
        {
            key: item[key]
            for key in (
                "index",
                "bbox",
                "detection_kind",
                "detection_confidence",
                "match_level",
                "is_self",
                "requires_review",
                "positive_distance",
                "hard_negative_distance",
                "contrast_margin",
            )
            if isinstance(item, dict) and key in item
        }
        for item in raw_candidates
    ]
    return {
        "schema": "turn_observation.v1",
        "session_id": chat_id.strip(),
        "message_id": message_id.strip(),
        "identity": result.get("identity", {}),
        "match_level": result.get("match_level", "unknown"),
        "is_self": bool(result.get("is_self")),
        "requires_review": bool(result.get("requires_review")),
        "subject_candidates": subjects,
        "component_scores": result.get("component_scores", {}),
        "recorded_at": round(time(), 3),
    }


def _bridge_evidence_content(result: dict[str, Any]) -> str:
    """将资料包与灰区复核证据整理为传给规划器的结构化摘要。"""
    keys = (
        "match_level",
        "is_self",
        "reason",
        "requires_review",
        "positive_distance",
        "hard_negative_distance",
        "contrast_margin",
        "independent_sources",
        "bbox",
        "detection_kind",
        "component_scores",
    )
    candidate_keys = ("index", "bbox", "detection_kind", "detection_confidence", *keys)
    evidence = {key: result[key] for key in keys if key in result}
    evidence["identity"] = result.get("identity", {})
    evidence["candidates"] = [
        {key: candidate[key] for key in candidate_keys if key in candidate}
        for candidate in result.get("candidates", [])
        if isinstance(candidate, dict)
    ]
    evidence["reply_guidance"] = (
        "confirmed 支持身份相关；likely 表示视觉锚点高度吻合但需结合语境自然回应；"
        "uncertain/unknown 尚不能确定，不等于明确否定。not_self 不能用于猜测其他角色姓名。"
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
# endregion
