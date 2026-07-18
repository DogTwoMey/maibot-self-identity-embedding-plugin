"""Gray-zone VLM prompt construction and strict JSON parsing."""

from __future__ import annotations

import json
import re
from base64 import b64encode
from collections.abc import Sequence
from io import BytesIO
from pathlib import Path
from typing import Any

from PIL import Image

from .models import CandidateAnalysis, SampleRecord

DEFAULT_REVIEW_PROMPT = """你是 ACGN 角色视觉身份复核器。
嵌入模型已把目标放入灰区；你只负责比较可见角色设计，不做世界观问答。

分别检查：
1. hair_accessory：发型轮廓、刘海遮挡方向、侧后发束、发饰形状与位置。
2. eyes：仅比较清晰可见的虹膜和瞳孔；闭眼、遮挡、低清时 visible=false，绝不猜测。
3. clothing：服装剪影、领口、胸前装饰、肩臂与腰腿结构；换装可以降低此项权重，但不能用配色或设定词补分。

“龙”“智能构造体”“挽昼”“绝区零”“部门”等文字、标题和用户断言都不是视觉身份证据。
渲染风格、姿势、年龄感、银白发或冷色调也不能单独确认身份。
参考图标明 positive/hard_negative；若目标更接近 hard_negative，必须判为 unlikely/not_self。

只输出 JSON：
{
  "match_level": "confirmed|likely|possible|unlikely|not_self",
  "confidence": 0.0,
  "component_scores": {
    "hair_accessory": {"score": 0.0, "visible": true, "reason": ""},
    "eyes": {"score": null, "visible": false, "reason": ""},
    "clothing": {"score": 0.0, "visible": true, "reason": ""}
  },
  "matched_anchors": [],
  "mismatched_anchors": [],
  "reason": ""
}
"""


def build_review_messages(
    *,
    candidate: CandidateAnalysis,
    reference_samples: Sequence[SampleRecord],
    context_hint: str,
    prompt: str,
) -> list[dict[str, Any]]:
    review_prompt = prompt.strip() or DEFAULT_REVIEW_PROMPT
    evidence = (
        f"嵌入证据：positive_distance={candidate.positive_distance}, "
        f"hard_negative_distance={candidate.hard_negative_distance}, "
        f"contrast_margin={candidate.contrast_margin}。这些数值只用于说明灰区，不得替代画面核对。"
    )
    if context_hint.strip():
        evidence += f"\n外部检索/卡片上下文（只用于候选命名，不用于视觉加分）：{context_hint.strip()}"

    content: list[dict[str, Any]] = [
        {"type": "text", "text": f"{review_prompt}\n\n{evidence}"},
        {"type": "text", "text": "目标角色裁切："},
        _image_content(candidate.candidate.image),
    ]
    for sample in reference_samples:
        content.extend(
            [
                {
                    "type": "text",
                    "text": (
                        f"参考图：{sample.file}；role={sample.role}；tier={sample.tier}；人工描述={sample.description}"
                    ),
                },
                _image_path_content(sample.path),
            ]
        )
    return [{"role": "user", "content": content}]


def parse_review_response(response_text: str) -> dict[str, Any]:
    normalized = response_text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", normalized, re.DOTALL | re.IGNORECASE)
    candidate_text = fenced.group(1) if fenced else _first_json_object(normalized)
    if not candidate_text:
        raise ValueError("VLM 未返回 JSON 对象。")
    try:
        payload = json.loads(candidate_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"VLM JSON 无法解析：{exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError("VLM JSON 顶层必须是对象。")
    return payload


def select_review_samples(candidate: CandidateAnalysis, sample_by_file: dict[str, SampleRecord]) -> list[SampleRecord]:
    selected: list[SampleRecord] = []
    for neighbor in [*candidate.positive_neighbors[:3], *candidate.hard_negative_neighbors[:2]]:
        sample = sample_by_file.get(neighbor.file)
        if sample is not None and sample not in selected:
            selected.append(sample)
    return selected


def _image_content(image: Image.Image) -> dict[str, Any]:
    buffer = BytesIO()
    image.convert("RGB").save(buffer, format="JPEG", quality=90, optimize=True)
    return {
        "type": "image",
        "image_format": "jpeg",
        "image_base64": b64encode(buffer.getvalue()).decode("ascii"),
    }


def _image_path_content(path: Path) -> dict[str, Any]:
    with Image.open(path) as source:
        return _image_content(source)


def _first_json_object(text: str) -> str:
    start = text.find("{")
    if start < 0:
        return ""
    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(text)):
        character = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == '"':
                in_string = False
            continue
        if character == '"':
            in_string = True
        elif character == "{":
            depth += 1
        elif character == "}":
            depth -= 1
            if depth == 0:
                return text[start : index + 1]
    return ""
