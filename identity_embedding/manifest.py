"""Curated sample-manifest loading and leakage checks."""

from __future__ import annotations

import json
from collections.abc import Iterable
from hashlib import sha256
from pathlib import Path
from typing import Any

from .models import KNOWN_SAMPLE_ROLES, IdentityDescriptor, SampleRecord


class ManifestError(ValueError):
    """Raised when a sample manifest violates data-governance rules."""


class IdentitySampleLibrary:
    """Validated identity samples split into online and evaluation roles."""

    def __init__(
        self,
        *,
        identity: IdentityDescriptor,
        samples: list[SampleRecord],
        manifest_path: Path,
        manifest_digest: str,
    ) -> None:
        self.identity = identity
        self.samples = samples
        self.manifest_path = manifest_path
        self.manifest_digest = manifest_digest
        self._exact_online = {sample.sha256: sample for sample in samples if sample.online}

    @classmethod
    def load(cls, manifest_path: Path, image_dir: Path | None = None) -> IdentitySampleLibrary:
        resolved_manifest = manifest_path.expanduser().resolve()
        if not resolved_manifest.is_file():
            raise ManifestError(f"样本清单不存在：{resolved_manifest}")

        raw_bytes = resolved_manifest.read_bytes()
        try:
            payload = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ManifestError(f"样本清单不是有效 UTF-8 JSON：{exc}") from exc
        if not isinstance(payload, dict):
            raise ManifestError("样本清单顶层必须是 JSON 对象。")

        identity = _parse_identity(payload.get("identity"))
        resolved_image_dir = (image_dir or resolved_manifest.parent / "images").expanduser().resolve()
        raw_samples = payload.get("samples")
        if not isinstance(raw_samples, list) or not raw_samples:
            raise ManifestError("样本清单至少需要一个 samples 条目。")

        samples: list[SampleRecord] = []
        seen_files: set[str] = set()
        seen_hash_roles: dict[str, str] = {}
        for index, raw_sample in enumerate(raw_samples, start=1):
            if not isinstance(raw_sample, dict):
                raise ManifestError(f"samples[{index}] 必须是对象。")
            sample = _parse_sample(raw_sample, resolved_image_dir, index)
            if sample.file in seen_files:
                raise ManifestError(f"样本文件重复：{sample.file}")
            seen_files.add(sample.file)

            previous_role = seen_hash_roles.get(sample.sha256)
            if previous_role is not None and previous_role != sample.role:
                raise ManifestError(
                    f"同一图片散列不能跨角色或训练/评估拆分：{sample.file} ({previous_role} -> {sample.role})"
                )
            seen_hash_roles[sample.sha256] = sample.role
            samples.append(sample)

        _validate_source_group_split(samples)
        if not any(sample.role == "positive" for sample in samples):
            raise ManifestError("在线索引至少需要一个 positive 样本。")
        return cls(
            identity=identity,
            samples=samples,
            manifest_path=resolved_manifest,
            manifest_digest=sha256(raw_bytes).hexdigest(),
        )

    @property
    def online_samples(self) -> list[SampleRecord]:
        return [sample for sample in self.samples if sample.online]

    @property
    def evaluation_samples(self) -> list[SampleRecord]:
        return [sample for sample in self.samples if sample.evaluation]

    def find_exact_online(self, image_sha256: str) -> SampleRecord | None:
        return self._exact_online.get(image_sha256)

    def role_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for sample in self.samples:
            counts[sample.role] = counts.get(sample.role, 0) + 1
        return counts


def _parse_identity(value: Any) -> IdentityDescriptor:
    if isinstance(value, str) and value.strip():
        return IdentityDescriptor(identity_id="default", name=value.strip())
    if not isinstance(value, dict):
        raise ManifestError("identity 必须是包含 id/name/aliases 的对象。")

    identity_id = str(value.get("id") or "").strip()
    name = str(value.get("name") or "").strip()
    aliases_value = value.get("aliases") or []
    if not identity_id or not name:
        raise ManifestError("identity.id 和 identity.name 均不能为空。")
    if not isinstance(aliases_value, list):
        raise ManifestError("identity.aliases 必须是字符串数组。")
    aliases = tuple(str(alias).strip() for alias in aliases_value if str(alias).strip())
    return IdentityDescriptor(identity_id=identity_id, name=name, aliases=aliases)


def _parse_sample(raw: dict[str, Any], image_dir: Path, index: int) -> SampleRecord:
    file_name = str(raw.get("file") or "").strip().replace("\\", "/")
    role = str(raw.get("role") or "unreviewed").strip().lower()
    tier = str(raw.get("tier") or "unreviewed").strip().lower()
    source_group = str(raw.get("source_group") or "").strip()
    description = str(raw.get("description") or "").strip()
    source_url = str(raw.get("source_url") or "").strip()
    try:
        weight = float(raw.get("weight", 1.0))
    except (TypeError, ValueError) as exc:
        raise ManifestError(f"samples[{index}].weight 必须是数字。") from exc

    if not file_name:
        raise ManifestError(f"samples[{index}].file 不能为空。")
    if role not in KNOWN_SAMPLE_ROLES:
        raise ManifestError(f"samples[{index}].role 不受支持：{role}")
    if weight <= 0.0:
        raise ManifestError(f"samples[{index}].weight 必须大于 0。")
    if not source_group:
        raise ManifestError(f"samples[{index}].source_group 不能为空，用于防止训练/评估泄漏。")

    relative_path = Path(file_name)
    if relative_path.is_absolute() or any(part == ".." for part in relative_path.parts):
        raise ManifestError(f"samples[{index}].file 必须是 images 目录内的相对路径。")
    image_path = (image_dir / relative_path).resolve()
    try:
        image_path.relative_to(image_dir)
    except ValueError as exc:
        raise ManifestError(f"samples[{index}].file 越过 images 目录。") from exc
    if not image_path.is_file():
        raise ManifestError(f"样本图片不存在：{image_path}")

    return SampleRecord(
        file=file_name,
        path=image_path,
        role=role,
        tier=tier,
        weight=weight,
        source_group=source_group,
        description=description,
        sha256=_hash_file(image_path),
        source_url=source_url,
    )


def _validate_source_group_split(samples: Iterable[SampleRecord]) -> None:
    group_partitions: dict[str, set[str]] = {}
    for sample in samples:
        partition = "evaluation" if sample.evaluation else "online" if sample.online else "unreviewed"
        group_partitions.setdefault(sample.source_group, set()).add(partition)
    leaked = sorted(group for group, partitions in group_partitions.items() if {"online", "evaluation"} <= partitions)
    if leaked:
        raise ManifestError(f"source_group 同时出现在在线索引和评估集：{', '.join(leaked)}")


def _hash_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as file_handle:
        for chunk in iter(lambda: file_handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
