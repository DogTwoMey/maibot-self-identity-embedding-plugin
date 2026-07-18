"""Offline index and evaluation commands."""

from __future__ import annotations

import json
import tomllib
from argparse import ArgumentParser
from pathlib import Path
from typing import Any

from .backend import CcipEmbeddingBackend
from .detector import DetectorConfig, WholeImageDetector, WorkerCharacterDetector
from .engine import GateConfig, IdentityEngine
from .evaluation import evaluate
from .index import IndexBuilder, IndexStore
from .manifest import IdentitySampleLibrary
from .worker_client import CcipWorkerClient


def main() -> int:
    parser = _build_parser()
    args = parser.parse_args()
    config = _load_config(args.config)
    library = _load_library(config, args.config.parent)
    if args.command == "inspect":
        print(json.dumps(_inspect(library), ensure_ascii=False, indent=2))
        return 0

    engine, worker_client = _build_engine(config, args.config.parent, library, whole_image=args.whole_image)
    try:
        if args.command == "doctor":
            print(json.dumps(worker_client.health(), ensure_ascii=False, indent=2))
            return 0
        if args.command == "identify":
            result = engine.analyze(args.image.expanduser().resolve().read_bytes())
            print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
            return 0
        if args.command == "build":
            index = engine.ensure_index(force=args.force)
            print(json.dumps(engine.index_stats(index), ensure_ascii=False, indent=2))
            return 0
        if args.command == "evaluate":
            result = evaluate(engine, library.evaluation_samples)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0
    finally:
        worker_client.close()
    parser.error(f"未知命令：{args.command}")
    return 2


def _build_parser() -> ArgumentParser:
    parser = ArgumentParser(description="Self Identity Embedding offline tools")
    parser.add_argument("--config", type=Path, default=Path("config.toml"), help="插件 config.toml")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("inspect", help="只检查样本清单，不加载模型")
    doctor_parser = subparsers.add_parser("doctor", help="检查隔离 worker 依赖和协议，不下载模型")
    doctor_parser.add_argument("--whole-image", action="store_true", help="保留统一命令参数")

    identify_parser = subparsers.add_parser("identify", help="离线识别单张图片并输出全部门控证据")
    identify_parser.add_argument("image", type=Path, help="待识别图片路径")
    identify_parser.add_argument("--whole-image", action="store_true", help="目标已经是单角色图时跳过检测器")

    build_parser = subparsers.add_parser("build", help="增量构建 CCIP 索引")
    build_parser.add_argument("--force", action="store_true", help="忽略已有特征并全部重建")
    build_parser.add_argument("--whole-image", action="store_true", help="保留兼容参数；索引构建不使用检测器")

    evaluate_parser = subparsers.add_parser("evaluate", help="在留出集上运行离线门控评估")
    evaluate_parser.add_argument("--whole-image", action="store_true", help="评估图片已经是单角色图时跳过检测器")
    return parser


def _load_config(path: Path) -> dict[str, Any]:
    resolved = path.expanduser().resolve()
    with resolved.open("rb") as file_handle:
        return tomllib.load(file_handle)


def _load_library(config: dict[str, Any], root: Path) -> IdentitySampleLibrary:
    samples = config.get("samples") or {}
    return IdentitySampleLibrary.load(
        _resolve(root, str(samples.get("manifest") or "samples/samples.json")),
        _resolve(root, str(samples.get("image_dir") or "samples/images")),
    )


def _build_engine(
    config: dict[str, Any],
    root: Path,
    library: IdentitySampleLibrary,
    *,
    whole_image: bool,
) -> tuple[IdentityEngine, CcipWorkerClient]:
    samples = config.get("samples") or {}
    embedding = config.get("embedding") or {}
    detection = config.get("detection") or {}
    worker = config.get("worker") or {}
    gate = config.get("gate") or {}
    adapter = config.get("adapter") or {}
    worker_client = CcipWorkerClient(
        python_path=_resolve(root, str(worker.get("python_path") or "worker/.venv/Scripts/python.exe")),
        worker_script=_resolve(root, str(worker.get("script_path") or "worker/ccip_worker.py")),
        model_cache_dir=_resolve(root, str(worker.get("model_cache_dir") or "runtime/model-cache")),
        model=str(embedding.get("model") or "ccip-caformer-24-randaug-pruned"),
        image_size=int(embedding.get("image_size") or 384),
        startup_timeout_seconds=float(worker.get("startup_timeout_seconds") or 30.0),
        request_timeout_seconds=float(worker.get("request_timeout_seconds") or 240.0),
    )
    backend = CcipEmbeddingBackend(worker_client)
    detector = (
        WholeImageDetector()
        if whole_image
        else WorkerCharacterDetector(
            DetectorConfig(
                mode=str(detection.get("mode") or "auto"),
                person_level=str(detection.get("person_level") or "m"),
                head_model=str(detection.get("head_model") or "head_detect_v2.0_s"),
                confidence_threshold=float(detection.get("confidence_threshold") or 0.35),
                iou_threshold=float(detection.get("iou_threshold") or 0.60),
                crop_margin=float(detection.get("crop_margin") or 0.12),
                max_candidates=int(detection.get("max_candidates") or 4),
                fallback_whole_image=bool(detection.get("fallback_whole_image", True)),
            ),
            worker_client,
        )
    )
    engine = IdentityEngine(
        library=library,
        backend=backend,
        detector=detector,
        index_builder=IndexBuilder(
            backend,
            IndexStore(_resolve(root, str(samples.get("cache_dir") or "runtime/index"))),
            batch_size=int(samples.get("embedding_batch_size") or 8),
        ),
        gate=GateConfig(
            positive_threshold=float(gate.get("positive_threshold") or 0.0),
            possible_threshold_multiplier=float(gate.get("possible_threshold_multiplier") or 1.40),
            reject_threshold_multiplier=float(gate.get("reject_threshold_multiplier") or 2.00),
            min_contrast_margin=float(gate.get("min_contrast_margin") or 0.06),
            hard_negative_override_margin=float(gate.get("hard_negative_override_margin") or 0.02),
            min_positive_support=int(gate.get("min_positive_support") or 2),
            prototype_weight=float(gate.get("prototype_weight") or 0.30),
            allow_confirm_without_hard_negatives=bool(gate.get("allow_confirm_without_hard_negatives", False)),
            nearest_neighbors=int(gate.get("nearest_neighbors") or 3),
        ),
        max_image_pixels=int(adapter.get("max_image_pixels") or 40_000_000),
    )
    return engine, worker_client


def _inspect(library: IdentitySampleLibrary) -> dict[str, Any]:
    return {
        "identity": library.identity.name,
        "identity_id": library.identity.identity_id,
        "manifest": str(library.manifest_path),
        "manifest_digest": library.manifest_digest,
        "role_counts": library.role_counts(),
        "online_count": len(library.online_samples),
        "evaluation_count": len(library.evaluation_samples),
    }


def _resolve(root: Path, configured: str) -> Path:
    path = Path(configured)
    if not path.is_absolute():
        path = root.expanduser().resolve() / path
    return path.expanduser().resolve()


if __name__ == "__main__":
    raise SystemExit(main())
