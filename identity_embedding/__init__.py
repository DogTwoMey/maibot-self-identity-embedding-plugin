"""Anime-character identity embedding engine."""

from .backend import CcipEmbeddingBackend, EmbeddingBackend
from .detector import CharacterDetector, WholeImageDetector, WorkerCharacterDetector
from .engine import IdentityEngine
from .manifest import IdentitySampleLibrary, ManifestError
from .models import IdentityAnalysis
from .worker_client import CcipWorkerClient, WorkerProtocolError, WorkerUnavailableError

__all__ = [
    "CharacterDetector",
    "CcipEmbeddingBackend",
    "CcipWorkerClient",
    "EmbeddingBackend",
    "IdentityAnalysis",
    "IdentityEngine",
    "IdentitySampleLibrary",
    "ManifestError",
    "WholeImageDetector",
    "WorkerCharacterDetector",
    "WorkerProtocolError",
    "WorkerUnavailableError",
]
