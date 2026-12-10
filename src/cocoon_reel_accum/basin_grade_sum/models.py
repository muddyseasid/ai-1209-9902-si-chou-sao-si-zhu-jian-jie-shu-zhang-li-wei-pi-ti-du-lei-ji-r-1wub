"""Data contracts for per-basin denier accumulation and grading readiness decisions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from cocoon_reel_accum.filature_shard_sum.models import ShardContribution


@dataclass(frozen=True)
class BasinShardEntry:
    """One basin's exact quantized shard contribution plus coverage metadata from a batch."""

    basin_id: str
    epoch_version: int
    positions: tuple[str, ...]
    max_event_ts_ms: int
    contribution: ShardContribution

    @property
    def shard_key(self) -> str:
        """Return the underlying contribution shard key."""
        return self.contribution.shard_key

    def to_storage_dict(self) -> dict[str, Any]:
        """Serialize entry for embedding into the ledger commit payload."""
        return {
            "basin_id": self.basin_id,
            "epoch_version": self.epoch_version,
            "positions": list(self.positions),
            "max_event_ts_ms": self.max_event_ts_ms,
            "contribution": self.contribution.to_storage_dict(),
        }

    @classmethod
    def from_storage_dict(cls, payload: dict[str, Any]) -> BasinShardEntry:
        """Reconstruct an entry from its persisted ledger representation."""
        contribution = ShardContribution.from_storage_dict(dict(payload["contribution"]))
        return cls(
            basin_id=str(payload["basin_id"]),
            epoch_version=int(payload.get("epoch_version", contribution.epoch_version)),
            positions=tuple(sorted(str(p) for p in payload.get("positions", ()))),
            max_event_ts_ms=int(payload.get("max_event_ts_ms", 0)),
            contribution=contribution,
        )

    @staticmethod
    def parse_storage_list(payload: Any) -> tuple[BasinShardEntry, ...]:
        """Parse the ``basins`` list of a commit payload; absent or malformed yields empty."""
        if not isinstance(payload, list):
            return ()
        return tuple(BasinShardEntry.from_storage_dict(item) for item in payload)


@dataclass(frozen=True)
class GradingPolicy:
    """Readiness gates and grade bands for deciding which basins may be graded now."""

    min_clean_samples: int = 8
    expected_positions: int = 1
    late_grace_ms: int = 0
    max_outlier_ratio: float = 0.5
    grade_a_max_loss: float = 0.3
    grade_b_max_loss: float = 0.8
    grade_c_max_loss: float = 1.5

    def __post_init__(self) -> None:
        if self.min_clean_samples <= 0:
            raise ValueError("min_clean_samples must be positive")
        if self.expected_positions <= 0:
            raise ValueError("expected_positions must be positive")
        if self.late_grace_ms < 0:
            raise ValueError("late_grace_ms must be non-negative")
        if not (0.0 < self.max_outlier_ratio <= 1.0):
            raise ValueError("max_outlier_ratio must be in (0, 1]")
        if not (0.0 < self.grade_a_max_loss <= self.grade_b_max_loss <= self.grade_c_max_loss):
            raise ValueError("grade loss bands must be positive and non-decreasing")

    def to_dict(self) -> dict[str, Any]:
        """Serialize grading policy for diagnostics."""
        return {
            "min_clean_samples": self.min_clean_samples,
            "expected_positions": self.expected_positions,
            "late_grace_ms": self.late_grace_ms,
            "max_outlier_ratio": self.max_outlier_ratio,
            "grade_a_max_loss": self.grade_a_max_loss,
            "grade_b_max_loss": self.grade_b_max_loss,
            "grade_c_max_loss": self.grade_c_max_loss,
        }


@dataclass(frozen=True)
class BasinGradeSnapshot:
    """Per-basin denier readout with grading readiness verdict at a point in time."""

    basin_id: str
    epoch_version: int
    clean_count: int
    outlier_count: int
    masked_count: int
    positions_reported: tuple[str, ...]
    max_event_ts_ms: int
    weight_mass: float
    mean_gradients: tuple[float, float, float]
    mean_loss: float
    weights: tuple[float, float, float]
    grade: str
    ready: bool
    pending_reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize snapshot for HTTP and CLI responses."""
        return {
            "basin_id": self.basin_id,
            "epoch_version": self.epoch_version,
            "clean_count": self.clean_count,
            "outlier_count": self.outlier_count,
            "masked_count": self.masked_count,
            "positions_reported": list(self.positions_reported),
            "max_event_ts_ms": self.max_event_ts_ms,
            "weight_mass": self.weight_mass,
            "mean_gradients": list(self.mean_gradients),
            "mean_loss": self.mean_loss,
            "weights": list(self.weights),
            "grade": self.grade,
            "ready": self.ready,
            "pending_reasons": list(self.pending_reasons),
        }


@dataclass(frozen=True)
class BasinGradeReport:
    """Fleet-wide grading view: which basins may be graded now and which keep waiting."""

    epoch_version: int
    watermark_ts_ms: int
    ready_basins: tuple[str, ...]
    waiting_basins: tuple[str, ...]
    basins: tuple[BasinGradeSnapshot, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize report for HTTP and CLI responses."""
        return {
            "epoch_version": self.epoch_version,
            "watermark_ts_ms": self.watermark_ts_ms,
            "ready_basins": list(self.ready_basins),
            "waiting_basins": list(self.waiting_basins),
            "basins": [snap.to_dict() for snap in self.basins],
        }
