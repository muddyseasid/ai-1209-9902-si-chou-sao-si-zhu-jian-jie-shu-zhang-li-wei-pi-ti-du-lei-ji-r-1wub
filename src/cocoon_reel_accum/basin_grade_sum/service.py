"""Per-basin shard splitting, exact accumulation book, and grading readiness evaluation."""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable

from cocoon_reel_accum.denier_weight_step import DenierWeightStepService
from cocoon_reel_accum.filature_shard_sum import FilatureShardSumService, ShardAccumulator
from cocoon_reel_accum.reel_epoch_ledger import EpochSpec
from cocoon_reel_accum.slub_outlier_guard.models import GuardedBatch, GuardedSample

from .models import (
    BasinGradeReport,
    BasinGradeSnapshot,
    BasinShardEntry,
    GradingPolicy,
)


class BasinAccumulatorBook:
    """Mutable per-basin accumulator tracks with exact add/retract semantics.

    Each basin owns an independent quantized ``ShardAccumulator``; one basin's late
    or supplementary commit therefore never perturbs another basin's denier readout.
    Position coverage is tracked as an exact multiset so retractions realign it.
    ``max_event_ts_ms`` is a monotone high-water mark: it is intentionally not
    rewound on retraction, which keeps the late-report grace gate conservative
    (a retracted basin may wait longer, but is never graded too early).
    """

    def __init__(self, epoch_version: int, reducer: FilatureShardSumService) -> None:
        self._epoch_version = epoch_version
        self._reducer = reducer
        self._accumulators: dict[str, ShardAccumulator] = {}
        self._position_counts: dict[str, dict[str, int]] = {}
        self._max_event_ts: dict[str, int] = {}

    @property
    def epoch_version(self) -> int:
        """Return the epoch this book is bound to."""
        return self._epoch_version

    def basin_ids(self) -> tuple[str, ...]:
        """Return all basins with at least one accumulated entry, sorted."""
        return tuple(sorted(self._accumulators.keys()))

    def accumulator(self, basin_id: str) -> ShardAccumulator:
        """Return the basin's accumulator, or an empty one when never seen."""
        return self._accumulators.get(basin_id, ShardAccumulator.empty(self._epoch_version))

    def positions(self, basin_id: str) -> tuple[str, ...]:
        """Return positions with at least one surviving active sample for the basin."""
        return tuple(sorted(self._position_counts.get(basin_id, {}).keys()))

    def max_event_ts_ms(self, basin_id: str) -> int:
        """Return the monotone high-water event timestamp observed for the basin."""
        return self._max_event_ts.get(basin_id, 0)

    def _check_epoch(self, entry: BasinShardEntry) -> None:
        if entry.epoch_version != self._epoch_version:
            raise ValueError(
                f"epoch mismatch: book {self._epoch_version} != entry {entry.epoch_version}"
            )

    def add_entries(self, entries: Iterable[BasinShardEntry]) -> None:
        """Fold per-basin entries of one committed batch into the book."""
        for entry in entries:
            self._check_epoch(entry)
            basin = entry.basin_id
            self._accumulators[basin] = self._reducer.add_contribution(
                self.accumulator(basin), entry.contribution, retain=False
            )
            counts = self._position_counts.setdefault(basin, {})
            for pos in entry.positions:
                counts[pos] = counts.get(pos, 0) + 1
            if entry.max_event_ts_ms > self._max_event_ts.get(basin, 0):
                self._max_event_ts[basin] = entry.max_event_ts_ms

    def retract_entries(self, entries: Iterable[BasinShardEntry]) -> None:
        """Subtract per-basin entries of a retracted batch exactly from the book."""
        for entry in entries:
            self._check_epoch(entry)
            basin = entry.basin_id
            if basin not in self._accumulators:
                raise ValueError(f"cannot retract entries for unknown basin '{basin}'")
            self._accumulators[basin] = self._reducer.retract_contribution(
                self._accumulators[basin], entry.contribution
            )
            counts = self._position_counts.get(basin, {})
            for pos in entry.positions:
                remaining = counts.get(pos, 0) - 1
                if remaining <= 0:
                    counts.pop(pos, None)
                else:
                    counts[pos] = remaining


class BasinGradeSumService:
    """Splits guarded batches per basin and evaluates grading readiness per basin."""

    def __init__(
        self,
        reducer: FilatureShardSumService | None = None,
        stepper: DenierWeightStepService | None = None,
    ) -> None:
        self._reducer = reducer if reducer is not None else FilatureShardSumService()
        self._stepper = stepper if stepper is not None else DenierWeightStepService()

    def create_book(self, epoch_version: int) -> BasinAccumulatorBook:
        """Create an empty per-basin accumulation book bound to an epoch."""
        return BasinAccumulatorBook(epoch_version, self._reducer)

    def split_batch(
        self,
        batch: GuardedBatch,
        weights: tuple[float, float, float],
        shard_prefix: str,
    ) -> tuple[BasinShardEntry, ...]:
        """Split a guarded batch into per-basin quantized contributions.

        Samples keep the exact guarded attributes produced by the shared pipeline, so
        each sample's contribution is identical to the whole-batch path; per-basin
        streaming accumulation therefore realigns exactly with a per-basin full batch.
        """
        grouped: dict[str, list[GuardedSample]] = defaultdict(list)
        for sample in batch.samples:
            grouped[sample.basin_id].append(sample)

        entries: list[BasinShardEntry] = []
        for basin_id in sorted(grouped.keys()):
            samples = grouped[basin_id]
            clean = sum(1 for s in samples if s.active_mask and not s.is_outlier)
            outliers = sum(1 for s in samples if s.active_mask and s.is_outlier)
            masked = len(samples) - clean - outliers
            sub_batch = GuardedBatch(
                batch_id=f"{shard_prefix}:{basin_id}",
                epoch_version=batch.epoch_version,
                samples=tuple(samples),
                isolated_sample_ids=tuple(s.sample_id for s in samples if s.is_outlier),
                flagged_positions=(),
                active_clean_count=clean,
                outlier_count=outliers,
                masked_count=masked,
                attention_sum=0.0,
                slot_offsets=(0, len(samples)),
            )
            contribution = self._reducer.compute_contribution(
                sub_batch, weights, shard_key=sub_batch.batch_id
            )
            active_positions = tuple(sorted({s.position_id for s in samples if s.active_mask}))
            max_ts = max((s.event_ts_ms for s in samples if s.active_mask), default=0)
            entries.append(
                BasinShardEntry(
                    basin_id=basin_id,
                    epoch_version=batch.epoch_version,
                    positions=active_positions,
                    max_event_ts_ms=max_ts,
                    contribution=contribution,
                )
            )
        return tuple(entries)

    def merge_book(self, book: BasinAccumulatorBook) -> ShardAccumulator:
        """Merge all per-basin accumulators; must equal the shared epoch accumulator."""
        merged = ShardAccumulator.empty(book.epoch_version)
        for basin_id in book.basin_ids():
            merged = self._reducer.merge_accumulators(merged, book.accumulator(basin_id))
        return merged

    def compare_books(
        self,
        left: BasinAccumulatorBook,
        right: BasinAccumulatorBook,
        tolerance: float = 1e-12,
    ) -> tuple[bool, float]:
        """Compare two books basin by basin; return (reconciled, max_abs_delta)."""
        if left.epoch_version != right.epoch_version:
            return False, float("inf")
        max_delta = 0.0
        reconciled = True
        for basin_id in sorted(set(left.basin_ids()) | set(right.basin_ids())):
            report = self._reducer.compare_accumulators(
                left.accumulator(basin_id), right.accumulator(basin_id), tolerance=tolerance
            )
            max_delta = max(max_delta, report.max_abs_delta)
            reconciled = reconciled and report.reconciled
        return reconciled, max_delta

    def evaluate(
        self,
        book: BasinAccumulatorBook,
        epoch: EpochSpec,
        policy: GradingPolicy,
    ) -> BasinGradeReport:
        """Decide per basin whether its denier grade may be finalized now.

        A basin is gradeable only when every gate passes: enough clean samples and
        reported positions (never grade too early), the causal watermark has passed
        its latest sample plus the late-report grace window (late supplements would
        still be in flight otherwise), and its outlier ratio stays within limit.
        Basins are evaluated independently, so complete basins never wait for laggards.
        """
        snapshots: list[BasinGradeSnapshot] = []
        for basin_id in book.basin_ids():
            acc = book.accumulator(basin_id)
            state, _ = self._stepper.recompute_from_anchor(epoch, acc)
            positions = book.positions(basin_id)
            max_ts = book.max_event_ts_ms(basin_id)

            reasons: list[str] = []
            if acc.clean_count < policy.min_clean_samples:
                reasons.append("insufficient_clean_samples")
            if len(positions) < policy.expected_positions:
                reasons.append("positions_missing")
            if epoch.watermark_ts_ms < max_ts + policy.late_grace_ms:
                reasons.append("late_report_window_open")
            observed = acc.clean_count + acc.outlier_count
            if observed > 0 and (acc.outlier_count / observed) > policy.max_outlier_ratio:
                reasons.append("outlier_ratio_above_limit")

            ready = not reasons
            grade = self._grade_for_loss(acc.mean_loss(), policy) if ready else "PENDING"
            snapshots.append(
                BasinGradeSnapshot(
                    basin_id=basin_id,
                    epoch_version=epoch.epoch_version,
                    clean_count=acc.clean_count,
                    outlier_count=acc.outlier_count,
                    masked_count=acc.masked_count,
                    positions_reported=positions,
                    max_event_ts_ms=max_ts,
                    weight_mass=float(acc.weight_mass),
                    mean_gradients=acc.mean_gradients(),
                    mean_loss=acc.mean_loss(),
                    weights=state.weights,
                    grade=grade,
                    ready=ready,
                    pending_reasons=tuple(reasons),
                )
            )

        return BasinGradeReport(
            epoch_version=epoch.epoch_version,
            watermark_ts_ms=epoch.watermark_ts_ms,
            ready_basins=tuple(s.basin_id for s in snapshots if s.ready),
            waiting_basins=tuple(s.basin_id for s in snapshots if not s.ready),
            basins=tuple(snapshots),
        )

    @staticmethod
    def _grade_for_loss(mean_loss: float, policy: GradingPolicy) -> str:
        if mean_loss <= policy.grade_a_max_loss:
            return "A"
        if mean_loss <= policy.grade_b_max_loss:
            return "B"
        if mean_loss <= policy.grade_c_max_loss:
            return "C"
        return "D"
