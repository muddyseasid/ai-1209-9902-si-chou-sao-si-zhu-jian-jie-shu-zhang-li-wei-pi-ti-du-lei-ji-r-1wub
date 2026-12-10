"""Dedicated unit tests for basin_grade_sum per-basin isolation, grading, and restart replay."""

from __future__ import annotations

import dataclasses
import io
import json
import math
import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout

from cocoon_reel_accum.basin_batch_feed import (
    BasinBatchFeedService,
    FeedPolicy,
    ReelSample,
)
from cocoon_reel_accum.basin_grade_sum import (
    BasinGradeSumService,
    GradingPolicy,
)
from cocoon_reel_accum.cli import main as cli_main
from cocoon_reel_accum.filature_shard_sum import FilatureShardSumService, ShardAccumulator
from cocoon_reel_accum.http_api import ReelingHTTPApplication
from cocoon_reel_accum.pipeline import CocoonReelingPipeline
from cocoon_reel_accum.reel_epoch_ledger import EpochSpec
from cocoon_reel_accum.sericin_mask_norm import NormPolicy, SericinMaskNormService
from cocoon_reel_accum.slub_outlier_guard import SlubGuardPolicy, SlubOutlierGuardService

WM = 1_700_000_000_000


def make_sample(
    basin: str,
    pos: str,
    seq: int,
    ts: int | None = None,
    offset: float = 1_000_000.0,
    **overrides: object,
) -> ReelSample:
    """Build a deterministic clean reeling sample under a large sensor baseline offset."""
    fields: dict[str, object] = {
        "sample_id": f"{basin}-{seq:06d}",
        "basin_id": basin,
        "position_id": pos,
        "event_ts_ms": WM - 2000 + (seq % 500) if ts is None else ts,
        "sample_seq": seq,
        "tension_cn": offset + 18.5 + (seq % 7) * 0.13,
        "sericin_ratio": 0.24 + ((seq % 5) - 2) * 0.01,
        "denier_error": ((seq % 9) - 4) * 0.3,
        "slub_score": ((seq % 6) - 3) * 0.4,
        "filament_broken": False,
        "is_padding": False,
    }
    fields.update(overrides)
    return ReelSample(**fields)  # type: ignore[arg-type]


def basin_view(report: dict, basin_id: str) -> dict:
    for snap in report["basins"]:
        if snap["basin_id"] == basin_id:
            return snap
    raise KeyError(f"basin '{basin_id}' missing from report: {report['basins']!r}")


def numeric_view(snap: dict) -> dict:
    """Projection of a basin snapshot that must realign exactly after retraction."""
    return {
        key: snap[key]
        for key in (
            "clean_count",
            "outlier_count",
            "masked_count",
            "positions_reported",
            "weight_mass",
            "mean_gradients",
            "mean_loss",
            "weights",
            "ready",
            "grade",
        )
    }


class TestBasinGradeSum(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = GradingPolicy(
            min_clean_samples=4, expected_positions=2, late_grace_ms=100
        )

    def tearDown(self) -> None:
        pipe = getattr(self, "_pipe", None)
        if pipe is not None:
            pipe.close()

    def _pipeline(self, db_path: str = ":memory:", **kwargs: object) -> CocoonReelingPipeline:
        self._pipe = CocoonReelingPipeline(
            db_path=db_path, grading_policy=kwargs.pop("grading_policy", self.policy), **kwargs
        )
        return self._pipe

    def test_supplementary_report_never_skews_other_basins(self) -> None:
        pipe = self._pipeline()
        basin_a = [make_sample("basin-01", "pos-A" if i % 2 == 0 else "pos-B", i) for i in range(10)]
        basin_b0 = [make_sample("basin-02", "pos-C", 1000 + i) for i in range(6)]
        outcome = pipe.ingest_batch("mixed-1", basin_a + basin_b0)
        self.assertEqual(outcome.basin_clean_counts, {"basin-01": 10, "basin-02": 6})

        before = basin_view(pipe.basin_grade_report(), "basin-01")
        late_b = [make_sample("basin-02", "pos-D", 2000 + i) for i in range(8)]
        pipe.ingest_batch("late-b02", late_b)
        after_report = pipe.basin_grade_report()
        after = basin_view(after_report, "basin-01")

        self.assertEqual(before, after)
        self.assertEqual(basin_view(after_report, "basin-02")["clean_count"], 14)

    def test_shuffled_split_arrival_matches_per_basin_whole_batch(self) -> None:
        plan = (
            ("basin-01", 14, ("pos-A", "pos-B"), 0),
            ("basin-02", 9, ("pos-C", "pos-D"), 5000),
            ("basin-03", 17, ("pos-E", "pos-F"), 9000),
        )
        samples: list[ReelSample] = []
        for basin, count, positions, base in plan:
            for i in range(count):
                samples.append(make_sample(basin, positions[i % len(positions)], base + i))
        # inject padding / broken / sentinel faults that must stay zero-contribution
        samples[3] = dataclasses.replace(samples[3], is_padding=True, tension_cn=-9999.0)
        samples[10] = dataclasses.replace(samples[10], filament_broken=True)
        samples[21] = dataclasses.replace(samples[21], sericin_ratio=None)
        samples[30] = dataclasses.replace(samples[30], tension_cn=math.nan)

        import random

        shuffled = list(samples)
        random.Random(23).shuffle(shuffled)
        pipe = self._pipeline()
        for idx in range(0, len(shuffled), 5):
            pipe.ingest_batch(f"chunk-{idx}", shuffled[idx : idx + 5])
        report = pipe.basin_grade_report()

        ref = CocoonReelingPipeline(db_path=":memory:", grading_policy=self.policy)
        try:
            for basin, _, _, _ in plan:
                own = [s for s in samples if s.basin_id == basin]
                ref.ingest_batch(f"ref-{basin}", own)
            ref_report = ref.basin_grade_report()
        finally:
            ref.close()

        for basin, _, _, _ in plan:
            self.assertEqual(basin_view(report, basin), basin_view(ref_report, basin))

    def test_high_noise_floor_masking_holds_per_basin(self) -> None:
        offset = 1e8
        epoch = EpochSpec(
            epoch_version=1, revision=1, watermark_ts_ms=WM, tension_anchor=offset + 18.5
        )
        feed = BasinBatchFeedService()
        norm = SericinMaskNormService()
        guard = SlubOutlierGuardService()
        reducer = FilatureShardSumService(max_history_shards=8)
        svc = BasinGradeSumService(reducer=reducer)

        feed_pol = FeedPolicy(watermark_ts_ms=WM, sentinel_floor=epoch.sentinel_floor)
        norm_pol = NormPolicy(
            epoch_version=1,
            tension_anchor=epoch.tension_anchor,
            tension_scale=epoch.tension_scale,
            sericin_anchor=epoch.sericin_anchor,
            sericin_scale=epoch.sericin_scale,
            use_epoch_anchor=True,
        )
        guard_pol = SlubGuardPolicy(epoch_version=1)

        clean: list[ReelSample] = []
        for basin, base, positions in (("basin-01", 0, ("pos-A", "pos-B")), ("basin-02", 5000, ("pos-C",))):
            for i in range(12):
                clean.append(
                    make_sample(basin, positions[i % len(positions)], base + i, offset=offset)
                )
        faults = [
            make_sample("basin-01", "pos-A", 90000, offset=offset, is_padding=True, tension_cn=-9999.0),
            make_sample("basin-01", "pos-B", 90001, offset=offset, filament_broken=True),
            make_sample("basin-01", "pos-A", 90002, offset=offset, tension_cn=None),
            make_sample("basin-02", "pos-C", 90003, offset=offset, sericin_ratio=math.nan),
            make_sample("basin-02", "pos-C", 90004, offset=offset, denier_error=-9999.0),
            make_sample("basin-02", "pos-C", 90005, offset=offset, is_padding=True),
        ]

        def reduce_to_book(batch_samples: list[ReelSample]):
            feed_b = feed.ingest_batch(batch_samples, feed_pol, 1, "nb")
            guard_b = guard.evaluate_batch(norm.normalize_batch(feed_b, norm_pol), guard_pol)
            entries = svc.split_batch(guard_b, epoch.anchor_weights, "nb")
            book = svc.create_book(1)
            book.add_entries(entries)
            return book, guard_b

        book, guard_b = reduce_to_book(clean + faults)
        self.assertEqual(guard_b.masked_count, len(faults))

        for basin in ("basin-01", "basin-02"):
            own = [s for s in clean if s.basin_id == basin]
            ref_book, _ = reduce_to_book(own)
            report = reducer.compare_accumulators(
                book.accumulator(basin), ref_book.accumulator(basin), tolerance=0.0
            )
            self.assertTrue(report.reconciled)
            self.assertEqual(report.max_abs_delta, 0.0)
            self.assertEqual(book.accumulator(basin).masked_count, 3)

    def test_concurrent_ingest_then_restart_reconciles(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "ledger.db")
            pipe = CocoonReelingPipeline(db_path=db_path, grading_policy=self.policy)
            commits: dict[str, list[ReelSample]] = {}
            for c in range(12):
                batch: list[ReelSample] = []
                for basin, base in (("basin-01", 0), ("basin-02", 5000), ("basin-03", 9000)):
                    for i in range(4):
                        batch.append(make_sample(basin, f"pos-{(c + i) % 3}", base + c * 100 + i))
                commits[f"ck-{c:02d}"] = batch

            with ThreadPoolExecutor(max_workers=4) as pool:
                outcomes = list(pool.map(lambda kv: pipe.ingest_batch(kv[0], kv[1]), commits.items()))
            self.assertFalse(any(o.deduplicated for o in outcomes))
            self.assertTrue(pipe.ingest_batch("ck-00", commits["ck-00"]).deduplicated)

            before = pipe.basin_grade_report()
            pipe.close()

            resumed = CocoonReelingPipeline(db_path=db_path, grading_policy=self.policy)
            try:
                rec = resumed.reconcile_ledger()
                self.assertTrue(rec["reconciled"])
                self.assertTrue(rec["basin_reconciled"])
                self.assertEqual(rec["basin_max_abs_delta"], 0.0)
                after = resumed.basin_grade_report()
                self.assertEqual(before["basins"], after["basins"])
                self.assertEqual(sorted(after["ready_basins"]), ["basin-01", "basin-02", "basin-03"])

                more = [make_sample("basin-01", "pos-7", 70000 + i) for i in range(6)]
                resumed.ingest_batch("ck-late", more)
                rec2 = resumed.reconcile_ledger()
                self.assertTrue(rec2["reconciled"])
                self.assertTrue(rec2["basin_reconciled"])
            finally:
                resumed.close()

    def test_retraction_realigns_basin_to_never_committed_reference(self) -> None:
        pipe = self._pipeline()
        early = [make_sample("basin-02", "pos-C", 1000 + i, ts=WM - 500) for i in range(8)]
        other = [make_sample("basin-01", "pos-A" if i % 2 == 0 else "pos-B", 2000 + i, ts=WM - 500) for i in range(8)]
        late = [make_sample("basin-02", "pos-D", 3000 + i, ts=WM - 300) for i in range(6)]
        pipe.ingest_batch("c-early", early + other)
        pipe.ingest_batch("c-late", late)
        pipe.retract_shard("c-late", reason="late_faulty_position")
        report = pipe.basin_grade_report()

        ref = CocoonReelingPipeline(db_path=":memory:", grading_policy=self.policy)
        try:
            ref.ingest_batch("ref-early", early + other)
            ref_report = ref.basin_grade_report()
        finally:
            ref.close()

        self.assertEqual(
            numeric_view(basin_view(report, "basin-02")),
            numeric_view(basin_view(ref_report, "basin-02")),
        )
        self.assertEqual(
            numeric_view(basin_view(report, "basin-01")),
            numeric_view(basin_view(ref_report, "basin-01")),
        )
        rec = pipe.reconcile_ledger()
        self.assertTrue(rec["reconciled"])
        self.assertTrue(rec["basin_reconciled"])

    def test_grading_readiness_gates_early_and_late_basins(self) -> None:
        policy = GradingPolicy(min_clean_samples=6, expected_positions=2, late_grace_ms=100)
        pipe = self._pipeline(grading_policy=policy)
        full = [make_sample("basin-full", "pos-A" if i % 2 == 0 else "pos-B", 100 + i, ts=WM - 500) for i in range(8)]
        thin = [make_sample("basin-thin", "pos-C", 200 + i, ts=WM - 500) for i in range(3)]
        late = [make_sample("basin-late", "pos-D" if i % 2 == 0 else "pos-E", 300 + i, ts=WM - 50) for i in range(8)]
        noisy = [
            make_sample("basin-noisy", "pos-F" if i % 2 == 0 else "pos-G", 400 + i, ts=WM - 500,
                        slub_score=20.0 if i < 6 else 0.0)
            for i in range(8)
        ]
        pipe.ingest_batch("c1", full + thin + late + noisy)
        report = pipe.basin_grade_report()

        self.assertEqual(report["ready_basins"], ["basin-full"])
        self.assertEqual(sorted(report["waiting_basins"]), ["basin-late", "basin-noisy", "basin-thin"])

        thin_view = basin_view(report, "basin-thin")
        self.assertIn("insufficient_clean_samples", thin_view["pending_reasons"])
        self.assertIn("positions_missing", thin_view["pending_reasons"])
        self.assertEqual(thin_view["grade"], "PENDING")

        late_view = basin_view(report, "basin-late")
        self.assertIn("late_report_window_open", late_view["pending_reasons"])
        self.assertEqual(late_view["grade"], "PENDING")

        noisy_view = basin_view(report, "basin-noisy")
        self.assertIn("outlier_ratio_above_limit", noisy_view["pending_reasons"])

        full_view = basin_view(report, "basin-full")
        self.assertTrue(full_view["ready"])
        self.assertIn(full_view["grade"], ("A", "B", "C", "D"))

    def test_merged_basins_equal_global_accumulator(self) -> None:
        pipe = self._pipeline()
        for c in range(5):
            batch = []
            for basin, base in (("basin-01", 0), ("basin-02", 5000)):
                for i in range(6):
                    batch.append(make_sample(basin, f"pos-{i % 2}", base + c * 50 + i))
            batch.append(make_sample("basin-02", "pos-9", 80000 + c, is_padding=True))
            pipe.ingest_batch(f"m-{c}", batch)
        report = pipe.basin_grade_report()
        self.assertTrue(report["global_alignment_ok"])
        self.assertEqual(report["global_vs_merged_basins_delta"], 0.0)

    def test_http_basins_route_returns_grade_report(self) -> None:
        pipe = self._pipeline()
        app = ReelingHTTPApplication(pipe)
        samples = [make_sample("basin-01", "pos-A" if i % 2 == 0 else "pos-B", i) for i in range(8)]
        pipe.ingest_batch("c1", samples)

        status, body = app.dispatch("GET", "/api/v1/reeling/basins")
        self.assertEqual(status, 200)
        self.assertEqual(body["ready_basins"], ["basin-01"])
        self.assertTrue(body["global_alignment_ok"])
        self.assertEqual(body["basins"][0]["basin_id"], "basin-01")

        _, routes = app.dispatch("GET", "/routes")
        self.assertIn("/api/v1/reeling/basins", {r["path"] for r in routes["routes"]})

    def test_cli_basin_replay_passes(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli_main(["basin-replay", "--seed", "7"])
        self.assertEqual(code, 0)
        data = json.loads(buf.getvalue())
        self.assertTrue(data["all_passed"])
        self.assertEqual(data["cross_basin_isolation_delta"], 0.0)
        self.assertLessEqual(data["per_basin_vs_whole_batch_max_delta"], 1e-12)
        self.assertTrue(data["restart_reconciled"])
        self.assertEqual(data["phase1_ready_basins"], ["basin-01"])
        self.assertEqual(sorted(data["phase2_ready_basins"]), ["basin-01", "basin-02"])


if __name__ == "__main__":
    unittest.main()
