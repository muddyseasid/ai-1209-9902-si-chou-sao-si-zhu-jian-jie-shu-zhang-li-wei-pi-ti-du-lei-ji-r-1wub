"""Command-line interface for cocoon reeling micro-batch alignment service."""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
import tempfile
from typing import Any, Sequence

from .basin_batch_feed import ReelSample, generate_synthetic_samples
from .basin_grade_sum import GradingPolicy
from .http_api import create_http_server
from .pipeline import CocoonReelingPipeline


def run_demo(seed: int = 42, db_path: str = ":memory:") -> dict[str, Any]:
    """Run an end-to-end silk reeling demo with multi-shard commits and parity verification."""
    pipeline = CocoonReelingPipeline(db_path=db_path)
    try:
        samples = generate_synthetic_samples(count=48, seed=seed, include_faults=True)
        parity = pipeline.verify_parity(samples, seed=seed)

        first = pipeline.ingest_batch("basin-shift-01", samples[:24])
        second = pipeline.ingest_batch("basin-shift-02", samples[24:])
        reconcile = pipeline.reconcile_ledger()
        status = pipeline.ledger_status()

        return {
            "command": "demo",
            "active_epoch": status["active_epoch"]["epoch_version"],
            "revision": status["active_epoch"]["revision"],
            "watermark_ts_ms": status["active_epoch"]["watermark_ts_ms"],
            "five_mode_equivalent": parity.all_equivalent,
            "five_mode_max_delta": parity.max_abs_delta,
            "padding_invariant_delta": parity.padding_invariant_delta,
            "offset_invariant_delta": parity.offset_invariant_delta,
            "isolated_future_count": first.future_quarantined_count + second.future_quarantined_count,
            "isolated_slub_count": first.outlier_count + second.outlier_count,
            "masked_padding_broken_count": first.masked_count + second.masked_count,
            "clean_accumulated_count": first.active_clean_count + second.active_clean_count,
            "weights": list(second.weights),
            "checkpoint_digest": reconcile["checkpoint_digest"],
            "reconciled": reconcile["reconciled"],
        }
    finally:
        pipeline.close()


def run_bench(items: int = 600, batches: int = 12) -> dict[str, Any]:
    """Run streaming throughput, P95 latency, and tracemalloc O(N) memory benchmark."""
    pipeline = CocoonReelingPipeline(db_path=":memory:")
    try:
        report = pipeline.run_benchmark(items=items, batches=batches)
        out = report.to_dict()
        out["command"] = "bench"
        return out
    finally:
        pipeline.close()


def run_fault_replay(seed: int = 7) -> dict[str, Any]:
    """Verify five-mode parity, optimistic lock conflict, rollback isolation, and retraction."""
    pipeline = CocoonReelingPipeline(db_path=":memory:")
    try:
        report = pipeline.run_fault_replay(seed=seed)
        report["command"] = "fault-replay"
        return report
    finally:
        pipeline.close()


def _basin_view(report: dict[str, Any], basin_id: str) -> dict[str, Any]:
    for snap in report["basins"]:
        if snap["basin_id"] == basin_id:
            return snap
    raise KeyError(f"basin '{basin_id}' missing from grade report")


def _vec_delta(left: Sequence[float], right: Sequence[float]) -> float:
    return max((abs(a - b) for a, b in zip(left, right)), default=0.0)


def _snap_delta(left: dict[str, Any], right: dict[str, Any]) -> float:
    """Max absolute numeric delta between two serialized basin snapshots."""
    return max(
        _vec_delta(left["weights"], right["weights"]),
        _vec_delta(left["mean_gradients"], right["mean_gradients"]),
        abs(left["mean_loss"] - right["mean_loss"]),
        abs(left["clean_count"] - right["clean_count"]),
    )


def run_basin_replay(seed: int = 7) -> dict[str, Any]:
    """Replay mixed-length multi-basin arrivals with a late supplement and verify isolation.

    Scenario: three basins of unequal length arrive shuffled and interleaved; basin-02
    files a late supplementary batch afterwards. Checks that other basins' denier
    readouts never move, that per-basin streaming totals match per-basin whole-batch
    references exactly, that grading waits for laggards without blocking complete
    basins, and that a restart over the same WAL ledger reconciles.
    """
    tmpdir = tempfile.mkdtemp(prefix="cocoon-basin-replay-")
    db_path = os.path.join(tmpdir, "basin-ledger.db")
    try:
        rng = random.Random(seed)
        watermark = 1_700_000_000_000
        grading = GradingPolicy(
            min_clean_samples=30, expected_positions=2, late_grace_ms=500
        )

        def gen_basin(basin_id: str, count: int, seq_start: int, positions: tuple[str, ...]) -> list[ReelSample]:
            samples: list[ReelSample] = []
            for i in range(count):
                seq = seq_start + i
                ts = watermark - 3000 + (seq * 37) % 1500
                tension: float | None = 1_000_000.0 + 18.5 + rng.uniform(-2.4, 2.4)
                sericin: float | None = 0.24 + rng.uniform(-0.04, 0.04)
                denier_err: float | None = rng.uniform(-1.5, 1.5)
                slub = rng.uniform(-1.5, 2.2)
                broken = False
                padding = False
                if i > 0 and i % 17 == 0:
                    padding = True
                    tension = -9999.0
                elif i > 0 and i % 13 == 0:
                    broken = True
                samples.append(
                    ReelSample(
                        sample_id=f"{basin_id}-s{seq:05d}",
                        basin_id=basin_id,
                        position_id=positions[i % len(positions)],
                        event_ts_ms=ts,
                        sample_seq=seq,
                        tension_cn=tension,
                        sericin_ratio=sericin,
                        denier_error=denier_err,
                        slub_score=slub,
                        filament_broken=broken,
                        is_padding=padding,
                    )
                )
            return samples

        basin_01 = gen_basin("basin-01", 36, 0, ("pos-A", "pos-B"))
        basin_02_early = gen_basin("basin-02", 24, 1000, ("pos-C", "pos-D"))
        basin_02_late = gen_basin("basin-02", 16, 2000, ("pos-C", "pos-D"))
        basin_03 = gen_basin("basin-03", 12, 3000, ("pos-E",))

        pipeline = CocoonReelingPipeline(db_path=db_path, grading_policy=grading)
        try:
            phase1 = basin_01 + basin_02_early + basin_03
            rng.shuffle(phase1)
            quarter = (len(phase1) + 3) // 4
            for idx in range(4):
                chunk = phase1[idx * quarter : (idx + 1) * quarter]
                if chunk:
                    pipeline.ingest_batch(f"phase1-{idx}", chunk)

            report_p1 = pipeline.basin_grade_report()
            basin01_p1 = _basin_view(report_p1, "basin-01")
            basin03_p1 = _basin_view(report_p1, "basin-03")

            pipeline.ingest_batch("phase2-late-basin02", basin_02_late)
            report_p2 = pipeline.basin_grade_report()
            basin01_p2 = _basin_view(report_p2, "basin-01")
            basin03_p2 = _basin_view(report_p2, "basin-03")

            cross_basin_delta = max(
                _snap_delta(basin01_p1, basin01_p2),
                _snap_delta(basin03_p1, basin03_p2),
            )

            reference = CocoonReelingPipeline(db_path=":memory:", grading_policy=grading)
            try:
                reference.ingest_batch("ref-basin-01", basin_01)
                reference.ingest_batch("ref-basin-02", basin_02_early + basin_02_late)
                reference.ingest_batch("ref-basin-03", basin_03)
                ref_report = reference.basin_grade_report()
            finally:
                reference.close()

            whole_batch_delta = 0.0
            for basin_id in ("basin-01", "basin-02", "basin-03"):
                whole_batch_delta = max(
                    whole_batch_delta,
                    _snap_delta(_basin_view(report_p2, basin_id), _basin_view(ref_report, basin_id)),
                )
        finally:
            pipeline.close()

        restarted = CocoonReelingPipeline(db_path=db_path, grading_policy=grading)
        try:
            reconcile = restarted.reconcile_ledger()
            report_restart = restarted.basin_grade_report()
            restart_identical = report_restart["basins"] == report_p2["basins"]

            retract_res = restarted.retract_shard(
                "phase2-late-basin02", reason="late_duplicate_supplement"
            )
            report_retracted = restarted.basin_grade_report()

            ref_early = CocoonReelingPipeline(db_path=":memory:", grading_policy=grading)
            try:
                ref_early.ingest_batch("ref-early-basin-02", basin_02_early)
                early_view = _basin_view(ref_early.basin_grade_report(), "basin-02")
            finally:
                ref_early.close()

            retract_delta = _snap_delta(_basin_view(report_retracted, "basin-02"), early_view)
            reconcile_after_retract = restarted.reconcile_ledger()
        finally:
            restarted.close()

        readiness_ok = (
            set(report_p1["ready_basins"]) == {"basin-01"}
            and set(report_p1["waiting_basins"]) == {"basin-02", "basin-03"}
            and set(report_p2["ready_basins"]) == {"basin-01", "basin-02"}
            and set(report_p2["waiting_basins"]) == {"basin-03"}
        )
        all_passed = (
            cross_basin_delta == 0.0
            and whole_batch_delta <= 1e-12
            and retract_delta <= 1e-12
            and readiness_ok
            and reconcile["reconciled"]
            and reconcile["basin_reconciled"]
            and restart_identical
            and reconcile_after_retract["reconciled"]
            and reconcile_after_retract["basin_reconciled"]
            and not retract_res["deduplicated"]
        )
        return {
            "command": "basin-replay",
            "all_passed": all_passed,
            "phase1_ready_basins": report_p1["ready_basins"],
            "phase1_waiting_basins": report_p1["waiting_basins"],
            "phase2_ready_basins": report_p2["ready_basins"],
            "phase2_waiting_basins": report_p2["waiting_basins"],
            "cross_basin_isolation_delta": cross_basin_delta,
            "per_basin_vs_whole_batch_max_delta": whole_batch_delta,
            "retraction_realign_delta": retract_delta,
            "restart_reconciled": reconcile["reconciled"] and reconcile["basin_reconciled"],
            "restart_basin_max_abs_delta": reconcile["basin_max_abs_delta"],
            "restart_report_identical": restart_identical,
            "post_retract_reconciled": (
                reconcile_after_retract["reconciled"] and reconcile_after_retract["basin_reconciled"]
            ),
            "final_grades": {
                snap["basin_id"]: snap["grade"] for snap in report_p2["basins"]
            },
            "basin_report": report_p2,
        }
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for demo, bench, fault-replay, and serve commands."""
    parser = argparse.ArgumentParser(
        prog="cocoon-reel-accum",
        description="Silk reeling cocoon unwinding tension micro-batch gradient alignment CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run end-to-end silk reeling pipeline demo")
    p_demo.add_argument("--seed", type=int, default=42)
    p_demo.add_argument("--db", default=":memory:")

    p_bench = sub.add_parser("bench", help="Run throughput, P95, and memory scaling benchmark")
    p_bench.add_argument("--items", type=int, default=600)
    p_bench.add_argument("--batches", type=int, default=12)

    p_fault = sub.add_parser(
        "fault-replay",
        aliases=["fuzz"],
        help="Verify five-mode parity, lock conflict, rollback, and shard retraction",
    )
    p_fault.add_argument("--seed", type=int, default=7)

    p_basin = sub.add_parser(
        "basin-replay",
        help="Replay mixed-length multi-basin arrivals with late supplement and grading",
    )
    p_basin.add_argument("--seed", type=int, default=7)

    p_serve = sub.add_parser("serve", help="Start pure-stdlib ThreadingHTTPServer API")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--db", default=os.environ.get("REEL_LEDGER_DB", ":memory:"))

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning process exit status."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "demo":
        result = run_demo(seed=args.seed, db_path=args.db)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["five_mode_equivalent"] and result["reconciled"] else 1

    if args.command == "bench":
        result = run_bench(items=args.items, batches=args.batches)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["linear_memory_ok"] else 1

    if args.command in ("fault-replay", "fuzz"):
        result = run_fault_replay(seed=args.seed)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["all_passed"] else 1

    if args.command == "basin-replay":
        result = run_basin_replay(seed=args.seed)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["all_passed"] else 1

    if args.command == "serve":
        pipeline = CocoonReelingPipeline(db_path=args.db)
        server = create_http_server(args.host, args.port, pipeline)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            pipeline.close()
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
