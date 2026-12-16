#!/usr/bin/env python3
"""Normalize public accelerator reports without machine-specific filesystem paths."""
import argparse
import json
from pathlib import Path


def summarize(data, hardware, revision):
    cases = []
    for case in data["cases"]:
        searches = []
        for result in case["searches"]:
            searches.append({"backend": result["metrics"]["backend"], "makespan": result["schedule"]["makespan"], "weighted_tardiness": result["schedule"]["weighted_tardiness"], "metrics": result["metrics"], "history": result["history"]})
        controls = []
        for control in case.get("matched_wall_time_controls", []):
            result = control["result"]
            controls.append({"reference_backend": control["reference_backend"], "requested_time_limit_ms": control["requested_time_limit_ms"], "observed_process_wall_ns": control["observed_process_wall_ns"], "solver_elapsed_ms": result["elapsed_ms"], "threads": result["threads"], "restarts": result["restarts"], "makespan": result["schedule"]["makespan"], "weighted_tardiness": result["schedule"]["weighted_tardiness"], "status": result["status"], "evaluations": result["evaluations"], "gpu_minus_rust_makespan": control["gpu_minus_rust_makespan"]})
        cases.append({"name": case["name"], "operations": case["operations"], "problem_sha256": case["problem_snapshot"]["sha256"], "seed_sha256": case["seed_snapshot"]["sha256"], "seed_mode": case["seed_snapshot"]["mode"], "seed_makespan": case["rust_seed"]["schedule"]["makespan"], "rust_validated": case["independent_rust_validation"], "searches": searches, "matched_wall_time_controls": controls})
    return {"hardware": hardware, "source_revision": revision, "seed": data["seed"], "method": "Identical fixed seed/candidates for native CPU and GPU. Rust search limit is set from GPU elapsed time; actual process wall time and overruns are reported separately. Time-limited seed generation is not deterministic; saved snapshots are supplied.", "cases": cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--hardware", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = summarize(json.loads(args.report.read_text()), args.hardware, args.revision)
    report["problem_sha256_format"] = "JSON sort_keys=true, separators=comma/colon, newline suffix; seed SHA256 covers original file bytes"
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
