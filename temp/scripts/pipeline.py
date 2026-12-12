#!/usr/bin/env python3
"""Run the patched native AdaServe engine and preserve evidence for each run.

This is a learning/smoke harness. It never substitutes generated output, changes
the scheduler, claims a paper performance reproduction, or creates human reviews.
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import shlex
import signal
import statistics
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "temp" / "fixtures"
MODELS = ROOT / ".runtime" / "models"
NATIVE_MODELS = MODELS / "native-qwen3"
BINARY = Path(os.environ.get("ADASERVE_BINARY", str(ROOT / "build" / "inference" / "spec_infer" / "spec_infer"))).expanduser().resolve()
BUILD = BINARY.parents[2]
TARGET = "Qwen/Qwen3-8B"
DRAFT = "Qwen/Qwen3-0.6B"
EVENT_MARKER = "[ADASERVE_EVENT] "
EOS_IDS = {151643, 151645}
CORE_EVENTS = (
    "draft_speculate", "select_tree", "allocate_slo", "allocate_goodput",
    "target_verify", "request_complete", "slo_selected", "verified_tokens",
)
INITIAL_LATENCY = {
    "latency_ms": {"0": 0.0, "128": 50.0, "256": 80.0},
    "baseline_ms": 50.0,
    "draft_ms": 20.0,
    "scope": "Initial smoke parameters; these values are not measured performance.",
}


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def read_json(path: Path):
    return json.loads(path.read_text())


def save_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Every output is created once inside a unique run directory.
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def git_output(*args: str) -> str | None:
    result = subprocess.run(
        ["git", "-C", str(ROOT), *args], text=True, capture_output=True,
        check=False,
    )
    return result.stdout.strip() if result.returncode == 0 else None


def runtime_environment(gpu: str) -> dict[str, str]:
    env = os.environ.copy()
    directories = [
        BUILD,
        BUILD / "deps" / "legion" / "lib",
        ROOT / ".runtime" / "native-deps" / "nvidia" / "nccl" / "lib",
    ]
    if env.get("CUDNN_LIB_DIR"):
        directories.append(Path(env["CUDNN_LIB_DIR"]))
    for prefix in (ROOT / ".venv", Path(sys.base_prefix), Path("/root/miniconda3")):
        directories.extend(sorted(prefix.glob("lib/python*/site-packages/nvidia/cudnn/lib")))
    directories.append(Path(env.get("CUDA_HOME", "/usr/local/cuda")) / "lib64")
    paths = [str(path) for path in directories if path.is_dir()]
    paths.extend(path for path in env.get("LD_LIBRARY_PATH", "").split(":") if path)
    env["LD_LIBRARY_PATH"] = ":".join(dict.fromkeys(paths))
    env["CUDA_VISIBLE_DEVICES"] = gpu
    env["OMP_NUM_THREADS"] = env.get("OMP_NUM_THREADS", "4")
    return env


def validate_latency(value: dict) -> dict:
    for name in ("baseline_ms", "draft_ms"):
        number = float(value[name])
        if not math.isfinite(number) or number <= 0:
            raise ValueError(f"Invalid positive latency: {name}={number}")
    for key in ("0", "128", "256"):
        number = float(value["latency_ms"][key])
        if not math.isfinite(number) or number < 0 or (key != "0" and number == 0):
            raise ValueError(f"Invalid latency_ms[{key}]={number}")
    if float(value["latency_ms"]["0"]) != 0:
        raise ValueError("An empty batch must have zero latency")
    return value


def target_identity_is_expected() -> bool:
    config = read_json(MODELS / "Qwen3-8B" / "config.json")
    conversion = read_json(NATIVE_MODELS / "conversion-Qwen--Qwen3-8B.json")
    expected_config = {
        "architectures": ["Qwen3ForCausalLM"], "hidden_size": 4096,
        "num_hidden_layers": 36, "num_attention_heads": 32, "head_dim": 128,
    }
    return (all(config.get(key) == value for key, value in expected_config.items())
            and conversion.get("model_id") == TARGET
            and conversion.get("num_hidden_layers") == 36
            and conversion.get("head_dim") == 128)


def preflight(env: dict[str, str]) -> dict:
    from tokenizers import Tokenizer

    required = [
        BINARY, FIXTURES / "hf-qwen3-8b-reference.json",
        FIXTURES / "three_requests.json",
        MODELS / "Qwen3-8B" / "config.json",
    ]
    for slug in ("Qwen3-8B", "Qwen3-0.6B"):
        required.extend([
            MODELS / slug / "tokenizer.json",
            NATIVE_MODELS / "tokenizers" / "qwen" / slug.lower() / "tokenizer.json",
            NATIVE_MODELS / f"conversion-Qwen--{slug}.json",
        ])
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing local runtime files:\n" + "\n".join(missing))
    if not os.access(BINARY, os.X_OK):
        raise PermissionError(f"Native binary is not executable: {BINARY}")
    if not target_identity_is_expected():
        raise ValueError("The target config/conversion manifest does not describe the expected Qwen3-8B model")
    linked = subprocess.run(["ldd", str(BINARY)], env=env, text=True, capture_output=True)
    if linked.returncode != 0 or "not found" in linked.stdout + linked.stderr:
        raise RuntimeError("Native library lookup failed:\n" + linked.stdout + linked.stderr)
    core_libraries = {}
    for line in linked.stdout.splitlines():
        if "=>" not in line:
            continue
        name, resolved = line.split("=>", 1)
        name = name.strip()
        if name in {"libflexflow.so.1", "liblegion.so.1", "librealm.so.1"}:
            path = Path(resolved.strip().split(" (", 1)[0]).resolve()
            core_libraries[name] = {"path": str(path), "sha256": sha256(path)}
    if "libflexflow.so.1" not in core_libraries:
        raise RuntimeError("ldd did not identify the native libflexflow.so.1 library")
    # Loading a tokenizer does not initialize CUDA or run inference.
    Tokenizer.from_file(str(MODELS / "Qwen3-8B" / "tokenizer.json"))
    return {
        "checked_utc": now(), "project_root": str(ROOT),
        "python": sys.version, "python_executable": sys.executable,
        "platform": platform.platform(), "binary": str(BINARY),
        "binary_sha256": sha256(BINARY), "ldd": linked.stdout,
        "loaded_core_libraries": core_libraries,
        "source_commit": git_output("rev-parse", "HEAD"),
        "source_status": git_output("status", "--porcelain", "--untracked-files=no"),
        "source_diff_stat": git_output("diff", "--stat", "HEAD"),
        "upstream_provenance": read_json(ROOT / "temp" / "provenance" / "upstream.json")
                               if (ROOT / "temp" / "provenance" / "upstream.json").is_file() else None,
        "runtime_environment": {key: env[key] for key in
                                ("LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS")},
        "target_model": TARGET, "draft_model": DRAFT, "precision": "FP16",
        "tensor_parallelism": 1,
        "fixture_sha256": {path.name: sha256(path) for path in required
                           if path.parent == FIXTURES},
        "target_config_sha256": sha256(MODELS / "Qwen3-8B" / "config.json"),
        "target_conversion_sha256": sha256(NATIVE_MODELS / "conversion-Qwen--Qwen3-8B.json"),
    }


def prepare_inputs(stage: Path, mode: str, cap: int) -> list[dict]:
    from tokenizers import Tokenizer

    if mode == "reference":
        reference = read_json(FIXTURES / "hf-qwen3-8b-reference.json")
        rows = [{"prompt": reference["prompt"], "slo_ratio": 1.0, "emission_time_ms": 0.0}]
    else:
        rows = read_json(FIXTURES / "three_requests.json")
        if len(rows) != 3 or len({row["prompt"] for row in rows}) != 3:
            raise ValueError("Expected three distinct fixture prompts")
    tokenizers = []
    for slug in ("Qwen3-8B", "Qwen3-0.6B"):
        tokenizers.extend([
            Tokenizer.from_file(str(MODELS / slug / "tokenizer.json")),
            Tokenizer.from_file(str(NATIVE_MODELS / "tokenizers" / "qwen" / slug.lower() / "tokenizer.json")),
        ])
    tokenized = []
    for row in rows:
        ids = tokenizers[0].encode(row["prompt"], add_special_tokens=False).ids
        if any(tok.encode(row["prompt"], add_special_tokens=False).ids != ids for tok in tokenizers[1:]):
            raise ValueError("Source and exported target/draft tokenizer IDs differ")
        if mode == "reference" and ids != reference["input_tokens"]:
            raise ValueError("The reference prompt no longer has the expected input IDs")
        row["input_length"] = len(ids)
        row["output_length"] = cap
        tokenized.append({"prompt": row["prompt"], "input_tokens": ids,
                          "slo_ratio": row["slo_ratio"]})
    save_json(stage / "inputs.json", rows)
    save_json(stage / "tokenized_inputs.json", tokenized)
    return rows


def native_command(stage: Path, requests: int, cap: int, latency: dict) -> list[str]:
    validate_latency(latency)
    latency_map = ["3"]
    for key in ("0", "128", "256"):
        latency_map.extend([key, str(latency["latency_ms"][key])])
    return [
        str(BINARY), "-ll:gpu", "1", "-ll:cpu", "4", "-ll:util", "4",
        "-ll:fsize", os.environ.get("ADASERVE_GPU_MEM_MB", "50000"),
        "-ll:zsize", os.environ.get("ADASERVE_HOST_MEM_MB", "24000"),
        "-ll:csize", os.environ.get("ADASERVE_HOST_MEM_MB", "24000"),
        "-data-parallelism-degree", "1", "-tensor-parallelism-degree", "1",
        "-pipeline-parallelism-degree", "1", "-llm-model", TARGET,
        "-ssm-model", DRAFT, "-ssm-tp-degree", "1",
        "-cache-folder", str(NATIVE_MODELS), "-trace", str(stage / "inputs.json"),
        "-output-file", str(stage / "requests"),
        "--emission-file-path", str(stage / "emission.json"),
        "--no-special-tokens", "--verbose", "--eval-overhead-breakdown",
        "--max-requests-per-batch", str(requests), "--max-sequence-length", "512",
        "--max-output-length", str(cap), "--max-tokens-per-batch", "256",
        "--max-tokens-per-ssm-batch", "256", "--max-tokens-per-prefilling-batch", "256",
        "--max-tree-depth", "3", "--min-tree-depth", "2", "--max-tree-width", "3",
        "--chunked-prefill", "--chunk-size", "256", "--spec-batch-size", "128",
        "--chunked-prefill-buffer-size", "128", "--max-tokens-per-ssm-spec-batch", "128",
        "--baseline-latency-ms", str(latency["baseline_ms"]),
        "--ssm-spec-latency-ms", str(latency["draft_ms"]),
        "--llm-verify-latency-ms", str(latency["latency_ms"]["128"]),
        "--batch-size-2-latency-ms", *latency_map,
    ]


def run_native(stage: Path, mode: str, cap: int, latency: dict,
               env: dict[str, str], timeout: float, dry_run: bool) -> int | None:
    stage.mkdir(exist_ok=False)
    rows = prepare_inputs(stage, mode, cap)
    save_json(stage / "latency_config.json", latency)
    command = native_command(stage, len(rows), cap, latency)
    save_json(stage / "command.json", {"argv": command, "cwd": str(ROOT)})
    (stage / "command.txt").write_text(shlex.join(command) + "\n")
    if dry_run:
        return None
    print(f"[{stage.name}] Running native engine; log: {stage / 'native.log'}", flush=True)
    started = now()
    start = time.monotonic()
    code = 127
    error = None
    process = None
    with (stage / "native.log").open("xb") as log:
        try:
            process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log,
                                       stderr=subprocess.STDOUT, start_new_session=True)
            code = process.wait(timeout=timeout)
        except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
            code = 124 if isinstance(exc, subprocess.TimeoutExpired) else 130
            error = "native_timeout" if code == 124 else "interrupted"
            if process is not None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
        except OSError as exc:
            error = str(exc)
            log.write((error + "\n").encode())
    (stage / "exitcode").write_text(str(code) + "\n")
    save_json(stage / "process_timing.json", {
        "started_utc": started, "finished_utc": now(),
        "wall_seconds": time.monotonic() - start, "exit_code": code, "error": error,
        "scope": "Native process including model loading; GPU lock queue time excluded.",
    })
    if code != 0:
        save_json(stage / "summary.json", {"machine_status": "failed", "exit_code": code, "error": error})
        raise RuntimeError(f"{stage.name}: native process exited {code}; see {stage / 'native.log'}")
    return code


def parse_events(stage: Path) -> tuple[str, list[dict], list[dict]]:
    text = (stage / "native.log").read_text(errors="replace")
    events, malformed = [], []
    for number, line in enumerate(text.splitlines(), 1):
        if EVENT_MARKER not in line:
            continue
        payload = line.split(EVENT_MARKER, 1)[1]
        try:
            event = json.loads(payload)
            if not isinstance(event, dict) or not isinstance(event.get("event"), str):
                raise ValueError("event must be an object with an event name")
            events.append(event)
        except (json.JSONDecodeError, ValueError) as exc:
            malformed.append({"line": number, "error": str(exc), "payload": payload})
    save_json(stage / "events.json", events)
    save_json(stage / "malformed_events.json", malformed)
    return text, events, malformed


def check_reference(stage: Path) -> dict:
    reference = read_json(FIXTURES / "hf-qwen3-8b-reference.json")
    outputs = read_json(stage / "requests.json")
    text, events, malformed = parse_events(stage)
    completed = [event for event in events if event["event"] == "request_complete"]
    expected = reference["generated_tokens"]
    expected_ends_with_eos = bool(expected) and expected[-1] in EOS_IDS
    # AdaServe removes exactly the terminal EOS from output_tokens.
    expected_content = expected[:-1] if expected_ends_with_eos else expected
    output = outputs[0] if len(outputs) == 1 else {}
    checks = {
        "exit_zero": int((stage / "exitcode").read_text()) == 0,
        "one_output": len(outputs) == 1,
        "same_prompt_and_ids": output.get("input_text") == reference["prompt"]
                               and output.get("input_tokens") == reference["input_tokens"],
        "expected_reference_has_terminal_eos": expected_ends_with_eos,
        "exact_greedy_token_match": output.get("output_tokens") == expected_content,
        "one_matching_completion": len(completed) == 1
                                   and completed[0].get("guid") == output.get("guid"),
        "native_terminated_at_eos": len(completed) == 1 and completed[0].get("eos") is True,
        "completion_token_count_matches": len(completed) == 1
                                          and completed[0].get("output_tokens") == len(output.get("output_tokens", [])),
        "native_target_steps_positive": output.get("decoding_steps", 0) > 0,
        "no_malformed_events": not malformed,
        "clean_native_shutdown": "----------inference finished--------------" in text,
    }
    result = {
        "machine_status": "passed" if all(checks.values()) else "failed", "checks": checks,
        "reference_backend": "Previously recorded Hugging Face eager FP16 on A800",
        "reference_fixture_sha256": sha256(FIXTURES / "hf-qwen3-8b-reference.json"),
        "expected_generated_tokens_including_eos": expected,
        "native_generated_tokens": output.get("output_tokens"), "completion_events": completed,
        "eos_policy": "Remove only the single terminal HF EOS, then compare the entire token sequence.",
        "scope": "One short greedy input; no claim of general numerical equivalence. HF is not rerun here.",
    }
    save_json(stage / "summary.json", result)
    if result["machine_status"] != "passed":
        raise RuntimeError(f"Reference validation failed: {stage / 'summary.json'}")
    return result


def check_three(stage: Path, reference: dict, require_eos: bool, cap: int) -> dict:
    from tokenizers import Tokenizer

    text, events, malformed = parse_events(stage)
    outputs = read_json(stage / "requests.json")
    trace = read_json(stage / "tokenized_inputs.json")
    expected = {row["prompt"]: row for row in trace}
    counts = collections.Counter(event["event"] for event in events)
    completed = [event for event in events if event["event"] == "request_complete"]
    guids = [row["guid"] for row in outputs]
    completion_counts = collections.Counter(event.get("guid") for event in completed)
    tokenizer = Tokenizer.from_file(str(MODELS / "Qwen3-8B" / "tokenizer.json"))
    for row in outputs:
        row["generated_text"] = tokenizer.decode(row["output_tokens"], skip_special_tokens=True)
    evidence = {}
    for guid in guids:
        own = [event for event in events if event.get("guid") == guid]
        evidence[str(guid)] = {
            "slo_selection_events": sum(event["event"] == "slo_selected" for event in own),
            "slo_selected_tokens": sum(event["selected_tokens"] for event in own if event["event"] == "slo_selected"),
            "verified_committed_tokens": sum(event["committed_tokens"] for event in own if event["event"] == "verified_tokens"),
            "max_committed_in_one_step": max([event["committed_tokens"] for event in own if event["event"] == "verified_tokens"] + [0]),
        }
    exact_trace = (len(outputs) == len(expected) == 3
                   and {row["input_text"] for row in outputs} == set(expected)
                   and all(row["slo_ratio"] == expected[row["input_text"]]["slo_ratio"]
                           and row["input_tokens"] == expected[row["input_text"]]["input_tokens"]
                           for row in outputs))
    unique_completion = len(completed) == 3 and completion_counts == collections.Counter(guids)
    output_by_guid = {row["guid"]: row for row in outputs}
    # The first 14 checks preserve the previous validation's intent.
    checks = {
        "exit_zero": int((stage / "exitcode").read_text()) == 0,
        "three_outputs_and_unique_guids": len(outputs) == 3 and len(set(guids)) == 3,
        "requests_match_exact_trace_slo_and_token_ids": exact_trace,
        "nonempty_generated_tokens": all(row["output_tokens"] and row["generated_text"].strip() for row in outputs),
        "all_core_stages_observed": all(counts[name] > 0 for name in CORE_EVENTS),
        "three_completed_requests_exactly_once": unique_completion,
        "each_request_has_draft_and_target_steps": len(completed) == 3
                                                  and all(event.get("llm_steps", 0) > 0 and event.get("ssm_steps", 0) > 0 for event in completed),
        "slo_selection_chose_real_tokens": sum(row["slo_selected_tokens"] for row in evidence.values()) > 0,
        "each_request_has_slo_selection": len(evidence) == 3 and all(row["slo_selection_events"] > 0 for row in evidence.values()),
        "each_request_has_verified_commit": len(evidence) == 3 and all(row["max_committed_in_one_step"] >= 2 for row in evidence.values()),
        "at_least_one_draft_token_accepted": any(row["max_committed_in_one_step"] >= 3 for row in evidence.values()),
        "clean_native_shutdown": "----------inference finished--------------" in text,
        "qwen3_8b_greedy_reference_match": reference.get("machine_status") == "passed",
        "model_config_is_qwen3_8b": target_identity_is_expected(),
        "no_malformed_events": not malformed,
        "completion_token_counts_match": unique_completion and all(
            event.get("output_tokens") == len(output_by_guid[event["guid"]]["output_tokens"])
            for event in completed),
        "no_eos_left_in_native_outputs": all(not EOS_IDS.intersection(row["output_tokens"]) for row in outputs),
        "termination_matches_stage_policy": unique_completion and all(
            event.get("eos") is True if require_eos else
            (event.get("eos") is True or
             (event.get("eos") is False and len(output_by_guid[event["guid"]]["output_tokens"]) >= cap))
            for event in completed),
        "slo_outcomes_are_boolean": len(completed) == 3
                                    and all(isinstance(event.get("slo_attained"), bool) for event in completed),
    }
    attained = sum(event.get("slo_attained") is True for event in completed)
    result = {
        "machine_status": "passed" if all(checks.values()) else "failed", "checks": checks,
        "event_counts": dict(counts), "malformed_event_count": len(malformed),
        "per_request_event_evidence": evidence, "requests": outputs,
        "completion_evidence": completed,
        "termination_policy": "Every request must reach EOS" if require_eos else
                              "Calibration only: EOS or reaching the 64-token cap is allowed",
        "slo": {"attained_requests": attained, "completed_requests": len(completed),
                "attainment_rate": attained / len(completed) if completed else None,
                "required_to_pass": False,
                "interpretation": "SLO execution is checked; SLO satisfaction is an observed result, not a pass condition."},
        "log_sha256": sha256(stage / "native.log"),
        "manual_review": {"status": "not_performed", "passed": None},
        "scope": "Three native requests validate the execution path. No paper-scale performance or general model-equivalence claim.",
    }
    save_json(stage / "summary.json", result)
    lines = ["# Generated outputs", "", "Machine output only; human review has not been performed.", ""]
    for row in outputs:
        lines.extend([f"## Request {row['guid']} · SLO ratio {row['slo_ratio']}", "", row["generated_text"], ""])
    (stage / "generated_outputs.md").write_text("\n".join(lines))
    if result["machine_status"] != "passed":
        raise RuntimeError(f"{stage.name} validation failed: {stage / 'summary.json'}")
    return result


def calibrate(stage: Path, output: Path) -> dict:
    events = read_json(stage / "events.json")
    groups = collections.defaultdict(list)
    for event in events:
        if event["event"] == "target_verify" and event.get("tokens", 0) > 0:
            elapsed = float(event["elapsed_ms"])
            if not math.isfinite(elapsed) or elapsed <= 0:
                raise ValueError("Invalid target verification timing")
            groups[int(math.ceil(event["tokens"] / 128) * 128)].append(elapsed)
    draft, header = [], None
    for line in (stage / "native.log").read_text(errors="replace").splitlines():
        if not line.startswith("| "):
            continue
        values = [value.strip() for value in line.strip().strip("|").split("|")]
        if "SSM.Lat" in values and "SSM.Stp" in values:
            header = values
        elif header and values[0].isdigit() and len(values) == len(header):
            row = dict(zip(header, values))
            try:
                steps, elapsed = float(row["SSM.Stp"]), float(row["SSM.Lat"])
                if steps > 0 and elapsed > 0 and math.isfinite(elapsed):
                    draft.append(elapsed / steps * 3)
            except ValueError:
                pass
    if not groups or not draft:
        raise ValueError("Calibration requires measured target and draft timings")
    latencies, provenance = {"0": 0.0}, {"0": {"kind": "empty_batch"}}
    for size in (128, 256):
        if groups[size]:
            latencies[str(size)] = round(max(0.1, statistics.median(groups[size])), 4)
            provenance[str(size)] = {"kind": "measured_median", "samples": len(groups[size]), "observed_ms": groups[size]}
        else:
            nearest = min((key for key, values in groups.items() if values), key=lambda key: abs(key - size))
            latencies[str(size)] = round(max(0.1, statistics.median(groups[nearest]) * size / nearest), 4)
            provenance[str(size)] = {"kind": "linear_extrapolation_for_unobserved_bin", "from_bin": nearest}
    result = validate_latency({
        "latency_ms": latencies, "baseline_ms": latencies["128"],
        "draft_ms": round(statistics.median(draft), 4), "source_log": str(stage / "native.log"),
        "provenance": provenance,
        "scope": "Three-request smoke calibration. The SLO reference is target verification latency, not an independently measured autoregressive baseline. Unobserved bins are explicitly extrapolated.",
    })
    save_json(output, result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("pipeline", "smoke"))
    parser.add_argument("--dry-run", action="store_true", help="Check local runtime and save planned commands; do not run GPU inference")
    parser.add_argument("--latency-config", type=Path, help="Use an existing table for standalone smoke; full pipeline always recalibrates")
    parser.add_argument("--gpu", default=os.environ.get("CUDA_VISIBLE_DEVICES", "0"))
    parser.add_argument("--timeout-seconds", type=float, default=1800, help="Timeout for each native process")
    parser.add_argument("--run-label", help="Optional label appended to the unique run ID")
    args = parser.parse_args()
    if args.timeout_seconds <= 0:
        parser.error("--timeout-seconds must be positive")
    if args.mode == "pipeline" and args.latency_config:
        parser.error("--latency-config is only for standalone smoke")
    label = args.run_label or args.mode
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,48}", label):
        parser.error("--run-label must contain 1–48 letters, digits, dots, underscores or hyphens")
    run_id = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ") + "-" + label + "-" + uuid.uuid4().hex[:8]
    run = ROOT / "temp" / "runs" / run_id
    run.mkdir(parents=True, exist_ok=False)
    print(f"Run directory: {run}", flush=True)
    summary = {"machine_status": "failed", "mode": args.mode, "started_utc": now(),
               "run_directory": str(run), "manual_review": {"status": "not_performed", "passed": None}}
    lock_handle = None
    try:
        env = runtime_environment(args.gpu)
        environment = preflight(env)
        save_json(run / "environment.json", environment)
        latency = validate_latency(read_json(args.latency_config)) if args.latency_config else INITIAL_LATENCY
        save_json(run / "initial_latency.json", latency)
        lock_path = Path(os.environ.get("ADASERVE_GPU_LOCK", str(ROOT.parent / ".gpu-validation.lock")))
        summary["gpu_lock"] = str(lock_path)
        if not args.dry_run:
            lock_path.parent.mkdir(parents=True, exist_ok=True)
            lock_handle = lock_path.open("a+")
            print(f"Waiting for GPU lock: {lock_path}", flush=True)
            waiting = time.monotonic()
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
            summary["gpu_lock_wait_seconds"] = time.monotonic() - waiting
        reference_stage = run / "reference"
        run_native(reference_stage, "reference", 8, INITIAL_LATENCY, env, args.timeout_seconds, args.dry_run)
        reference = None if args.dry_run else check_reference(reference_stage)
        if args.mode == "pipeline":
            calibration_stage = run / "calibration"
            run_native(calibration_stage, "three", 64, INITIAL_LATENCY, env, args.timeout_seconds, args.dry_run)
            if not args.dry_run:
                check_three(calibration_stage, reference, require_eos=False, cap=64)
                latency = calibrate(calibration_stage, run / "calibrated_latency.json")
        final_stage = run / "final"
        run_native(final_stage, "three", 256, latency, env, args.timeout_seconds, args.dry_run)
        if args.dry_run:
            summary.update({"machine_status": "not_run", "dry_run": True,
                            "note": "Only local files, tokenizer IDs and shared-library resolution were checked. Final latency values in this plan are provisional; pipeline replaces them after calibration."})
        else:
            final = check_three(final_stage, reference, require_eos=True, cap=256)
            summary.update({"machine_status": "passed", "checks": final["checks"],
                            "slo": final["slo"], "reference_summary": str(reference_stage / "summary.json"),
                            "final_summary": str(final_stage / "summary.json"),
                            "scope": final["scope"]})
    except (Exception, KeyboardInterrupt) as exc:
        summary["error"] = f"{type(exc).__name__}: {exc}"
        print(summary["error"], file=sys.stderr, flush=True)
    finally:
        if lock_handle is not None:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)
            lock_handle.close()
        summary["finished_utc"] = now()
        save_json(run / "summary.json", summary)
    print(json.dumps({"machine_status": summary["machine_status"],
                      "summary": str(run / "summary.json"), "slo": summary.get("slo")}, ensure_ascii=False), flush=True)
    return 0 if summary["machine_status"] in ("passed", "not_run") else 1


if __name__ == "__main__":
    raise SystemExit(main())
