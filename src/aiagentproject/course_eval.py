"""课程完整评测与筛选评测的共用入口。"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from threading import Lock

BATCH_MODULE = "a3_dual_arm_sim.workflows.benchmark_cookie_batch_cli"
PROTOCOL = "course-v1"
FULL = "course-140-v1"
SCREEN = "course-screen-v1"
PLAN_FIELDS = ("protocol", "assessment_plan", "policy", "seed_start", "protocol_source_sha256")
CASE_FIELDS = ("task", "profile", "group", "episodes_requested", "max_steps")


def _protocol_hashes():
    from a3_dual_arm_sim.paths import resource_root
    from a3_dual_arm_sim.workflows import course_benchmark_cli

    raw = course_benchmark_cli._source_hashes()
    package = Path(course_benchmark_cli.__file__).resolve().parents[1]
    # Accept Windows checkouts of the same protocol sources.
    portable = {}
    for name in raw:
        root = resource_root() if name.startswith("configs/") else package
        content = (root / name).read_bytes().replace(b"\r\n", b"\n")
        portable[name] = hashlib.sha256(content).hexdigest()
    return raw, portable


def _case_specs(assessment):
    from a3_dual_arm_sim.workflows.course_benchmark_cli import build_course_schedule
    from a3_dual_arm_sim.workflows.course_protocol import course_max_steps

    if assessment not in (FULL, SCREEN):
        raise ValueError(f"未知评测计划 {assessment!r}")
    schedule, _, _ = build_course_schedule()
    tasks = {}
    for case in schedule:
        count = case["episodes"]
        if assessment == SCREEN:
            count = 2 if case["profile"] == "basic" else 1
        tasks[case["id"]] = {
            "task": case["task"],
            "profile": case["profile"],
            "group": case["group"],
            "episodes_requested": count,
            "max_steps": course_max_steps(case["task"]),
        }
    return tasks


def make_plan(mode, policy, seed_start=20000, *, tasks=None):
    assessment = {"full": FULL, "screen": SCREEN}[mode]
    cases = _case_specs(assessment)
    plan = {
        "protocol": PROTOCOL,
        "assessment_plan": assessment,
        "is_standard_assessment": assessment == FULL,
        "policy": policy,
        "seed_start": seed_start,
        "protocol_source_sha256": _protocol_hashes()[1],
        "tasks": cases,
    }
    if tasks is not None:
        if assessment != SCREEN or not tasks:
            raise ValueError("--tasks 只接受筛选计划中至少一个任务 ID")
        selected = set(tasks)
        unknown = selected - {spec["task"] for spec in cases.values()}
        if unknown:
            raise ValueError(f"未知任务 ID {', '.join(sorted(unknown))}")
        plan["selected_tasks"] = sorted(selected)
        plan["tasks"] = {case: spec for case, spec in cases.items() if spec["task"] in selected}
    _check_plan_inputs(plan)
    return plan


def _check_plan_inputs(plan):
    if plan["protocol"] != PROTOCOL:
        raise ValueError(f"评测协议必须为 {PROTOCOL}")
    if not isinstance(plan["policy"], str) or not plan["policy"].strip():
        raise ValueError("评测计划缺少策略")
    if type(plan["seed_start"]) is not int or plan["seed_start"] < 0:
        raise ValueError("seed_start 必须为非负整数")


def _validate_plan(plan):
    _check_plan_inputs(plan)
    raw, portable = _protocol_hashes()
    if plan["protocol_source_sha256"] not in (raw, portable):
        raise ValueError("评测计划与当前协议源码 SHA256 不一致")
    expected = _case_specs(plan["assessment_plan"])
    if "selected_tasks" in plan:
        selected = plan["selected_tasks"]
        valid = {spec["task"] for spec in expected.values()}
        if (
            plan["assessment_plan"] != SCREEN
            or not isinstance(selected, list)
            or not selected
            or not set(selected) <= valid
        ):
            raise ValueError("筛选计划的 selected_tasks 无效")
        expected = {case: spec for case, spec in expected.items() if spec["task"] in selected}
    if plan["tasks"].keys() != expected.keys():
        raise ValueError("评测计划的组合与课程矩阵不符")
    for case, spec in plan["tasks"].items():
        _check_fields(expected[case], spec, CASE_FIELDS, case)
    return raw


def _unique_object(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"JSON 键重复 {key!r}")
        result[key] = value
    return result


def _read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=_unique_object)
    except ValueError as exc:
        raise ValueError(f"{path}：{exc}") from exc


def _json_text(data):
    return json.dumps(data, ensure_ascii=False, indent=2) + "\n"


def _write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False
        ) as tmp:
            temp_path = Path(tmp.name)
            tmp.write(_json_text(data))
        temp_path.replace(path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def _check_fields(expected, actual, fields, label):
    for field in fields:
        if field not in actual or actual[field] != expected[field]:
            raise ValueError(f"{label} 的 {field} 与计划不一致")


def _expected_seeds(plan, spec):
    return set(range(plan["seed_start"], plan["seed_start"] + spec["episodes_requested"]))


def _episodes(case, spec, allowed):
    completed = {}
    for row in spec.get("episodes", []):
        seed = row["seed"]
        if type(seed) is not int or seed not in allowed:
            raise ValueError(f"{case} 含计划外种子 {seed!r}")
        if seed in completed:
            raise ValueError(f"{case} 种子重复 {seed}")
        if type(row["success"]) is not bool:
            raise ValueError(f"{case} 种子 {seed} 的 success 必须为布尔值")
        steps = row["steps"]
        if type(steps) is not int or not 0 < steps <= spec["max_steps"]:
            raise ValueError(f"{case} 种子 {seed} 的步数超出协议范围")
        for value in (row["score"], row.get("cookies_in_target", row["score"])):
            if type(value) is not int or value < 0:
                raise ValueError(f"{case} 种子 {seed} 的入盒数或得分无效")
        completed[seed] = row
    return completed


def _report_cases(report):
    _check_plan_inputs(report)
    for case, spec in report["tasks"].items():
        task, profile, group = (spec[name] for name in ("task", "profile", "group"))
        expected_id = f"{task}@{profile}" if group == "standard" else task
        if case != expected_id or group not in ("standard", "expanded", "bonus"):
            raise ValueError(f"无效组合 {case}")
        if group != "standard" and profile != "basic":
            raise ValueError(f"{case} 的 profile 必须为 basic")
        yield case, spec, _episodes(case, spec, _expected_seeds(report, spec))


def _missing_seeds(plan, report):
    _check_fields(plan, report, PLAN_FIELDS, "报告")
    tasks = report["tasks"]
    extra = tasks.keys() - plan["tasks"].keys()
    if extra:
        raise ValueError(f"报告含计划外组合 {', '.join(sorted(extra))}")
    missing = {}
    for case, spec in plan["tasks"].items():
        allowed = _expected_seeds(plan, spec)
        if case in tasks:
            _check_fields(spec, tasks[case], CASE_FIELDS, case)
            allowed -= _episodes(case, tasks[case], allowed).keys()
        if allowed:
            missing[case] = sorted(allowed)
    return missing


def verify_report(plan, report):
    _validate_plan(plan)
    missing = _missing_seeds(plan, report)
    if missing:
        detail = "; ".join(f"{case} {seeds}" for case, seeds in missing.items())
        raise ValueError(f"缺失组合或种子 {detail}")


def _read_run(directory, plan):
    tasks = {}
    for path in sorted((directory / "cases").glob("*.json")):
        record = _read_json(path)
        _check_fields(plan, record, PLAN_FIELDS, path.name)
        tasks[path.stem] = record
    return {**plan, "tasks": tasks}


def read_report(path):
    if path.is_file():
        return _read_json(path)
    official = path / "report.json"
    if official.is_file():
        return _read_json(official)
    plan = _read_json(path / "plan.json")
    report = _read_run(path, plan)
    _missing_seeds(plan, report)
    report["tasks"] = {
        case: report["tasks"].get(case, spec) for case, spec in plan["tasks"].items()
    }
    return report


def _run_seed(plan, spec, seed, raw_hashes):
    with TemporaryDirectory(prefix="course-eval-") as temp:
        output = Path(temp) / "episode.json"
        command = [
            sys.executable,
            "-m",
            BATCH_MODULE,
            "--protocol",
            PROTOCOL,
            "--task",
            spec["task"],
            "--profile",
            spec["profile"],
            "--policy",
            plan["policy"],
            "--episodes",
            "1",
            "--seed-start",
            str(seed),
            "--workers",
            "1",
            "--output",
            str(output),
        ]
        subprocess.run(command, check=True)
        result = _read_json(output)
    expected = {
        "protocol": PROTOCOL,
        "policy": plan["policy"],
        "task": spec["task"],
        "profile": spec["profile"],
        "max_steps": spec["max_steps"],
        "seed_start": seed,
        "episodes": 1,
    }
    meta = result["run"]
    _check_fields(expected, meta, expected, f"{spec['task']} 种子 {seed}")
    batch_hashes = {
        name.replace("\\", "/"): digest
        for name, digest in meta["scenario_protocol"]["source_sha256"].items()
    }
    common = raw_hashes.keys() & batch_hashes.keys()
    if (
        meta["protocol_sources_changed_during_run"] is not False
        or not common
        or any(raw_hashes[name] != batch_hashes[name] for name in common)
    ):
        raise ValueError(f"{spec['task']} 种子 {seed} 的协议源码 SHA256 不一致")
    rows = _episodes(spec["task"], {**spec, "episodes": result["episodes"]}, {seed})
    if seed not in rows:
        raise ValueError(f"{spec['task']} 缺失种子 {seed}")
    return rows[seed]


def _lock_run(handle):
    # 进程退出后由系统释放锁，避免两个续跑进程覆盖彼此的组合结果。
    try:
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        raise ValueError("无法锁定输出目录，请检查是否已有评测进程在写入") from exc


def run_plan(plan, directory, workers=1):
    raw_hashes = _validate_plan(plan)
    if workers < 1:
        raise ValueError("workers 必须为正整数")
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".run.lock").open("a+b") as lock:
        _lock_run(lock)
        _run_cases(plan, directory, workers, raw_hashes)


def _run_cases(plan, directory, workers, raw_hashes):
    plan_path = directory / "plan.json"
    if (directory / "report.json").exists():
        raise ValueError("该目录已有助教报告，请为本次 run 指定独立目录")
    if plan_path.exists():
        saved = _read_json(plan_path)
        _check_fields(plan, saved, PLAN_FIELDS + ("tasks",), "输出目录中的计划")
    report = _read_run(directory, plan)
    missing = _missing_seeds(plan, report)
    if not plan_path.exists():
        _write_json(plan_path, plan)

    pool = ThreadPoolExecutor(max_workers=workers)
    try:
        for case, seeds in missing.items():
            path = directory / "cases" / f"{case}.json"
            completed = report["tasks"].get(case, {}).get("episodes", []).copy()
            _run_case(pool, plan, path, seeds, completed, raw_hashes)
    finally:
        pool.shutdown(cancel_futures=True)


def _run_case(pool, plan, path, seeds, completed, raw_hashes):
    case = path.stem
    spec = plan["tasks"][case]
    record = {**{field: plan[field] for field in PLAN_FIELDS}, **spec}
    write_lock = Lock()

    def run_and_save(seed):
        row = _run_seed(plan, spec, seed, raw_hashes)
        with write_lock:
            if _protocol_hashes()[0] != raw_hashes:
                raise ValueError("评测期间协议源码发生变化")
            rows = sorted([*completed, row], key=lambda episode: episode["seed"])
            _write_json(path, {**record, "episodes": rows})
            completed[:] = rows

    futures = {pool.submit(run_and_save, seed): seed for seed in seeds}
    errors = []
    for future in as_completed(futures):
        try:
            future.result()
        except (KeyError, OSError, ValueError, subprocess.CalledProcessError) as exc:
            errors.append(f"{futures[future]} ({exc})")
    if errors:
        raise ValueError(f"{case} 未完成种子 {', '.join(errors)}")


def _outcome(row):
    reason = "success" if row["success"] else row.get("failure_reason") or "unknown"
    return {
        "success": row["success"],
        "score": row["score"],
        "cookies_in_target": row.get("cookies_in_target", row["score"]),
        "steps": row["steps"],
        "termination_reason": reason,
    }


def _metrics(expected, rows):
    outcomes = [_outcome(row) for row in rows]
    completed = len(outcomes)
    return {
        "expected": expected,
        "completed": completed,
        "successes": sum(row["success"] for row in outcomes),
        "positive_rounds": sum(row["score"] > 0 for row in outcomes),
        "mean_cookies_in_target": (
            sum(row["cookies_in_target"] for row in outcomes) / completed if completed else None
        ),
        "mean_steps": sum(row["steps"] for row in outcomes) / completed if completed else None,
        "termination_reasons": dict(
            sorted(Counter(row["termination_reason"] for row in outcomes).items())
        ),
    }


def summarize(report):
    cases, tasks = {}, {}
    rows_by_task = defaultdict(list)
    rows_by_group = defaultdict(list)
    expected_by_task = Counter()
    expected_by_group = Counter()
    for case, spec, episodes in _report_cases(report):
        rows = list(episodes.values())
        task = spec["task"]
        group = "bonus" if spec["group"] == "bonus" else "base"
        expected = spec["episodes_requested"]
        cases[case] = _metrics(expected, rows)
        rows_by_task[task].extend(rows)
        rows_by_group[group].extend(rows)
        expected_by_task[task] += expected
        expected_by_group[group] += expected
    for task, rows in rows_by_task.items():
        tasks[task] = _metrics(expected_by_task[task], rows)
    groups = {
        group: _metrics(expected_by_group[group], rows_by_group[group])
        for group in ("base", "bonus")
    }
    all_rows = rows_by_group["base"] + rows_by_group["bonus"]
    groups["total"] = _metrics(expected_by_group.total(), all_rows)
    return {"policy": report["policy"], "summary": groups, "tasks": tasks, "cases": cases}


def _paired_rows(report):
    return {
        (case, seed): (spec["task"], _outcome(row))
        for case, spec, episodes in _report_cases(report)
        for seed, row in episodes.items()
    }


def _round_rank(outcome):
    return outcome["success"], outcome["cookies_in_target"]


def compare_reports(left, right):
    for field in ("protocol", "protocol_source_sha256"):
        if not left[field] or left[field] != right[field]:
            raise ValueError(f"两份报告的 {field} 不一致")
    a, b = _paired_rows(left), _paired_rows(right)
    task_names = {spec["task"] for report in (left, right) for spec in report["tasks"].values()}
    tasks = {
        task: {
            "paired": 0,
            "success_delta": 0,
            "cookies_delta": 0,
            "wins": 0,
            "ties": 0,
            "losses": 0,
        }
        for task in sorted(task_names)
    }
    differences = []
    for case, seed in sorted(a.keys() | b.keys()):
        item_a, item_b = a.get((case, seed)), b.get((case, seed))
        if item_a is None or item_b is None:
            differences.append(
                {
                    "case": case,
                    "seed": seed,
                    "left": item_a[1] if item_a else None,
                    "right": item_b[1] if item_b else None,
                }
            )
            continue
        task, x = item_a
        _, y = item_b
        totals = tasks[task]
        totals["paired"] += 1
        totals["success_delta"] += x["success"] - y["success"]
        totals["cookies_delta"] += x["cookies_in_target"] - y["cookies_in_target"]
        totals["wins"] += _round_rank(x) > _round_rank(y)
        totals["ties"] += _round_rank(x) == _round_rank(y)
        totals["losses"] += _round_rank(x) < _round_rank(y)
        if x != y:
            differences.append({"case": case, "seed": seed, "left": x, "right": y})
    return {
        "left_policy": left["policy"],
        "right_policy": right["policy"],
        "tasks": tasks,
        "left_only": len(a.keys() - b.keys()),
        "right_only": len(b.keys() - a.keys()),
        "differences": differences,
    }


def _markdown_row(*values):
    cells = [str(value).replace("|", r"\|").replace("\n", " ") for value in values]
    return "| " + " | ".join(cells) + " |"


def table_markdown(table):
    lines = [
        f"# Course results — {table['policy']}",
        "",
        (
            "| Group / task | Strict successes | Completed / planned | Positive rounds | "
            "Mean in target | Mean steps | Termination reasons |"
        ),
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for label, row in (*table["summary"].items(), *table["tasks"].items()):
        reasons = ", ".join(
            f"{reason} ({count})" for reason, count in row["termination_reasons"].items()
        )
        means = [
            "—" if value is None else f"{value:.2f}"
            for value in (row["mean_cookies_in_target"], row["mean_steps"])
        ]
        lines.append(
            _markdown_row(
                label,
                f"{row['successes']}/{row['completed']}",
                f"{row['completed']}/{row['expected']}",
                row["positive_rounds"],
                *means,
                reasons or "—",
            )
        )
    return "\n".join(lines) + "\n"


def compare_markdown(report):
    lines = [
        f"# {report['left_policy']} vs {report['right_policy']}",
        "",
        f"Unpaired rounds: left {report['left_only']}, right {report['right_only']}.",
        "",
        "| Task | Paired | Strict success Δ | Cookies in target Δ | W / T / L |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for task, row in report["tasks"].items():
        lines.append(
            _markdown_row(
                task,
                row["paired"],
                row["success_delta"],
                row["cookies_delta"],
                f"{row['wins']} / {row['ties']} / {row['losses']}",
            )
        )
    lines.extend(
        [
            "",
            "## Different or unpaired rounds",
            "",
            "| Case | Seed | Left | Right |",
            "| --- | ---: | --- | --- |",
        ]
    )
    for row in report["differences"]:
        outcomes = [json.dumps(row[side], ensure_ascii=False) for side in ("left", "right")]
        lines.append(_markdown_row(row["case"], row["seed"], *outcomes))
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    plan_cmd = commands.add_parser("plan", help="生成完整评测或筛选集计划")
    plan_cmd.add_argument("mode", choices=("full", "screen"))
    plan_cmd.add_argument("--seed-start", type=int, default=20000)
    plan_cmd.add_argument("--policy", required=True)
    plan_cmd.add_argument("--tasks", nargs="+", metavar="TASK", help="筛选集保留指定任务的各档位")
    plan_cmd.add_argument("--output", type=Path)

    run_cmd = commands.add_parser("run", help="运行或续跑计划")
    run_cmd.add_argument("plan", type=Path)
    run_cmd.add_argument("output_dir", type=Path)
    run_cmd.add_argument("--workers", type=int, default=1)

    verify_cmd = commands.add_parser("verify", help="校验报告与计划")
    verify_cmd.add_argument("plan", type=Path)
    verify_cmd.add_argument("report", type=Path)

    table_cmd = commands.add_parser("table", help="汇总逐任务和分组指标")
    table_cmd.add_argument("report", type=Path)

    compare_cmd = commands.add_parser("compare", help="按组合、种子比较报告")
    compare_cmd.add_argument("left", type=Path)
    compare_cmd.add_argument("right", type=Path)
    for command in (table_cmd, compare_cmd):
        command.add_argument("--json", type=Path, help="同时写出 JSON")
        command.add_argument("--markdown", type=Path, help="将 Markdown 写入文件")

    args = parser.parse_args(argv)
    try:
        if args.command == "plan":
            plan = make_plan(args.mode, args.policy, args.seed_start, tasks=args.tasks)
            if args.output:
                _write_json(args.output, plan)
            else:
                print(_json_text(plan), end="")
        elif args.command == "run":
            run_plan(_read_json(args.plan), args.output_dir, args.workers)
        elif args.command == "verify":
            verify_report(_read_json(args.plan), read_report(args.report))
            print("校验通过")
        else:
            if args.command == "table":
                data = summarize(read_report(args.report))
                rendered = table_markdown(data)
            else:
                data = compare_reports(read_report(args.left), read_report(args.right))
                rendered = compare_markdown(data)
            if args.json:
                _write_json(args.json, data)
            if args.markdown:
                args.markdown.parent.mkdir(parents=True, exist_ok=True)
                args.markdown.write_text(rendered, encoding="utf-8")
            else:
                print(rendered, end="")
    except (KeyError, TypeError, ValueError, OSError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    except KeyboardInterrupt:
        parser.exit(130, "\n评测已中断，可以使用原命令续跑。\n")


if __name__ == "__main__":
    main()
