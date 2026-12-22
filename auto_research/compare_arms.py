"""按同一场景汇总三臂筛选成本及官方 4 mm 配对结果。"""

import argparse
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

ARMS = ("agent", "random", "history")


def scene_key(row):
    return row["condition"], row["case"]


def count_pairs(left, right):
    changes = Counter()
    scenes = defaultdict(int)
    if left.keys() != right.keys():
        raise ValueError("两臂的 4 mm 面板不同")
    for key, success in left.items():
        delta = int(success) - int(right[key])
        changes[delta] += 1
        scenes[key[1]] += delta

    # 同一初态两种注噪共同交换两臂标签。零净差场景不影响双侧尾概率。
    distribution = {0: 1}
    for gap in filter(None, scenes.values()):
        counts = Counter()
        for value, count in distribution.items():
            counts[value + gap] += count
            counts[value - gap] += count
        distribution = counts
    observed = abs(changes[1] - changes[-1])
    tail = sum(count for gap, count in distribution.items() if abs(gap) >= observed)
    return {
        "wins": changes[1],
        "ties": changes[0],
        "losses": changes[-1],
        "physical_scenes": len(scenes),
        "descriptive_scene_swap_p": tail / sum(distribution.values()),
    }


def check_cutoff(screen, official):
    stopped = [row for row in screen if row["hold_stopped"]]
    mismatches = [
        {
            "condition": row["condition"],
            "case": row["case"],
            "screen": row["success"],
            "official": official[scene_key(row)]["success"],
        }
        for row in screen
        if row["success"] != official[scene_key(row)]["success"]
    ]
    return {
        "paired_episodes": len(screen),
        "hold_stops": len(stopped),
        "strict_mismatches": mismatches,
        "steps_saved_in_verified_holds": sum(
            official[scene_key(row)]["steps"] - row["steps"] for row in stopped
        ),
    }


def summary(output):
    screen = json.loads((output / "search-summary.json").read_text())
    pressure = json.loads((output / "pressure/paired.json").read_text())
    controls = {}
    finalists = {}
    expense = {}
    cutoff = {}
    panel = None
    for arm in ARMS:
        rounds = [row for row in screen["rounds"] if row["arm"] == arm]
        if [row["round"] for row in rounds] != list(range(1, 7)):
            raise ValueError(f"{arm} 的轮次不完整")
        for row in rounds:
            keys = [scene_key(case) for case in row["cases"]]
            if panel is None:
                panel = keys
            if len(set(keys)) != 7 or keys != panel:
                raise ValueError(f"{arm} 的筛选场景或顺序不符")
        all_rows = [case for row in rounds for case in row["cases"]]
        stopped = [case for case in all_rows if case["hold_stopped"]]
        paired = pressure[arm]
        winner = screen["winners"][arm]
        if any(paired["candidate"][key] != winner[key] for key in paired["candidate"]):
            raise ValueError(f"{arm} 的正式复验与筛选赢家不同")
        formal = paired["pairs"]
        finalists[arm] = {scene_key(row): row["success"] for row in formal}
        base = {scene_key(row): row["baseline"]["success"] for row in formal}
        if len(formal) != 46 or len(base) != 46 or sum(base.values()) != 41:
            raise ValueError("正式复验未复现 S2 的 41/46 对照")
        if controls and base != controls:
            raise ValueError("三臂引用的 S2 对照不同")
        controls = base
        cutoff[arm] = check_cutoff(winner["cases"], {scene_key(r): r for r in formal})
        if arm == "history":
            cutoff["frozen_S2"] = check_cutoff(
                rounds[-1]["cases"], {scene_key(r): r["baseline"] for r in formal}
            )
        reused = arm == "history" and winner["round"] == 6
        expense[arm] = {
            "screen_configurations": len(rounds),
            "screen_episodes": len(all_rows),
            "screen_steps": sum(row["steps"] for row in all_rows),
            "screen_worker_seconds": round(sum(row["wall_seconds"] for row in all_rows), 2),
            "hold_stops": len(stopped),
            "unrun_steps_to_official_cap": sum(row["max_steps"] - row["steps"] for row in stopped),
            "screen_success_by_round": [sum(c["success"] for c in row["cases"]) for row in rounds],
            "selected_round": winner["round"],
            "formal_successes": sum(finalists[arm].values()),
            "formal_episodes": len(formal),
            "formal_reused_s2": len(formal) if reused else 0,
            "formal_new_worker_seconds": (
                0.0 if reused else round(sum(row["wall_seconds"] for row in formal), 2)
            ),
        }
    finalists["S2"] = controls
    screened_scenes = {case for _, case in panel}
    comparisons = {}
    for a, b in combinations(finalists, 2):
        comparisons[f"{a}_vs_{b}"] = {
            "fixed_46": count_pairs(finalists[a], finalists[b]),
            "outside_screen_scenes": count_pairs(
                {k: v for k, v in finalists[a].items() if k[1] not in screened_scenes},
                {k: v for k, v in finalists[b].items() if k[1] not in screened_scenes},
            ),
        }
    return {"budget_and_success": expense, "strict_pairs": comparisons, "cutoff_check": cutoff}


def write_report(output, report):
    rows = [
        "# S2 4 mm 三臂结果",
        "",
        "| 方法 | 筛选 | 实际步数 | 提前 hold | 筛选 worker·h | 赢家轮次 | 正式成功 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm, row in report["budget_and_success"].items():
        hours = row["screen_worker_seconds"] / 3600
        rows.append(
            f"| {arm} | {row['screen_episodes']} | {row['screen_steps']} | "
            f"{row['hold_stops']} | {hours:.3f} | {row['selected_round']} | "
            f"{row['formal_successes']}/46 |"
        )
    rows += ["", "| 配对 | 胜 | 平 | 负 |", "| --- | ---: | ---: | ---: |"]
    for name, data in report["strict_pairs"].items():
        r = data["fixed_46"]
        rows.append(f"| {name} | {r['wins']} | {r['ties']} | {r['losses']} |")
    rows += [
        "",
        "| 截停与官方整场复核 | 同场数 | 提前 hold | 严格成败不同 | 实际省下控制步 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for arm, data in report["cutoff_check"].items():
        rows.append(
            f"| {arm} | {data['paired_episodes']} | {data['hold_stops']} | "
            f"{len(data['strict_mismatches'])} | {data['steps_saved_in_verified_holds']} |"
        )
    rows += [
        "",
        "筛选中的提前 hold 只用于选参；正式成功按官方步数上限判断。",
        "JSON 同时给出剔除全部筛选初态后的配对结果。",
        "两种噪声共用物理初态。交换检验按初态分组，尾概率只描述这块固定面板。",
        "未跑到步数上限的差额是截停可省步数的上界。",
        "",
    ]
    for name, content in (
        ("comparison.json", json.dumps(report, indent=2, ensure_ascii=False) + "\n"),
        ("comparison.md", "\n".join(rows)),
    ):
        path = output / name
        pending = path.with_name(path.name + ".pending")
        pending.write_text(content)
        pending.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_report(args.output, summary(args.output))
