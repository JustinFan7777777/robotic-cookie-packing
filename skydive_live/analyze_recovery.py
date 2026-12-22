"""Audit a completed trial from archived images, clicks, controller events and object motion."""

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

from verify import verify

# Independent copy of the preregistered member, degrees and millimeter offsets.
GENERALIZATION_POSES = {
    "reference": (2, 50, -18, 0),
    "reverse": (2, -40, 22, 6),
    "slide": (2, 0, -22, -5),
    "offset": (1, 40, -16, -6),
    "mild_reference": (2, 50 / 3, -6, 0),
    "mild_reverse": (2, -40 / 3, 22 / 3, 2),
    "mild_slide": (2, 0, -22 / 3, -5 / 3),
    "mild_offset": (1, 40 / 3, -16 / 3, -2),
}


def by_height(dz, threshold):
    return [i for i, mm in enumerate(dz) if mm > threshold]


def measured_tilt(snapshot):
    """Recompute an acute deviation from saved axes, independently of the injection log."""
    axes = snapshot["axes"]
    assert len(axes) == len(snapshot["ids"]) == len(snapshot["angles_deg"])
    if not axes:
        return None
    center = [statistics.median(d) for d in zip(*axes, strict=True)]
    norm = math.hypot(*center)
    angles = []
    for axis, logged in zip(axes, snapshot["angles_deg"], strict=True):
        assert math.isclose(math.hypot(*axis), 1.0, abs_tol=1e-7)
        dot = sum(a * b for a, b in zip(axis, center)) / norm
        angle = math.degrees(math.acos(min(1.0, abs(dot))))
        assert abs(angle - logged) < 0.02
        angles.append(logged)
    return max(angles)


def audit(folder: Path, *, scheduled_poses=None) -> dict:
    summary = verify(folder, allow_stopped=True)
    trace = [
        json.loads(line) for line in (folder / "trace.jsonl").read_text().splitlines()
    ]
    start = trace[0]
    assert start.get("trial") and start.get("record")

    def rows(kind):
        return [r for r in trace if r["kind"] == kind]

    frames = [r for r in trace if r["kind"] in ("frame", "result")]
    # The last unaccepted pick in a budget stop survives only as the verified camera files.
    stream_frames = frames[:-1] if trace[-1]["kind"] == "stop" else frames
    with (folder / "stream.jsonl").open() as stream:
        for line, frame in zip(stream, stream_frames, strict=True):
            shot = json.loads(line)
            assert (shot["step"], shot["elapsed"]) == (
                frame.get("step", frame.get("steps")),
                frame["elapsed"],
            )
            if "images" in frame:
                for name in ("front", "detail"):
                    camera = (
                        "front"
                        if name == "front"
                        else ("source" if frame.get("gate") == "pick" else "wrist")
                    )
                    assert (
                        hashlib.sha256(shot[name].encode()).hexdigest()
                        == frame["images"][camera]
                    )

    plans = rows("plan")
    lifts = [r for r in frames if r.get("gate") == "lift"]
    assert (
        len(lifts)
        == len(rows("lift_audit"))
        == len(rows("tactile"))
        == len(rows("controller"))
    )
    audited = {row["attempt"]: row for row in rows("lift_audit")}
    assert len(audited) == len(lifts)
    blocked = []
    for number, plan in enumerate(plans, 1):
        if number not in audited:
            limit = plans[number]["step"] if number < len(plans) else summary["steps"]
            exits = [
                r
                for r in rows("phase")
                if plan["step"] <= r["step"] < limit
                and r["phase"] in ("retreat_source", "hold")
            ]
            blocked.append(
                {
                    "attempt": number,
                    "column": plan["column"],
                    "step": plan["step"],
                    "exit": exits[0]["error"] if exits else "incomplete",
                }
            )
    returns = {r["attempt"]: r for r in rows("return_audit")}
    perturbations = [r["attempt"] for r in rows("perturbation")]
    attempts = []
    for j, gate in enumerate(lifts):
        index = rows("lift_audit")[j]["attempt"]
        plan = plans[index - 1]
        ticket = gate["ticket"]
        choice = next(r for r in rows("accepted") if r["ticket"] == ticket)
        tactile = rows("tactile")[j]
        controller = rows("controller")[j]
        motion = rows("lift_audit")[j]
        sequence = [
            trace.index(r) for r in [plan, gate, choice, tactile, controller, motion]
        ]
        assert sequence == sorted(sequence) and len(set(sequence)) == len(sequence)
        assert gate["step"] == choice["step"] == tactile["step"]
        # V1 can keep waiting for tactile samples after the desktop has replied.
        assert gate["step"] <= motion["step"] == controller["step"]
        assert all(
            f["phase"] == "check_lift"
            for f in frames
            if gate["step"] < f.get("step", -1) <= motion["step"]
        )
        assert index == tactile["attempt"] == controller["attempt"] == motion["attempt"]
        assert ticket == controller["ticket"] == tactile["ticket"]
        assert choice["choice"] == controller["choice"]
        assert gate["planned"] == len(plan["pick"])
        assert gate["column"] == plan["column"]
        snapshot = motion
        if rows("decision_audit"):
            snapshot = rows("decision_audit")[j]
            assert snapshot["step"] == gate["step"] and snapshot["attempt"] == index
            assert trace.index(snapshot) > trace.index(choice)
        ids = snapshot["ids"]
        assert ids == by_height(snapshot["dz_mm"], 35)
        count_error = len(ids) != gate["planned"]
        tilt = measured_tilt(snapshot) if start.get("study") == "tilt" else None
        mismatch = count_error or (tilt is not None and tilt > 25)
        asked = choice["choice"] == "return"
        outcome = (
            ("detected" if asked else "missed")
            if mismatch
            else ("unnecessary_return" if asked else "correct_carry")
        )
        record = {
            "attempt": index,
            "column": gate["column"],
            "ticket": ticket,
            "step": gate["step"],
            "perturbed": index in perturbations,
            "planned": gate["planned"],
            "raised_ids": ids,
            "height_mm": [snapshot["dz_mm"][i] for i in ids],
            "audit_delay_steps": snapshot["step"] - gate["step"],
            "robust_ids": all(ids == by_height(snapshot["dz_mm"], t) for t in (25, 45)),
            "choice": choice["choice"],
            "decision_s": choice["wait"],
            "outcome": outcome,
            "tactile_status": tactile["status"],
            "tactile_count": tactile["count"],
            "v1_phase": controller["phase"],
        }
        if start.get("study") == "tilt":
            if start.get("profile", "tilt") != "tilt":
                xs = [point[0] for point in snapshot["positions_mm"]]
                assert len(xs) == len(ids)
                record["max_x_offset_mm"] = (
                    round(max(abs(x - statistics.median(xs)) for x in xs), 3)
                    if xs
                    else None
                )
                # Small angular error does not rule out sideways displacement on a retry.
                if not mismatch:
                    record["outcome"] = "return" if asked else "carry"
            transition = next(
                r for r in rows("phase") if r["step"] == controller["step"]
            )
            assert trace.index(transition) > trace.index(controller)
            assert trace.index(tactile) < trace.index(transition)
            if index in perturbations:
                fault = next(r for r in rows("perturbation") if r["attempt"] == index)
                if scheduled_poses is None:
                    assert fault["mode"] == start.get("profile", "tilt")
                    assert fault["attempt"] == start["tilt_pick"]
                else:
                    assert start["protocol"].startswith("sec-")
                    label, expected_pose = scheduled_poses[index]
                    assert fault["mode"] == label and fault["attempt"] == index
                    assert (
                        tuple(
                            fault[k]
                            for k in (
                                "member",
                                "local_y_deg",
                                "world_x_mm",
                                "world_z_mm",
                            )
                        )
                        == expected_pose
                    )
                assert fault["step"] + 3 == gate["step"]
                if fault["mode"] != "tilt":
                    dx, dy, dz = [
                        (a - b) * 1000
                        for a, b in zip(fault["after"][:3], fault["before"][:3])
                    ]
                    assert math.isclose(dx, fault["world_x_mm"], abs_tol=1e-6)
                    assert abs(dy) < 1e-6
                    assert math.isclose(dz, fault["world_z_mm"], abs_tol=1e-6)
                    # Independently check right multiplication by the local Y rotation.
                    w, x, y, z = fault["before"][3:]
                    theta = math.radians(fault["local_y_deg"]) / 2
                    c, s = math.cos(theta), math.sin(theta)
                    expected = [
                        w * c - y * s,
                        x * c - z * s,
                        w * s + y * c,
                        x * s + z * c,
                    ]
                    assert math.dist(expected, fault["after"][3:]) < 1e-8
                    if scheduled_poses is not None:
                        record["injected_member"] = fault["member"]
                    elif fault["mode"] in GENERALIZATION_POSES:
                        assert (
                            fault["member"],
                            fault["local_y_deg"],
                            fault["world_x_mm"],
                            fault["world_z_mm"],
                        ) == GENERALIZATION_POSES[fault["mode"]]
                        record["injected_member"] = fault["member"]
                    elif not start["protocol"].startswith("pilot-"):
                        assert (
                            fault["local_y_deg"],
                            fault["world_x_mm"],
                            fault["world_z_mm"],
                        ) == (
                            50,
                            -18,
                            0,
                        )
                else:
                    assert fault["local_y_deg"] == -50 and fault["world_x_mm"] == -13
                record["injected_id"] = fault["object_id"]
            # Both pose studies include a pure slide with no angular error.
            # Credit a veto only when V1 approved transport and a return actually began.
            if (start.get("protocol") or "").startswith(("gen", "abl-", "sec-")):
                record["outcome"] = "return" if asked else "carry"
                record["approved_veto"] = bool(
                    asked
                    and len(ids) == gate["planned"] == tactile["count"] == 5
                    and tactile["status"] == "ok"
                    and controller["phase"] == "move_to_slot"
                    and transition["phase"] == "return_high"
                    and transition["error"] == "operator.return"
                )
            record.update(
                max_tilt_deg=tilt,
                outliers=[i for i, a in zip(ids, snapshot["angles_deg"]) if a > 25],
                robust_tilt=tilt is not None and (tilt <= 15 or tilt > 35),
                count_error=count_error,
                executed_phase=transition["phase"],
                visual_veto=bool(
                    asked
                    and len(ids) == gate["planned"] == tactile["count"] == 5
                    and tilt is not None
                    and tilt > 25
                    and tactile["status"] == "ok"
                    and controller["phase"] == "move_to_slot"
                    and transition["phase"] == "return_high"
                    and transition["error"] == "operator.return"
                ),
            )
        if index in returns:
            returned = returns[index]
            assert returned["ids"] == ids
            phases = [
                r["phase"]
                for r in rows("phase")
                if gate["step"] <= r["step"] <= returned["step"]
            ]
            if phases[0] == "retreat_source":
                assert phases[:3] == ["retreat_source", "open_source", "clear_source"]
            else:
                assert phases[:4] == [
                    "return_high",
                    "return_low",
                    "open_source",
                    "clear_source",
                ]
            shifts = [math.dist(v, (0, 0, 0)) for v in returned["shift_mm"]]
            record["return"] = {
                "mode": phases[0],
                "step": returned["step"],
                "displacement_mm": [round(x, 2) for x in shifts],
            }
            if start.get("study") == "tilt":
                record["return"]["max_tilt_deg"] = measured_tilt(returned)
            if index < len(plans):
                next_plan = plans[index]
                retry = next(
                    (audit for number, audit in audited.items() if number > index), None
                )
                assert returned["step"] < next_plan["step"]
                fresh = [
                    r
                    for r in rows("accepted")
                    if returned["step"] < r["step"] <= next_plan["step"]
                ]
                assert fresh and fresh[-1]["choice"] == next_plan["column"]
                record["retry"] = {
                    "pick_step": next_plan["step"],
                    "same_column": next_plan["column"] == plan["column"],
                    "same_rows": next_plan["pick"] == plan["pick"],
                    "blocked": (index + 1) not in audited,
                }
                if retry:
                    assert retry["step"] > next_plan["step"]
                    record["next_lift"] = {
                        "step": retry["step"],
                        "attempt": retry["attempt"],
                        "column": plans[retry["attempt"] - 1]["column"],
                        "recovered_ids": sorted(set(ids).intersection(retry["ids"])),
                        "all_recovered": bool(ids) and set(ids).issubset(retry["ids"]),
                        "count": len(retry["ids"]),
                    }
        attempts.append(record)
    return {
        **summary,
        "trial": start["trial"],
        "blocked_before_lift": blocked,
        "short_pick": start["short_pick"],
        "tilt_pick": start.get("tilt_pick", 0),
        "adapter": start["adapter"],
        "stream_frames": len(stream_frames),
        "first_pick_wait": rows("accepted")[0]["wait"],
        "attempts": attempts,
    }


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O. The audit requires assertions.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    for path in parser.parse_args().folders:
        report = audit(path)
        print(json.dumps(report, indent=2))
