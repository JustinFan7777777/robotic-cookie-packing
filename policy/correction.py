"""Audit a rotated-layout decision against a calibrated wrist view before motion."""

import json

import numpy as np
from a3_dual_arm_sim.contracts import EEF_POSE, LEFT_WRIST_IMAGE
from aiagentproject.state_machine.skills import hold
from aiagentproject.state_machine.visual_entry import course_geometries, detect_public_layout
from aiagentproject.vision.estimators import calibrate_episode, estimate_matches, public_views
from aiagentproject.vision.refine import _NOMINAL_PAD_FIT

from aiagentproject.rgb_calibration import calibrate_wrist


def candidate(obs):
    original, _ = detect_public_layout(obs)
    configs = course_geometries()
    if original is not configs["box_2x5_rotated_src54"]:
        return None
    fit = calibrate_wrist(obs[LEFT_WRIST_IMAGE], np.asarray(obs[EEF_POSE][:7]))
    if not fit.any() or np.linalg.norm(fit - _NOMINAL_PAD_FIT) < 0.28:
        return None
    scores = {}
    centers = {}
    for name in ("box_2x5_rotated_src54", "box_2x5_dense_src50", "box_2x10_dense_src54_std"):
        cfg = configs[name]
        cal = calibrate_episode(obs, cfg, "calibrated")
        if cal.source is None or cal.target is None:
            continue
        matches = estimate_matches(public_views(obs, cal), cfg, cal)
        scores[name] = float(matches[1].score)
        centers[name] = matches[0].xy
    old = "box_2x5_rotated_src54"
    if old not in scores:
        return None
    winner = max(scores, key=scores.get)
    if scores[winner] < 0.40 or scores[winner] - scores[old] < 0.12:
        return None
    return winner, centers[winner], scores


def act(policy, obs, task, original_act):
    if getattr(policy, "audit_complete", False):
        return original_act(obs, task)
    result = candidate(obs)
    prev = getattr(policy, "previous_proposal", None)
    if result is not None and prev is None:
        policy.previous_proposal = result
        return hold(1.0)
    policy.audit_complete = True
    if result is not None and prev is not None:
        winner, xy, scores = result
        stable = winner == prev[0] and np.linalg.norm(xy - prev[1]) < 0.003
        if stable and policy.variant in ("layout", "combined", "wrist-only"):
            provider = policy.visual_provider
            configs = course_geometries()
            provider.visual.profile = "calibrated"
            provider.visual.config = configs[
                winner if policy.variant in ("layout", "combined") else "box_2x5_rotated_src54"
            ]
            provider.visual.reset()
            provider._episode_configured = True
        record = {
            "candidate": winner,
            "xy": xy.tolist(),
            "scores": scores,
            "stable": bool(stable),
            "variant": policy.variant,
        }
        if policy.folder is not None:
            (policy.folder / "proposal.json").write_text(json.dumps(record, indent=2))
    return original_act(obs, task)
