"""为冻结参数注入候选，为筛选使用官方策略结束信号。"""

import json
import os
from dataclasses import replace

from a3_dual_arm_sim.policies.base import load_policy


def make_candidate():
    from aiagentproject.state_machine.checks import CheckParams
    from aiagentproject.state_machine.fields import make_policy
    from aiagentproject.state_machine.skills import SkillParams

    values = json.loads(os.environ["S2_CANDIDATE"])
    values["target_column_bias_m"] = tuple(values["target_column_bias_m"])
    checks = replace(CheckParams(), wall_samples=values.pop("wall_samples"))
    return make_policy(
        os.environ["AIAGENT_FIELDS_SPEC"], params=replace(SkillParams(), **values), checks=checks
    )


class HoldScreen:
    def __init__(self, policy, grace):
        self.policy = policy
        self.grace = grace
        self.hold_steps = 0

    def __getattr__(self, name):
        return getattr(self.policy, name)

    def reset(self, context=None):
        self.hold_steps = 0
        self.policy.reset(context)

    def act(self, observation, task=""):
        action = self.policy.act(observation, task)
        if self.policy.phase_name.partition(":")[0] == "hold":
            self.hold_steps += 1
        else:
            self.hold_steps = 0
        return action

    @property
    def finished(self):
        return self.hold_steps >= self.grace or getattr(self.policy, "finished", False)


def make_screen():
    return HoldScreen(
        load_policy(os.environ["S2_SCREEN_POLICY"]), int(os.environ["S2_SCREEN_HOLD_STEPS"])
    )
