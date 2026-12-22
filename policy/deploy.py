"""Public-observation local corrections for frozen V1 (df5a6dc)."""

from aiagentproject.state_machine.visual_entry import CourseVisualPolicy
from correction import act
from ledger import CheckedProvider


class LocalCorrectionPolicy(CourseVisualPolicy):
    def __init__(self, folder=None):
        self.folder = folder
        self.variant = "combined"
        super().__init__(CheckedProvider(folder, self.variant))

    def reset(self, context=None):
        self.audit_complete = False
        self.previous_proposal = None
        super().reset(context)

    def act(self, observation, task=""):
        if self.phase_name.split(":")[0] == "retract" and self.age == 3:
            self.visual_provider.earlier = {
                k: v.copy() for k, v in observation.items() if hasattr(v, "copy")
            }
        return act(self, observation, task, super().act)


def make_policy():
    return LocalCorrectionPolicy()
