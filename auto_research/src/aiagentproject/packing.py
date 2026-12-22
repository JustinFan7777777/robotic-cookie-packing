"""供 A3 标准评测插件加载的两批装盒策略。"""

from .rgb_batch import RGBBatchPolicy


def make_policy():
    return RGBBatchPolicy(corrected=False)
