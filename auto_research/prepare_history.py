"""为等预算重放导出历史第 1–6 轮的原始策略，并逐文件校验 Git 对象。"""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

ROUNDS = (
    "e083421d3c4b2f24b5f1908dbf9d27cfd014794b",
    "e37e77492244ebf5e3db243cd21120b8ed6c121c",
    "9ceb683842c23c199c93e0b7bdcb9dedbaa637c1",
    "47aa710b56df46291856d91f6dfe28678cdbb327",
    "2e57cd7a4052ca6db87cd86d11fcfe0c527515c8",
    "4ec7c81d80b880b7992826186f87fb38b63df13e",
)
SIMULATOR = "2c36be484fe4f3eb5abc1c73c03597a887ef68fd"


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args])


def prepare(repo, root):
    root.mkdir(parents=True, exist_ok=True)
    for number, commit in enumerate(ROUNDS, 1):
        sim_ref = git(repo, "rev-parse", f"{commit}:third_party/a3_dual_arm_sim").decode().strip()
        if sim_ref != SIMULATOR:
            raise ValueError(f"第 {number} 轮的仿真器不同：{sim_ref}")
        folder = root / str(number)
        expected = set()
        for entry in git(repo, "ls-tree", "-r", "-z", commit, "--", "src").split(b"\0"):
            if not entry:
                continue
            meta, name = entry.decode().split("\t", 1)
            mode, kind, oid = meta.split()
            if kind != "blob" or mode != "100644":
                raise ValueError(f"意外的源文件类型：{entry!r}")
            path = folder / name
            expected.add(path)
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(git(repo, "cat-file", "blob", oid))
            data = path.read_bytes()
            actual = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
            if actual != oid:
                raise ValueError(f"第 {number} 轮文件与冻结提交不符：{path}")
        found = {p for p in (folder / "src").rglob("*") if p.is_file()}
        if not expected or found != expected:
            raise ValueError(f"第 {number} 轮源码清单不完整或含额外文件")
        print(f"round={number} commit={commit} verified_files={len(found)}")
    index = root / "index.json"
    payload = json.dumps(ROUNDS, indent=2) + "\n"
    if index.exists() and index.read_text() != payload:
        raise ValueError(f"历史轮次索引不匹配：{index}")
    index.write_text(payload)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("history_root", type=Path)
    args = parser.parse_args()
    prepare(args.repo, args.history_root)
