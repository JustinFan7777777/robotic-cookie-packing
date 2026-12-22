"""Run the original RGB detector on the two archived JPEGs."""

import base64
import hashlib
import sys
from pathlib import Path

sys.dont_write_bytecode = True
root = Path(__file__).resolve().parent
src = root / "skydive_live"
if not (src / "ablation.py").exists():
    raise SystemExit("Missing skydive_live/ablation.py.")
sys.path.insert(0, str(src))
from ablation import foreground

hashes = set()
for condition in ("single", "double"):
    data = (root / "evidence" / "skydive" / (condition + ".jpg")).read_bytes()
    hashes.add(hashlib.sha256(data).digest())
    action, readings = foreground(base64.b64encode(data))
    print(condition, readings, action)
    if action != "carry" or readings != [109, 95, 95, 90, 109]:
        raise ValueError("RGB result differs from the recorded step 495.")
if len(hashes) != 2:
    raise ValueError("Two distinct camera images are required.")
print("PASS. The same detector readings occur on two different images.")
