"""Audit of a known generator, not a learned or held-out generalization result.
Only the white center pixels in RGB frame zero enter predict(). See generator lines 70-109.
"""

import sys
from pathlib import Path

if not __debug__:
    raise RuntimeError("Run without -O so evidence checks are enabled")
if __name__ == "__main__" and len(sys.argv) != 2:
    raise SystemExit(f"Usage: python {Path(__file__).name} PRIVATE_CAPTURE_ROOT")

import numpy as np, json, hashlib
from collections import Counter

d = Path(sys.argv[1]).resolve() if __name__ == "__main__" else Path.cwd()
data = d / "snapshot/vlm_sim_rsi/data/rsi_v1"


def predict(frame):
    # Identify the three white center markers from left to right.
    ys, xs = np.where(
        (frame[:, :, 0] == 240) & (frame[:, :, 1] == 240) & (frame[:, :, 2] == 240)
    )
    assert len(xs) > 0
    groups = np.split(ys[np.argsort(xs)], np.where(np.diff(np.sort(xs)) > 5)[0] + 1)
    y_red, y_green, y_blue = [float(g.mean()) for g in groups]
    green, blue = y_green - y_red, y_blue - y_red
    return outcome(green, blue)


def outcome(green, blue):
    blocked = abs(green) < 320 * (0.047 + 0.060)
    aligned = abs(blue) < 320 * (0.047 + 0.050)
    if aligned:
        return "C" if blocked else "A"
    return "B" if blocked and green * blue < 0 else "D"


def sha(b):
    return hashlib.sha256(b).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


if __name__ == "__main__":
    all_uid = set()
    all_rgb = set()
    first = set()
    splits = {}
    for f, manifest in read(data / "dataset_manifest.json")["splits"].items():
        p = data / f
        m = p.with_suffix(".meta.json")
        assert manifest["npz_sha256"] == sha(p.read_bytes()) and manifest[
            "meta_sha256"
        ] == sha(m.read_bytes())
        with np.load(p, allow_pickle=False) as z:
            videos = z["videos"]
        items = read(m)["items"]
        assert len(videos) == len(items) == manifest["total"]
        cnt = Counter()
        for v, it in zip(videos, items):
            pr = predict(v[0])
            a = it["answer"]
            assert (
                a
                == {
                    (True, True): "A",
                    (True, False): "B",
                    (False, True): "C",
                    (False, False): "D",
                }[it["factual_hit"], it["removal_hit"]]
            )
            cnt[a + pr] += 1
            all_rgb.add(sha(v))
            first.add(sha(v[0]))
            all_uid.add(it["uid"])
        splits[f] = {
            "correct": sum(k[0] == k[1] and v or 0 for k, v in cnt.items()),
            "n": len(items),
            "gold_pred": dict(cnt),
        }
    res = {
        "unique_uids": len(all_uid),
        "unique_pixel_videos": len(all_rgb),
        "unique_first_frames": len(first),
        "correct": sum(x["correct"] for x in splits.values()),
        "splits": splits,
    }
    print(json.dumps(res, indent=2))
