import json
import re
import shutil
import subprocess

import pytest

from analysis import selector

PAGE = selector.PAGE.read_text()


def test_page_and_readme_hold_the_current_results():
    b = selector.build()
    assert json.loads(re.search(r'<script id="data"[^>]*>(.*?)</script>', PAGE, re.S)[1]) == json.loads(json.dumps(b))
    assert selector.readme_block(b) in selector.README.read_text()


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_page_ranking(tmp_path):
    js = re.findall(r"<script>(.*?)</script>", PAGE, re.S)[0]
    (tmp_path / "s.js").write_text(js)
    dev = lambda speed, j: {"speed": speed, "batch": 1, "j": j}  # noqa: E731
    d = {"devices": {"near": {"mem": 20, "place": "workstation", "wait": 0}, "far": {"mem": 140, "place": "cluster", "wait": 600},
                     "tpu": {"mem": None, "place": "cloud", "wait": 0}},
         "tests": [{"model": "a", "label": "A", "mode": "infer", "arch": "transformer", "dim": "2d", "shape": [10, 10], "why": {},
                    "dev": {"near": dev(1, 5), "far": dev(100, 9), "tpu": dev(50, None)}},
                   {"model": "b", "label": "B", "mode": "train", "arch": "conv", "dim": "2d", "shape": [10, 10], "why": {"near": "out of memory"},
                    "dev": {"far": dev(10, 9)}}]}
    base = {"dim": "2d", "task": "infer", "model": "", "n": 100, "xy": 10, "z": 1, "ep": 2, "by": "total", "mem": 0, "place": ""}

    def ask(**q):
        code = f"const {{select}}=require('./s.js');console.log(JSON.stringify(select({json.dumps(d)},{json.dumps(base | q)})))"
        r = json.loads(subprocess.run(["node", "-e", code], cwd=tmp_path, capture_output=True, text=True, check=True).stdout)
        return [x["id"] for x in r["full"]], [x["id"] for x in r["part"]], r

    assert ask()[0] == ["tpu", "near", "far"]                       # small job: the queue decides
    assert ask(n=100000)[0] == ["far", "tpu", "near"]               # large job: the speed decides
    assert ask(by="run")[0] == ["far", "tpu", "near"]
    assert ask(by="j")[:2] == (["near", "far"], [])                 # a device without energy data is left out
    assert ask(mem=16)[0] == ["near", "far"]                        # unknown memory does not count as enough
    assert ask(place="cloud")[0] == ["tpu"]
    assert ask(task="both", arch="conv")[0] == ["far"] and ask(arch="conv")[2]["tests"] == []
    full, part, r = ask(task="both")
    assert full == ["far"] and set(part) == {"near", "tpu"}
    assert ask(task="train", xy=20)[2]["full"][0]["runs"][0]["run"] == 80   # 100 images × 4 tiles × 2 epochs / 10 per s
