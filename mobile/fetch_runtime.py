"""准备离线 WebAssembly 运行时。只在构建前下载，视频不会经网络传输。"""
import hashlib
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

VERSION = "0.29.1"
HOSTS = ("fastly.jsdelivr.net", "gcore.jsdelivr.net", "cdn.jsdelivr.net")
destination = Path(sys.argv[1]).resolve()
destination.mkdir(parents=True, exist_ok=True)


def fetch(name, checksum=None):
    path = destination / name
    if path.is_file() and (not checksum or hashlib.sha256(path.read_bytes()).hexdigest() == checksum):
        return
    tmp = path.with_suffix(path.suffix + ".download")
    for host in HOSTS:
        url = f"https://{host}/pyodide/v{VERSION}/full/{name}"
        result = subprocess.run(["curl", "-fLsS", "--max-time", "60", url, "-o", str(tmp)])
        if result.returncode == 0 and (not checksum or hashlib.sha256(tmp.read_bytes()).hexdigest() == checksum):
            tmp.replace(path)
            return
    raise RuntimeError(f"无法下载或验证 {name}")


fetch("pyodide-lock.json")
packages = json.loads((destination / "pyodide-lock.json").read_text())["packages"]
assets = dict.fromkeys(("pyodide.js", "pyodide.asm.js", "pyodide.asm.wasm", "python_stdlib.zip"))


def package(name):
    entry = packages[name]
    if entry["file_name"] not in assets:
        assets[entry["file_name"]] = entry["sha256"]
        for dependency in entry["depends"]:
            package(dependency)


for name in ("numpy", "scipy", "matplotlib"):
    package(name)
with ThreadPoolExecutor(max_workers=6) as pool:
    list(pool.map(lambda item: fetch(*item), assets.items()))

chart = destination / "chart.umd.min.js"
if not chart.is_file():
    for host in HOSTS:
        url = f"https://{host}/npm/chart.js@4.4.1/dist/chart.umd.min.js"
        result = subprocess.run(["curl", "-fLsS", "--max-time", "30", url, "-o", str(chart)])
        if result.returncode == 0:
            break
        chart.unlink(missing_ok=True)
    else:
        raise RuntimeError("无法下载 Chart.js")
