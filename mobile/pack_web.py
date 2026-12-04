"""将应用网页和共用的 Python 源码打到 Xcode 产物中。"""
import base64
import io
import shutil
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

mobile = Path(__file__).resolve().parent
out = Path(sys.argv[1])
shutil.copytree(mobile / "Web", out, dirs_exist_ok=True)
archive = io.BytesIO()
with ZipFile(archive, "w", ZIP_DEFLATED) as z:
    z.write(mobile / "engine.py", "engine.py")
    modules = ("__init__", "analysis", "charts", "dashboard", "geo", "gpmf", "imu",
               "laps", "overlay", "report", "subproc", "telemetry")
    for name in modules:
        z.write(mobile.parent / "rapp" / f"{name}.py", f"rapp/{name}.py")
encoded = base64.b64encode(archive.getvalue()).decode("ascii")
(out / "engine.js").write_text(f'globalThis.engineZip = "{encoded}";\n', encoding="ascii")

runtime = mobile / ".runtime"
if not (runtime / "pyodide.asm.wasm").is_file():
    raise SystemExit("请先运行 python3 mobile/fetch_runtime.py mobile/.runtime")
shutil.copytree(runtime, out / "runtime", dirs_exist_ok=True, ignore=shutil.ignore_patterns("*.download"))
fonts = mobile.parent / "packaging" / "fonts"
for name in ("NotoSansSC-Regular.otf", "NotoSansMono-Regular.ttf", "LICENSE-OFL.txt"):
    if (fonts / name).is_file():
        shutil.copy2(fonts / name, out / "runtime" / name)
