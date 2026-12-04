"""iOS 调用桌面分析核心。输入只含 MP4 遥测轨，不含视频帧。"""
import base64
import io
import json
from pathlib import Path

from rapp import overlay
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from rapp import analysis, charts, dashboard, laps, report, telemetry

_session = None


def analyze_video(name: str, payload: bytes):
    global _session
    _session = telemetry.load(name, verbose=False, gpmd_blob=payload)


def render(gate_seconds=None, tables_zip="/results.zip", hud_json="/hud.json"):
    if _session is None:
        raise RuntimeError("请先导入视频")
    ls = laps.compute_lapset(_session, gate_time=gate_seconds, verbose=False)
    result = analysis.analyze(ls, verbose=False)
    global _result, _frame_context
    _result = result
    _frame_context = None
    tel = _session
    best = ls.best_lap
    hud = {
        "duration": tel.duration,
        "best": best.duration if best else 0,
        "laps": [{"index": lap.index, "start": lap.t_start, "end": lap.t_end} for lap in ls.laps],
    }
    Path(hud_json).write_text(json.dumps(hud, allow_nan=False), encoding="utf-8")
    with TemporaryDirectory() as tmp:
        out = Path(tmp)
        font = Path("/NotoSansSC-Regular.otf")
        font_family = None
        if font.is_file():
            from matplotlib import font_manager
            font_manager.fontManager.addfont(font)
            font_family = font_manager.FontProperties(fname=font).get_name()
        charts.make_all(result, out / "charts", strict=True, font_family=font_family)
        report.export_csv(result, out / "tables")
        report.export_json(result, out / "tables" / "analysis.json")
        html = dashboard.build(result, out / "dashboard_offline.html", offline=True)
        with ZipFile(tables_zip, "w", ZIP_DEFLATED) as archive:
            for table in sorted((out / "tables").iterdir()):
                archive.write(table, table.name)
        return html.read_text(encoding="utf-8")

def hud_png(frame, width, height):
    """复用桌面绘制器，缓存静态轨道、字体与每帧数据。"""
    global _frame_context
    if _frame_context is None or _frame_context[:2] != (width, height):
        fonts = overlay._Fonts()
        table = overlay._hud_table(_result, 15, 0, _session.duration)
        track = overlay.make_track_view(_result, width, height, fonts)
        _frame_context = width, height, table, fonts, track, overlay._g_limits(_result)
    _, _, table, fonts, track, limits = _frame_context
    image = overlay.render_hud_frame(min(frame, len(table["t"]) - 1), table, _result,
                                     width, height, fonts, track=track,
                                     g_lat_max=limits[0], g_long_max=limits[1])
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", compress_level=1)
    return base64.b64encode(buffer.getvalue()).decode("ascii")
