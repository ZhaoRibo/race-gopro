"""
输出层：交互式网页看板
====================

生成一个**单文件 HTML**，双击就能在浏览器里打开：

    · 圈速柱状图，最快圈高亮
    · 速度—距离曲线，可点击图例开关每一条圈
    · 相对最快圈的 delta 曲线
    · G-G 摩擦圆散点图
    · 赛道俯视图（按速度着色）
    · 逐弯顶点速度明细表

数据直接以 JSON 内嵌在 HTML 里，不需要服务器，也不怕文件被挪走。
Chart.js 走 CDN，联网即可；离线时页面会给出提示（其余表格内容仍然可看）。

另有**单文件离线版**（`dashboard_offline.html`）：图表改成内嵌的静态大图，
不联网、不需要服务，AirDrop 到 iPad 上也能直接打开。由 `build_pair()` 一次生成。
"""

from __future__ import annotations

import json
from html import escape
from pathlib import Path

import numpy as np

from . import analysis as ana
from . import laps
from . import subproc

_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
__CHARTJS_TAG__
<style>
  :root{
    --bg:#0e1117; --panel:#161b22; --line:#232a33;
    --fg:#e6edf3; --dim:#8b949e; --best:#a855f7; --accent:#22d3ee;
  }
  *{box-sizing:border-box;}
  body{margin:0;background:var(--bg);color:var(--fg);
       font-family:"PingFang SC","Heiti TC",-apple-system,"Segoe UI",Roboto,"Microsoft YaHei",sans-serif;}
  header{padding:22px 26px 12px;border-bottom:1px solid var(--line);
         background:linear-gradient(180deg,#161b22 0%,#0e1117 100%);}
  h1{margin:0 0 4px;font-size:20px;letter-spacing:.5px;}
  h1 span{color:var(--best);}
  .sub{color:var(--dim);font-size:12.5px;}
  .wrap{padding:18px 26px 60px;max-width:1500px;margin:0 auto;}
  .cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin-bottom:22px;}
  .card{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:13px 15px;}
  .card .k{color:var(--dim);font-size:11.5px;margin-bottom:6px;letter-spacing:.3px;}
  .card .v{font-size:21px;font-weight:600;font-variant-numeric:tabular-nums;}
  .card .v small{font-size:12px;color:var(--dim);font-weight:400;margin-left:3px;}
  .card.best .v{color:var(--best);}
  .card.accent .v{color:var(--accent);}
  section{background:var(--panel);border:1px solid var(--line);border-radius:12px;
          padding:16px 18px;margin-bottom:18px;}
  section h2{margin:0 0 4px;font-size:14.5px;font-weight:600;}
  section p.hint{margin:0 0 14px;color:var(--dim);font-size:12px;line-height:1.6;}
  .chartbox{position:relative;height:340px;}
  .chartbox.tall{height:430px;}
  /* 需要 x/y 等比例的图（赛道图、G-G 图）用正方形容器。
     光靠设置坐标轴范围还不够 —— 容器本身不是正方形的话，
     1 米横向和 1 米纵向占的像素数依然不同，赛道形状照样会被拉变形。 */
  .chartbox.square{position:relative;height:auto;width:100%;
                   max-width:620px;margin:0 auto;aspect-ratio:1/1;}
  .chartbox.wide-square{position:relative;height:auto;width:100%;
                        max-width:760px;margin:0 auto;aspect-ratio:1/1;}
  table{width:100%;border-collapse:collapse;font-size:12.5px;font-variant-numeric:tabular-nums;}
  th,td{padding:7px 9px;text-align:right;border-bottom:1px solid var(--line);white-space:nowrap;}
  th{color:var(--dim);font-weight:500;position:sticky;top:0;background:var(--panel);}
  th:first-child,td:first-child{text-align:left;}
  td.best{color:var(--best);font-weight:600;}
  tr:hover td{background:#1c2430;}
  .scroll{max-height:460px;overflow:auto;}
  .warn{background:#3d2a10;border:1px solid #6b4a15;color:#f0c674;
        padding:11px 14px;border-radius:8px;font-size:12.5px;margin-bottom:16px;line-height:1.7;}
  .pill{display:inline-block;padding:1px 7px;border-radius:20px;font-size:11px;
        background:#232a33;color:var(--dim);margin-left:6px;}

  /* 圈选择器：吸顶，滚到哪张图都能随手勾 */
  .picker{position:sticky;top:0;z-index:20;background:var(--bg);
          border:1px solid var(--line);border-radius:12px;padding:12px 16px 11px;
          margin-bottom:18px;box-shadow:0 10px 18px -14px #000;}
  .picker .row{display:flex;align-items:baseline;gap:10px;flex-wrap:wrap;}
  .picker h2{margin:0;font-size:14px;font-weight:600;}
  .picker .count{color:var(--dim);font-size:12px;font-variant-numeric:tabular-nums;}
  .lapchips{display:flex;flex-wrap:wrap;gap:7px;margin:10px 0 9px;}
  .lapchip{display:inline-flex;align-items:center;gap:6px;cursor:pointer;
           background:var(--panel);border:1px solid var(--line);border-radius:8px;
           padding:4px 10px 4px 7px;font-size:12.5px;user-select:none;
           font-variant-numeric:tabular-nums;color:var(--dim);}
  .lapchip:hover{border-color:#39414d;}
  .lapchip.on{color:var(--fg);border-color:#39414d;background:#1c2430;}
  .lapchip input{accent-color:var(--accent);margin:0;cursor:pointer;}
  .lapchip em{font-style:normal;color:var(--dim);font-size:11.5px;}
  .lapchip.on em{color:#a9b4c0;}
  .lapchip.best span{color:var(--best);font-weight:600;}
  .pickerbtns{display:flex;gap:7px;flex-wrap:wrap;}
  .pickerbtns button{background:var(--panel);color:var(--dim);border:1px solid var(--line);
                     border-radius:7px;padding:4px 11px;font-size:12px;cursor:pointer;
                     font-family:inherit;}
  .pickerbtns button:hover{color:var(--fg);border-color:#39414d;background:#1c2430;}
  .picker .hint{margin:9px 0 0;color:var(--dim);font-size:11.5px;line-height:1.6;}

  /* 「单圈 HUD 视频」和「改计时线」两排控件共用一套样式 */
  .hudrow,.gatebar{display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin-top:12px;}
  .hudrow select,.hudrow button,.gatebar button{background:var(--panel);color:var(--fg);
        border:1px solid var(--line);border-radius:7px;padding:6px 11px;
        font-size:12.5px;font-family:inherit;}
  .hudrow select{cursor:pointer;min-width:190px;}
  .hudrow button,.gatebar button{cursor:pointer;}
  .hudrow button:hover,.gatebar button:hover{background:#1c2430;border-color:#39414d;}
  .hudrow button.primary,.gatebar button.primary{background:#1f6feb;border-color:#2a7bf0;color:#fff;font-weight:600;}
  .hudrow button.primary:hover,.gatebar button.primary:hover{background:#2a7bf0;border-color:#3b86f5;}
  .hudrow button:disabled,.gatebar button:disabled{opacity:.45;cursor:not-allowed;}
  .hudrange,.gaterange{color:var(--dim);font-size:12px;font-variant-numeric:tabular-nums;}
  .gaterange b{color:var(--fg);}
  .gaterange .ok{color:#3fb950;}
  .gaterange .bad{color:#f0c674;}

  /* 起点线滑动条 + 对应那一帧的画面 */
  .gateslider{display:flex;align-items:center;gap:10px;margin-top:14px;flex-wrap:wrap;}
  .gateslider label{color:var(--dim);font-size:12.5px;white-space:nowrap;}
  .gateslider input[type=range]{flex:1 1 160px;min-width:120px;accent-color:var(--accent);
        cursor:pointer;height:22px;}
  .gateslider input[type=range]:disabled{cursor:not-allowed;opacity:.45;}
  .gateslider .gaterange{min-width:168px;}
  .gateview{margin-top:11px;}
  .gateview img{display:none;width:100%;border:1px solid var(--line);
        border-radius:9px;background:#0b0e13;}
  .gateview img.on{display:block;}
  .gateview p{margin:7px 0 0;color:var(--dim);font-size:11.5px;line-height:1.65;}
  .hudbar{height:6px;background:#232a33;border-radius:4px;overflow:hidden;margin-top:11px;}
  .hudbar i{display:block;height:100%;width:0;background:var(--accent);transition:width .4s;}
  .hudmsg{margin:9px 0 0;font-size:12.5px;color:var(--dim);line-height:1.75;}
  .hudmsg b{color:var(--fg);}
  .hudmsg .ok{color:#3fb950;}
  .hudmsg .bad{color:#f0c674;}
  .hudmsg a{color:var(--accent);}
  button.mini{background:transparent;border:1px solid var(--line);color:var(--dim);
        border-radius:6px;padding:2px 8px;font-size:11.5px;font-family:inherit;cursor:pointer;}
  button.mini:hover{color:var(--fg);border-color:#39414d;background:#1c2430;}

  /* “其他文件”区块：指向 charts/ 与 tables/ 里的产物 */
  section h3{margin:15px 0 7px;font-size:12px;font-weight:600;color:var(--dim);letter-spacing:.4px;}
  section h3:first-of-type{margin-top:4px;}
  .files{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:5px 18px;}
  .files a{display:block;color:var(--fg);text-decoration:none;font-size:12.5px;
           padding:5px 9px;border-radius:7px;border:1px solid transparent;}
  .files a:hover{background:#1c2430;border-color:var(--line);}
  .files a span{color:var(--dim);margin-left:8px;font-size:11.5px;}

  /* ---- 离线单文件版（dashboard_offline.html）----
     这一版不联网、也不需要本地服务：交互图换成内嵌的静态大图，
     出片 / 改计时线这些依赖服务的区块直接藏掉。
     模板只有一份，靠 <body class="offline"> 切换 —— 别为它再抄一份 HTML。 */
  .offbanner{display:none;}
  body.offline .offbanner{display:block;}
  .offbanner{background:#1c2430;border:1px solid var(--line);border-radius:10px;
             padding:11px 14px;margin-bottom:16px;color:var(--dim);
             font-size:12.5px;line-height:1.7;}
  .offbanner b{color:var(--fg);}
  .shots details{border:1px solid var(--line);border-radius:10px;padding:9px 12px;
                 margin-bottom:9px;background:#12171f;}
  .shots summary{cursor:pointer;font-size:13px;outline:none;}
  .shots summary span{color:var(--dim);margin-left:8px;font-size:11.5px;}
  .shots img{display:block;width:100%;height:auto;margin-top:10px;
             border-radius:7px;background:#fff;}
  body.offline .chartsec,
  body.offline #hudSec,
  body.offline #picker,
  body.offline #gateTool,
  body.offline .gatebar{display:none;}
  /* 逐圈明细表的最后一列是「出片」按钮，离线版用不上 */
  body.offline #tLap th:last-child,
  body.offline #tLap td:last-child{display:none;}
</style>
</head>
<body class="__BODYCLASS__">
<header>
  <h1>卡丁车遥测分析 <span>__BESTLAP__</span></h1>
  <div class="sub">__SOURCE__ · 共 __NLAPS__ 圈 · 里程 __DIST__ m · __DATE__</div>
</header>
<div class="wrap">

  __OFFLINE_BANNER__

  <noscript><div class="warn" style="margin-bottom:16px;">这个页面的表格要靠
  JavaScript 画出来，而当前阅读器禁用了脚本。请用浏览器打开，或换一个支持 JS
  的文件管理器（例如 iPad 上的 Documents by Readdle）。</div></noscript>

  <div id="nodata"></div>

  <div class="cards">
    __CARDS__
  </div>

  __OFFLINE_GALLERY__

  <!-- 赛道俯视图放在最前面：先定下计时线位置，再去选「显示哪几圈」才有意义 -->
  <section class="chartsec">
    <h2>赛道俯视图</h2>
    <p class="hint">颜色代表速度。白色的短直线是计时线（起点线），标注是识别出的弯道。x/y 轴等比例，所以赛道形状没有变形。<b>想换起点线就点下面的「选择起点线…」</b>——拖到车压过发车线的那一瞬间，看画面确认，再点「用这一帧当起点线」，整场会重新切圈。不改的话它是收着的，不占地方。</p>
    <div class="chartbox wide-square"><canvas id="cMap"></canvas></div>

    <div class="gatebar">
      <button id="gateToggle" type="button" aria-expanded="false" aria-controls="gateTool" disabled>选择起点线…</button>
      <span class="gaterange" id="gateMsg"></span>
    </div>

    <div id="gateTool" hidden>
      <div class="gateslider">
        <label for="gateT">起点线在视频的第</label>
        <input type="range" id="gateT" min="0" max="0" step="0.01" value="0" disabled>
        <span class="gaterange" id="gateTime">—</span>
        <button class="mini" id="gatePrev" type="button" title="上一帧（←）">‹ 一帧</button>
        <button class="mini" id="gateNext" type="button" title="下一帧（→）">一帧 ›</button>
      </div>
      <div class="gateview">
        <img id="gateShot" alt="起点线所在那一帧的画面">
        <p id="gateShotHint">拖动滑动条，或用鼠标点一下滑动条后按 ← → 逐帧微调（按住 Shift 是 1 秒），这里会显示那一瞬间的画面。</p>
      </div>
      <div class="gatebar">
        <button class="primary" id="gateApply" type="button" disabled>用这一帧当起点线</button>
        <button id="gateReset" type="button">恢复自动</button>
      </div>
    </div>
  </section>

  <section class="picker" id="picker" hidden>
    <div class="row">
      <h2>选择要显示的圈</h2>
      <span class="count" id="pickerCount"></span>
    </div>
    <div class="lapchips" id="lapPicker"></div>
    <div class="pickerbtns" id="pickerBtns">
      <button type="button" data-act="all">全选</button>
      <button type="button" data-act="none">全不选</button>
      <button type="button" data-act="best">只看最快圈</button>
      <button type="button" data-act="top3">最快 3 圈</button>
      <button type="button" data-act="top5">最快 5 圈</button>
    </div>
    <p class="hint">勾选会同时作用到下面所有「每圈一条线」的图表：速度—距离曲线、时间差、每圈走线、每圈走线偏差。<b>点任意一张图的图例效果完全一样</b>，两边是同步的（圈速分布、G-G 图、赛道俯视图不受影响 —— 它们不是按圈拆的）。</p>
  </section>

  <section id="hudSec">
    <h2>单圈 HUD 视频</h2>
    <p class="hint">选一圈，点按钮就生成这一圈的 HUD 叠加视频，自动在本圈前后各留 <b>__PAD__</b> 秒（过线那一瞬间才不会被切掉）。下拉里第一项是<b>整段视频</b>，就是把全片都烧上 HUD。<b>只出片</b>，不会重跑分析、也不会重新生成图表和看板。</p>
    <div class="hudrow">
      <select id="hudLap"></select>
      <button class="primary" id="hudGo" type="button">生成 HUD 视频</button>
      <button id="hudCancel" type="button" hidden>取消</button>
      <span class="hudrange" id="hudRange"></span>
    </div>
    <div class="hudbar" id="hudBar" hidden><i id="hudBarFill"></i></div>
    <div class="hudmsg" id="hudMsg"></div>
  </section>

  <section class="chartsec">
    <h2>圈速分布</h2>
    <p class="hint">紫柱是最快圈。虚线是平均圈、理论最佳和连续分段最佳。非正常圈（如出场圈）已从图中移除，避免把纵轴拉开、其余柱子被挤成一条线；它们在下面的表格里仍完整保留。</p>
    <div class="chartbox"><canvas id="cLapTime"></canvas></div>
  </section>

  <section class="chartsec">
    <h2>速度—距离曲线</h2>
    <p class="hint">点击下方图例可以隐藏/显示某几圈。灰色竖带是识别出的弯道区间。曲线越重合，说明走线越一致。</p>
    <div class="chartbox tall"><canvas id="cSpeed"></canvas></div>
  </section>

  <section class="chartsec">
    <h2>相对最快圈的时间差</h2>
    <p class="hint">曲线上升 = 从这一点开始正在丢时间；下降 = 正在把时间追回来。看得最清楚的一栏。</p>
    <div class="chartbox tall"><canvas id="cDelta"></canvas></div>
  </section>

  <section class="chartsec">
    <h2>G-G 图（摩擦圆）</h2>
    <p class="hint">横轴 = 横向 G（左转为正），纵轴 = 纵向 G（加速为正）。两轴等比例，外沿表示本场实际观测范围。</p>
    <div class="chartbox square"><canvas id="cGG"></canvas></div>
  </section>

  <section class="chartsec">
    <h2>每圈走线</h2>
    <p class="hint">把每一圈的实测轨迹叠在一起（各圈按"距起点线的距离"对齐）。点击图例可以隐藏/显示某几圈。<b>线条几乎重合是正常的</b> —— GPS 单点噪声就有 1~3 米，真实走线差异往往只有零点几米，光看形状分不出差别，要看下面那张偏差图。x/y 轴等比例。</p>
    <div class="chartbox square"><canvas id="cLines"></canvas></div>
  </section>

  <section class="chartsec">
    <h2>每圈走线偏差</h2>
    <p class="hint">每一圈相对<b>平均走线</b>的横向偏移：正 = 在平均线左侧，负 = 右侧。这是看走线差异真正管用的一张 —— 定位漂移也会影响偏差，可在页尾查看整圈平移诊断。</p>
    <div class="chartbox tall"><canvas id="cDev"></canvas></div>
  </section>

  <section>
    <h2>逐弯顶点速度</h2>
    <p class="hint">每个弯里速度最低的那一点。同一弯各圈差别越大，说明这个弯还没形成稳定跑法。</p>
    <div class="scroll"><table id="tCorner"></table></div>
  </section>

  <section>
    <h2>逐圈明细</h2>
    <p class="hint">标有 <b>*</b> 的圈（灰色）是出场圈之类的非正常圈，不计入稳定性统计，也不出现在上面的图表里。</p>
    <div class="scroll"><table id="tLap"></table></div>
  </section>

__FILES__</div>

<script>
// ---------- 页面与服务的生死绑定 ----------
// 用 rapp/app.py（双击 启动.command 的那个）时，服务和页面是绑在一起的：
// 页面关掉，服务跟着退出 —— 否则用户每次用完都得自己去找进程杀。
// 但命令行 --serve 是刻意要长期开着的，所以靠 /api/ping 里的 app 标记区分，
// 不是 app 起的服务，这段代码什么都不做。
// 用 sendBeacon 而不是普通 fetch：页面关闭时普通请求会被浏览器掐断，
// sendBeacon 是专为"最后一句话"设计的，一定会发出去。
(function lifeLink(){
  let id = null;
  window.addEventListener("pagehide", () => {
    if (id) navigator.sendBeacon("api/bye?id=" + encodeURIComponent(id));
  });
  fetch("api/ping", {cache: "no-store"})
    .then(r => r.json())
    .then(info => {
      if (!info.app) return;                 // --serve / 双击打开离线看：不掺和
      return fetch("api/hello", {cache: "no-store"})
        .then(r => r.json())
        .then(h => {
          id = h.id;
          setInterval(() => {
            fetch("api/alive?id=" + id, {method: "POST"}).catch(() => {});
          }, 10000);
        });
    })
    .catch(() => {});
})();

const DATA = __DATA__;
// 离线单文件版：不加载 Chart.js，图表改用内嵌的静态大图（见页面上的静态图表区）
const OFFLINE_MODE = __OFFLINE_FLAG__;
// 图表只用有效圈：出场圈通常慢十几秒，画进来会把其他圈压成一堆
const LAPS = DATA.laps.filter(l => l.valid);
const SKIPPED = DATA.laps.filter(l => !l.valid).map(l => "#" + l.index).join(", ");
const SUFFIX = SKIPPED ? "（已排除非正常圈 " + SKIPPED + "）" : "";
const BEST = LAPS.length ? LAPS.reduce((a,b)=>b.duration_s<a.duration_s?b:a) : null;
const isBest = l => BEST && l.index === BEST.index;

// ---------- 单圈 HUD 视频 ----------
// 这一页是静态 HTML，浏览器不许它调 ffmpeg，所以真正的出片由 `analyze.py --serve`
// 挂起来的本地服务干（见 rapp/serve.py）。服务不在时按钮禁用，并告诉你该怎么起。
(function hudMaker(){
  const sel = document.getElementById("hudLap");
  if (!sel) return;
  const go = document.getElementById("hudGo");
  const cancelBtn = document.getElementById("hudCancel");
  const bar = document.getElementById("hudBar");
  const fill = document.getElementById("hudBarFill");
  const msg = document.getElementById("hudMsg");
  const rangeEl = document.getElementById("hudRange");

  const PAD = DATA.hud.pad;
  const DURATION = DATA.hud.duration;
  // 出片范围 = 本圈起止各留 PAD 秒，再截到时长以内。
  // 规则和 rapp/serve.py 的 lap_range() 必须一致，不然页面显示的和实际切的会不一样。
  const RANGE = {};
  DATA.laps.forEach(l => {
    RANGE[l.index] = [Math.max(0, l.t_start - PAD),
                      Math.min(DURATION, l.t_end + PAD)];
  });

  // 下拉第一项是整段视频（不加前后余量，就是全片）
  const fullOpt = document.createElement("option");
  fullOpt.value = "full";
  fullOpt.textContent = "整段视频 · " + (DURATION / 60).toFixed(1) + " 分钟";
  sel.appendChild(fullOpt);

  DATA.laps.forEach(l => {
    const o = document.createElement("option");
    o.value = String(l.index);
    o.textContent = "第 " + l.index + " 圈 · " + l.time + (l.valid ? "" : "（非正常圈）");
    sel.appendChild(o);
  });
  if (BEST) sel.value = String(BEST.index);

  let idleMsg = "";          // 默认提示语，选回单圈时恢复用
  let fullEst = null;         // 整段的耗时/体积粗估，ping 回来才知道

  const isFull = () => sel.value === "full";
  const targetName = () => isFull() ? "整段" : ("第 " + sel.value + " 圈");
  function fmtMin(sec) {
    if (sec < 90) return Math.round(sec) + " 秒";
    return (sec / 60).toFixed(sec < 600 ? 1 : 0) + " 分钟";
  }

  let server = null;     // ping 通了才有值
  let job = null;        // 正在跑的任务号
  let timer = null;

  const say = html => { msg.innerHTML = html; };

  function showRange() {
    if (isFull()) {
      rangeEl.textContent = "整段 0 → " + DURATION.toFixed(1) + " s（"
                          + (DURATION / 60).toFixed(1) + " 分钟）";
      if (fullEst) {
        say('<span class="bad">整段是全片，粗估要跑 ' + fmtMin(fullEst.sec)
            + "，输出大约 " + (fullEst.mb / 1024).toFixed(1) + " GB</span>"
            + "（估的是编码时间，用的是源视频分辨率）。");
      }
      return;
    }
    const r = RANGE[sel.value];
    rangeEl.textContent = r ? ("出片范围 " + r[0].toFixed(1) + " → " + r[1].toFixed(1)
                              + " s（含前后 " + PAD + " 秒）") : "";
    if (idleMsg) say(idleMsg);
  }

  function setBusy(on) {
    go.disabled = on || !server;
    sel.disabled = on;
    cancelBtn.hidden = !on;
    if (on) bar.hidden = false;
  }

  function poll() {
    if (!job) return;
    fetch("api/hud?id=" + job, {cache: "no-store"})
      .then(r => r.json())
      .then(j => {
        if (j.state === "running") {
          const pct = j.pct * 100;
          fill.style.width = pct.toFixed(0) + "%";
          say("正在生成" + j.label + "… <b>" + pct.toFixed(0) + "%</b>"
              + "（已用 " + fmtMin(j.elapsed) + "）<br>"
              + "编码用的是源视频分辨率，页面别关就行。");
          timer = setTimeout(poll, 700);
          return;
        }
        job = null;
        setBusy(false);
        if (j.state === "done") {
          fill.style.width = "100%";
          say('<span class="ok">✓ ' + j.label + " 生成好了</span>，用时 "
              + fmtMin(j.elapsed) + "。<br>"
              + '<a href="' + j.url + '" target="_blank">▶ 点这里播放</a><br>'
              + "文件：<b>" + j.path + "</b>");
        } else if (j.state === "cancelled") {
          bar.hidden = true;
          say("已取消，半成品已经删掉了。");
        } else {
          bar.hidden = true;
          say('<span class="bad">生成失败：</span>' + j.msg);
        }
      })
      .catch(() => {
        job = null;
        setBusy(false);
        bar.hidden = true;
        say('<span class="bad">和本地服务失去联系了。</span>检查终端里的服务是不是被关掉了。');
      });
  }

  function start() {
    if (!server) return;
    if (job) return;
    const full = isFull();
    const lap = full ? null : parseInt(sel.value, 10);
    setBusy(true);
    fill.style.width = "0%";
    say("正在准备" + targetName() + "…");
    fetch("api/hud", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(full ? {full: true} : {lap: lap})
    })
      .then(r => r.json())
      .then(j => {
        if (j.error) {
          setBusy(false);
          bar.hidden = true;
          say('<span class="bad">' + j.error + "</span>");
          return;
        }
        job = j.id;
        poll();
      })
      .catch(() => {
        setBusy(false);
        bar.hidden = true;
        say('<span class="bad">请求发不出去。</span>确认本地服务还在跑。');
      });
  }

  sel.addEventListener("change", showRange);
  go.addEventListener("click", start);
  cancelBtn.addEventListener("click", () => {
    if (!job) return;
    say("正在取消…");
    fetch("api/hud/cancel", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({id: job})
    }).catch(() => {});
  });
  // 逐圈明细表里的「出片」按钮：走事件委托，跟表格的渲染顺序无关
  document.addEventListener("click", ev => {
    const b = ev.target.closest("button[data-hudlap]");
    if (!b) return;
    sel.value = b.dataset.hudlap;
    showRange();
    if (!server) {
      say('<span class="bad">还没连上本地服务</span>，先按下面的办法把服务起起来。');
      return;
    }
    start();
  });

  // ---- 探活 ----
  fetch("api/ping", {cache: "no-store"})
    .then(r => r.json())
    .then(info => {
      server = info;
      fullEst = info.full_est || null;
      idleMsg = "本地服务已连上（" + (info.source || "源视频") + "）。"
              + "选好圈（或整段）点「生成 HUD 视频」就行。";
      setBusy(false);
      say(idleMsg);
      showRange();
    })
    .catch(() => {
      server = null;
      setBusy(false);
      go.disabled = true;
      say('<span class="bad">这一页不是从本地服务打开的，所以出片按钮用不了。</span><br>'
          + "在终端里带 <b>--serve</b> 跑一次（分析会重跑，几秒钟）：<br>"
          + "<b>.venv/bin/python analyze.py 你的视频.MP4 --serve</b><br>"
          + "然后用 <b>http://127.0.0.1:8765/</b> 打开看板。"
          + "双击 html 文件不行 —— 浏览器不允许网页自己调用 ffmpeg。");
    });

  showRange();
})();

if (typeof Chart === "undefined") {
  // 离线单文件版是故意不带 Chart.js 的（图表已经换成静态大图），别在这里报错吓人
  if (!OFFLINE_MODE) {
    document.getElementById("nodata").innerHTML =
      '<div class="warn">图表库（Chart.js）加载失败 —— 当前处于离线状态。' +
      '页面下方的两张表格仍然可以正常查看。联网后刷新即可恢复图表。</div>';
  }
} else {

const PURPLE = "#a855f7";
const PALETTE = ["#3b82f6","#f97316","#22c55e","#ef4444","#a855f7","#14b8a6",
                 "#eab308","#ec4899","#64748b","#8b5cf6","#06b6d4","#f43f5e",
                 "#84cc16","#6366f1"];
const color = (i, l) => isBest(l) ? PURPLE : PALETTE[i % PALETTE.length];

Chart.defaults.color = "#8b949e";
Chart.defaults.borderColor = "#232a33";
Chart.defaults.font.family = '"PingFang SC","Heiti TC",sans-serif';

// ---------- 弯道区间底纹：写成一个内联插件，所有图表共用 ----------
const bandPlugin = {
  id: "bands",
  beforeDatasetsDraw(chart, args, opts) {
    const bands = (opts && opts.bands) || [];
    if (!bands.length) return;
    const {ctx, chartArea: a, scales} = chart;
    if (!a || !scales.x) return;
    ctx.save();
    ctx.fillStyle = "rgba(255,255,255,0.045)";
    for (const [s, e] of bands) {
      const x0 = scales.x.getPixelForValue(s), x1 = scales.x.getPixelForValue(e);
      ctx.fillRect(x0, a.top, Math.max(x1 - x0, 1), a.bottom - a.top);
    }
    ctx.restore();
  }
};
Chart.register(bandPlugin);

// ---------- 水平参考线：平均圈 / 理论最佳 / 连续分段最佳 ----------
const refLinePlugin = {
  id: "refLines",
  afterDatasetsDraw(chart, args, opts) {
    const lines = (opts && opts.lines) || [];
    if (!lines.length) return;
    const {ctx, chartArea: a, scales} = chart;
    if (!a || !scales.y) return;
    ctx.save();
    ctx.font = "11px 'PingFang SC',sans-serif";
    ctx.textBaseline = "bottom";
    for (const ln of lines) {
      if (ln.y == null || !isFinite(ln.y)) continue;
      const y = scales.y.getPixelForValue(ln.y);
      if (y < a.top || y > a.bottom) continue;
      ctx.strokeStyle = ln.color;
      ctx.lineWidth = 1.4;
      ctx.setLineDash(ln.dash || []);
      ctx.beginPath(); ctx.moveTo(a.left, y); ctx.lineTo(a.right, y); ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = ln.color;
      ctx.fillText(ln.text, a.right - ctx.measureText(ln.text).width - 6, y - 3);
    }
    ctx.restore();
  }
};
Chart.register(refLinePlugin);

// ---------- 圈选择开关 ----------
// 下面所有「每圈一条线」的图表共用这一份状态。点勾选框和点图例是同一件事：
// 都改这一份状态，然后统一刷所有注册过的图表 —— 两边永远不会不同步。
const lapOn = new Map();
LAPS.forEach(l => lapOn.set(l.index, true));
const LAP_CHARTS = [];   // [{chart, laps: [圈号, ...]}]，laps[i] 是第 i 个 dataset 对应的圈号

function applyLapSelection() {
  for (const item of LAP_CHARTS) {
    item.chart.data.datasets.forEach((ds, i) => {
      const idx = item.laps[i];
      ds.hidden = idx === undefined ? false : !lapOn.get(idx);
    });
    item.chart.update("none");
  }
  syncPicker();
}

function toggleLap(idx, force) {
  lapOn.set(idx, force === undefined ? !lapOn.get(idx) : !!force);
  applyLapSelection();
}

// 注册一张"按圈拆"的图表：接管它的图例点击（改成切全局选择），
// 并记下 dataset 序号 → 圈号 的映射（各图表的映射并不一样：
// Delta 图就刻意不含最快圈，因为自己减自己是恒为 0 的一条直线）。
function registerLapChart(chart, lapIdx) {
  if (chart.options.plugins && chart.options.plugins.legend) {
    chart.options.plugins.legend.onClick = (evt, item) => {
      const idx = lapIdx[item.datasetIndex];
      if (idx !== undefined) toggleLap(idx);
    };
  }
  LAP_CHARTS.push({chart, laps: lapIdx});
  return chart;
}

const pickerEl = document.getElementById("lapPicker");
function syncPicker() {
  pickerEl.querySelectorAll("input[data-lap]").forEach(inp => {
    const on = !!lapOn.get(+inp.dataset.lap);
    inp.checked = on;
    inp.parentElement.classList.toggle("on", on);
  });
  const n = [...lapOn.values()].filter(Boolean).length;
  document.getElementById("pickerCount").textContent =
    "已选 " + n + " / " + LAPS.length + " 圈" + (n ? "" : "（图表会是空的）");
}

(function initPicker(){
  if (!LAPS.length) return;
  document.getElementById("picker").hidden = false;
  pickerEl.innerHTML = LAPS.map(l =>
    '<label class="lapchip' + (isBest(l) ? " best" : "") + '">' +
      '<input type="checkbox" data-lap="' + l.index + '" checked>' +
      "<span>#" + l.index + (isBest(l) ? " ★" : "") + "</span>" +
      "<em>" + l.time + "</em>" +
    "</label>").join("");
  pickerEl.addEventListener("change", e => {
    if (e.target.matches("input[data-lap]")) toggleLap(+e.target.dataset.lap, e.target.checked);
  });
  document.getElementById("pickerBtns").addEventListener("click", e => {
    const act = e.target.dataset.act;
    if (!act) return;
    const byTime = [...LAPS].sort((a, b) => a.duration_s - b.duration_s);
    const pick = k => new Set(byTime.slice(0, k).map(l => l.index));
    if (act === "all") LAPS.forEach(l => lapOn.set(l.index, true));
    else if (act === "none") LAPS.forEach(l => lapOn.set(l.index, false));
    else if (act === "best") LAPS.forEach(l => lapOn.set(l.index, isBest(l)));
    else if (act === "top3" || act === "top5") {
      const keep = pick(act === "top3" ? 3 : 5);
      LAPS.forEach(l => lapOn.set(l.index, keep.has(l.index)));
    }
    applyLapSelection();
  });
  syncPicker();
})();

// ---------- 1. 圈速柱状图 ----------
const dur = LAPS.map(l => l.duration_s);
const refs = dur.concat([DATA.theoretical_best, DATA.rolling_best]);
const yLo = Math.min(...refs) - 0.6;
const yMax = Math.max(...refs) + 1.2;
new Chart(document.getElementById("cLapTime"), {
  type: "bar",
  data: {
    labels: LAPS.map(l => "#" + l.index),
    datasets: [{
      data: dur,
      backgroundColor: LAPS.map((l,i) => color(i,l)),
      borderRadius: 4,
      barPercentage: 0.72
    }]
  },
  options: {
    responsive: true, maintainAspectRatio: false,
    plugins: {
      legend: {display: false},
      tooltip: {callbacks: {label: c => LAPS[c.dataIndex].time + "  (" + c.parsed.y.toFixed(3) + " s)"}},
      refLines: {lines: [
        {y: DATA.mean_lap, color: "#8b949e", dash: [6,4], text: "平均 " + DATA.mean_lap_text},
        {y: DATA.theoretical_best, color: "#ef4444", dash: [2,3], text: "理论最佳 " + DATA.theoretical_best_text},
        {y: DATA.rolling_best, color: "#f59e0b", dash: [8,3,2,3], text: "连续分段最佳 " + DATA.rolling_best_text}
      ]}
    },
    scales: {
      y: {min: yLo, max: yMax, title: {display: true, text: "圈时 (s)"}}
    }
  }
});

// ---------- 2. 速度曲线 ----------
const speedSets = LAPS.map((l,i) => ({
  label: "#" + l.index + "  " + l.time,
  data: l.speed_kmh.map((v,j) => ({x: DATA.grid[j], y: v})),
  borderColor: color(i,l),
  backgroundColor: color(i,l),
  borderWidth: isBest(l) ? 2.6 : 1.2,
  pointRadius: 0, tension: 0.15, spanGaps: true
}));
const cSpeed = new Chart(document.getElementById("cSpeed"), {
  type: "line",
  data: {datasets: speedSets},
  options: {
    responsive: true, maintainAspectRatio: false,
    interaction: {mode: "index", intersect: false},
    plugins: {
      legend: {labels: {boxWidth: 14, boxHeight: 3, font: {size: 11}}},
      bands: {bands: DATA.corner_bands}
    },
    scales: {
      x: {type: "linear", title: {display: true, text: "距起点线距离 (m)"}},
      y: {title: {display: true, text: "速度 (km/h)"}}
    }
  }
});
registerLapChart(cSpeed, LAPS.map(l => l.index));

// ---------- 3. Delta 曲线 ----------
const deltaSets = LAPS.filter(l => !isBest(l)).map(l => {
  const i = LAPS.indexOf(l);
  return {
    label: "#" + l.index,
    data: l.delta_s.map((v,j) => ({x: DATA.grid[j], y: v})),
    borderColor: color(i,l), backgroundColor: color(i,l),
    borderWidth: 1.4, pointRadius: 0, tension: 0.15, spanGaps: true
  };
});
const cDelta = new Chart(document.getElementById("cDelta"), {
  type: "line",
  data: {datasets: deltaSets},
  options: {
    responsive: true, maintainAspectRatio: false,
    interaction: {mode: "nearest", intersect: false},
    plugins: {
      legend: {labels: {boxWidth: 14, boxHeight: 3, font: {size: 11}}},
      bands: {bands: DATA.corner_bands},
      tooltip: {callbacks: {label: c => c.dataset.label + "  " + (c.parsed.y>=0?"+":"") + c.parsed.y.toFixed(3) + " s"}}
    },
    scales: {
      x: {type: "linear", title: {display: true, text: "距起点线距离 (m)"}},
      y: {title: {display: true, text: "时间差 (s)"}}
    }
  }
});
// Delta 图刻意不含最快圈（自己减自己恒为 0），所以映射和别的图表不一样，
// 必须显式传它自己的圈号列表，不能假设跟 LAPS 的序号一一对应。
registerLapChart(cDelta, LAPS.filter(l => !isBest(l)).map(l => l.index));

// ---------- 4. G-G 图 ----------
const gg = DATA.gg;
new Chart(document.getElementById("cGG"), {
  type: "scatter",
  data: {datasets: [{
    label: "采样点",
    data: gg.lat.map((v,i) => ({x: v, y: gg.lon[i]})),
    pointRadius: 1.4,
    pointBackgroundColor: "rgba(59,130,246,0.35)",
    pointBorderWidth: 0
  }, {
    label: "本场观测包线",
    type: "line",
    data: gg.env_lat.map((v,i) => ({x: v, y: gg.env_lon[i]})),
    borderColor: "#ef4444", borderWidth: 2.4, pointRadius: 0, tension: 0.3, fill: false
  }]},
  options: {
    responsive: true, maintainAspectRatio: false,
    plugins: {legend: {labels: {boxWidth: 14, boxHeight: 3, font: {size: 11}}}},
    scales: {
      x: {title: {display: true, text: "横向 G   (正值 = 左转)"},
          min: -Math.ceil(gg.max), max: Math.ceil(gg.max)},
      y: {title: {display: true, text: "纵向 G   (正值 = 加速)"},
          min: -Math.ceil(gg.max), max: Math.ceil(gg.max)}
    }
  }
});

// ---------- 5. 赛道俯视图 ----------
const map = DATA.track_map;

// x/y 必须等比例，否则赛道形状会被拉变形（卡丁车场是细长形，拉伸后完全认不出来）。
// Chart.js 没有内置的"等比例坐标轴"选项，所以要两手都做：
//   · 数据窗口取成正方形：x、y 用**相同的半径**，取两者跨度里的较大值
//   · 容器也做成正方形（CSS aspect-ratio:1/1）
// 两者同时成立，1 米横向和 1 米纵向占的像素数才相同。
const mapX = map.x, mapY = map.y;
const mapXLo = Math.min(...mapX), mapXHi = Math.max(...mapX);
const mapYLo = Math.min(...mapY), mapYHi = Math.max(...mapY);
const mapCx = (mapXLo + mapXHi) / 2, mapCy = (mapYLo + mapYHi) / 2;
const mapHalf = Math.max(mapXHi - mapXLo, mapYHi - mapYLo) / 2 * 1.06;  // 留 6% 边距

new Chart(document.getElementById("cMap"), {
  type: "scatter",
  data: {datasets: [{
    label: "赛道",
    data: map.x.map((v,i) => ({x: v, y: map.y[i], s: map.speed_kmh[i]})),
    pointRadius: 3.2,
    pointBorderWidth: 0,
    pointBackgroundColor: map.speed_kmh.map(s => speedColor(s, map.vmin, map.vmax))
  }, {
    label: "起点线",
    type: "line",
    data: map.gate.map(p => ({x: p[0], y: p[1]})),
    borderColor: "#ffffff", borderWidth: 2.5, pointRadius: 0, fill: false
  }, {
    label: "候选计时线",
    type: "line",
    data: [],
    // 还没选位置之前它是空的，别在图例里占一个名字（选了之后 render() 会打开）
    showInLegend: false,
    borderColor: "#22d3ee", borderWidth: 3, pointRadius: 0, fill: false
  }]},
  options: {
    responsive: true, maintainAspectRatio: false,
    plugins: {
      legend: {labels: {boxWidth: 14, boxHeight: 3, font: {size: 11}}},
      tooltip: {callbacks: {label: c => c.datasetIndex === 0
        ? c.raw.s.toFixed(1) + " km/h"
        : (c.datasetIndex === 1 ? "当前计时线" : "候选计时线")}}
    },
    scales: {
      x: {min: mapCx - mapHalf, max: mapCx + mapHalf,
          title: {display: true, text: "东向 (m)"}},
      y: {min: mapCy - mapHalf, max: mapCy + mapHalf,
          title: {display: true, text: "北向 (m)"}}
    }
  }
});

// ---------- 手动改计时线：滑到"车压过发车线"的那一瞬间 ----------
// 为什么不用"在赛道图上点一下"：图上点的那一下和"视频里哪一刻"是两回事，
// 而且一像素就代表好几米，很难点准。换成拖时间轴之后，判断依据变成了**画面** ——
// 看一眼就知道车有没有压到线，而这恰恰是"起点线"的定义。
// 位置不用前端自己估：时间交给服务端反查（rapp/laps.py 的 gate_by_time），
// 它会吸附到最近的遥测采样点、用车的实际走向定过线方向，再把结果发回来。
//
// 平时这块是收起的（绝大多数人不会去动起点线，没必要占着半屏）；点「选择起点线…」
// 才展开，重算完自动收起 —— 重算会刷新页面，而刷新后本来就是收起状态。
(function gateMaker(){
  const msg = document.getElementById("gateMsg");
  const toggleBtn = document.getElementById("gateToggle");
  const tool = document.getElementById("gateTool");
  const slider = document.getElementById("gateT");
  const timeEl = document.getElementById("gateTime");
  const shot = document.getElementById("gateShot");
  const shotHint = document.getElementById("gateShotHint");
  const applyBtn = document.getElementById("gateApply");
  const resetBtn = document.getElementById("gateReset");
  const prevBtn = document.getElementById("gatePrev");
  const nextBtn = document.getElementById("gateNext");
  const mapChart = Chart.getChart("cMap");
  if (!msg || !slider || !mapChart) return;

  // 当前计时线的中点，用来算"新位置离它多远" —— 挪了十几米还是一百多米，
  // 一眼就知道自己是不是点错了地方。
  const curX = (map.gate[0][0] + map.gate[1][0]) / 2;
  const curY = (map.gate[0][1] + map.gate[1][1]) / 2;

  let server = null;      // ping 通了才有值
  let fps = 30, dur = 0;
  let want = null;        // 滑动条最后停在哪一刻
  let inflight = false;   // 有一次取画面还在路上
  let busy = false;       // 正在重算
  let open = false;       // 工具面板展开着吗

  const say = html => { msg.innerHTML = html; };
  const fmt = t => {
    const m = Math.floor(t / 60), s = t - m * 60;
    return m + ":" + (s < 10 ? "0" : "") + s.toFixed(3);
  };
  const showTime = () => {
    const t = slider.valueAsNumber;
    timeEl.innerHTML = "<b>" + fmt(t) + "</b>（第 " + Math.round(t * fps) + " 帧）";
  };

  function setOpen(v, keepMsg) {
    open = v;
    tool.hidden = !v;
    toggleBtn.textContent = v ? "收起" : "选择起点线…";
    toggleBtn.setAttribute("aria-expanded", v ? "true" : "false");
    if (v) {
      say("滑动滑动条找到车压过发车线的画面，再点「用这一帧当起点线」；"
          + "「恢复自动」退回自动搜到的那条线。");
      pump();
    } else if (!keepMsg) {
      say("");
    }
  }

  function render(j) {
    shot.src = "data:image/jpeg;base64," + j.jpg;
    shot.classList.add("on");
    shotHint.textContent = "画面是第 " + j.frame + " 帧（" + fmt(j.t) + "）；"
      + "对应的赛道位置取自最近的遥测点 " + fmt(j.snap_t) + "。";
    const d = Math.hypot(j.x - curX, j.y - curY);
    if (d > 2000) {
      // 起步那几秒 GNSS 常常还没定位，位置会飘到十万八千里去
      mapChart.data.datasets[2].data = [];
      mapChart.update("none");
      say('<span class="bad">这一刻遥测里没有有效定位</span>（取的位置离赛道太远），换个时刻再试。');
      return;
    }
    mapChart.data.datasets[2].data = j.line.map(p => ({x: p[0], y: p[1]}));
    mapChart.data.datasets[2].showInLegend = true;
    mapChart.update("none");
    say("已选 " + fmt(j.t) + "，距当前计时线 <b>" + d.toFixed(0) + " 米</b>"
        + (d < 3 ? "（基本还是现在这条线）" : "")
        + "。点「用这一帧当起点线」重算整场。");
  }

  // 拖动时一秒能发几十次 input，但取一帧要小半秒 —— 全发出去只会排成长队，
  // 画面越拖越滞后。所以同一时刻只留一个请求在飞，中间的位置直接覆盖掉，
  // 保证最后停下时看到的一定是最后一次停留的那一刻。
  function pump() {
    if (!open || inflight || want === null) return;
    inflight = true;
    const t = want;
    fetch("api/frame?t=" + t.toFixed(4), {cache: "no-store"})
      .then(r => r.json())
      .then(j => {
        inflight = false;
        if (j.error) { say('<span class="bad">取画面失败：</span>' + j.error); return; }
        render(j);
        if (want !== t) pump();          // 拖到别处了，接着取新的
      })
      .catch(() => {
        inflight = false;
        say('<span class="bad">取画面发不出去</span>，检查本地服务还在不在。');
      });
  }

  function setT(t, byUser) {
    want = Math.max(0, Math.min(dur, t));
    slider.value = String(want);
    want = slider.valueAsNumber;            // 读回浏览器按 step 吸附后的值
    if (!isFinite(want)) want = 0;
    showTime();
    if (byUser) applyBtn.disabled = false;
    pump();                                 // 收起状态下 pump 自己会直接返回
  }

  fetch("api/ping", {cache: "no-store"})
    .then(r => r.json())
    .then(info => {
      server = info;
      fps = info.fps || 30;
      dur = info.duration || 0;
      slider.min = "0";
      slider.max = String(dur);
      slider.step = String(1 / fps);        // 一格 = 一帧
      slider.disabled = false;
      resetBtn.disabled = false;
      toggleBtn.disabled = false;
      // 画面按服务端给的原宽度显示，别放大（放大了只是糊）
      if (info.frame_width) shot.style.maxWidth = info.frame_width + "px";
      // 先把滑动条放到当前计时线的那一刻；这时工具还收着，不会去取画面
      setT(info.gate_t || 0, false);
    })
    .catch(() => {
      server = null;
      slider.disabled = true;
      applyBtn.disabled = true;
      resetBtn.disabled = true;
      toggleBtn.disabled = true;
      prevBtn.disabled = nextBtn.disabled = true;
      say('<span class="bad">改起点线需要本地服务</span>：'
          + "用 <b>analyze.py 视频.MP4 --serve</b> 起一次，再从 http://127.0.0.1:8765/ 打开。");
    });

  toggleBtn.addEventListener("click", () => {
    if (!server || busy) return;
    setOpen(!open);
    if (open) slider.focus();
  });

  slider.addEventListener("input", () => setT(slider.valueAsNumber, true));

  // 方向键逐帧。全部自己处理再 preventDefault，免得浏览器也挪一次。
  // Shift 是 1 秒（60 帧），PageUp/PageDown 是 10 秒，Home/End 到两头。
  slider.addEventListener("keydown", e => {
    const sec = e.shiftKey ? 1 : 1 / fps;
    let d = 0;
    if (e.key === "ArrowLeft" || e.key === "ArrowDown") d = -sec;
    else if (e.key === "ArrowRight" || e.key === "ArrowUp") d = sec;
    else if (e.key === "PageDown") d = -10;
    else if (e.key === "PageUp") d = 10;
    else if (e.key === "Home") d = -dur;
    else if (e.key === "End") d = dur;
    else if (e.key === "Enter") { e.preventDefault(); applyBtn.click(); return; }
    else return;
    e.preventDefault();
    setT(slider.valueAsNumber + d, true);
  });

  prevBtn.addEventListener("click", () => { setT(slider.valueAsNumber - 1 / fps, true); slider.focus(); });
  nextBtn.addEventListener("click", () => { setT(slider.valueAsNumber + 1 / fps, true); slider.focus(); });

  applyBtn.addEventListener("click", () => {
    if (!server || busy) return;
    busy = true;
    applyBtn.disabled = resetBtn.disabled = toggleBtn.disabled = true;
    say("正在用「" + fmt(slider.valueAsNumber) + "」这一刻的位置重算整场…");
    fetch("api/gate", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({t: slider.valueAsNumber})
    })
      .then(r => r.json())
      .then(j => {
        if (j.error) {
          busy = false;
          applyBtn.disabled = false;
          resetBtn.disabled = false;
          toggleBtn.disabled = false;
          say('<span class="bad">重算失败：</span>' + j.error);
          return;
        }
        say('<span class="ok">✓ 已用新计时线重算</span>：' + j.n_laps + " 圈，最快 "
            + j.best_lap + "（第 " + j.best_lap_no + " 圈），平均 " + j.mean_lap
            + "，标准差 " + j.std_lap.toFixed(3) + " s。正在刷新页面…");
        // 重算完了就把选取工具收起来（keepMsg 保住上面那句结果），
        // 页面马上会刷新，刷新后也本来就是收起状态
        setOpen(false, true);
        setTimeout(() => location.reload(), 1600);
      })
      .catch(() => {
        busy = false;
        applyBtn.disabled = resetBtn.disabled = toggleBtn.disabled = false;
        say('<span class="bad">请求发不出去</span>，检查本地服务还在不在。');
      });
  });

  resetBtn.addEventListener("click", () => {
    if (!server || busy) return;
    busy = true;
    applyBtn.disabled = resetBtn.disabled = toggleBtn.disabled = true;
    say("正在恢复自动搜索的计时线…");
    fetch("api/gate", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({auto: true})
    })
      .then(r => r.json())
      .then(j => {
        if (j.error) {
          busy = false;
          applyBtn.disabled = resetBtn.disabled = toggleBtn.disabled = false;
          say('<span class="bad">恢复失败：</span>' + j.error);
          return;
        }
        say('<span class="ok">✓ 已恢复自动</span>：' + j.n_laps + " 圈，最快 "
            + j.best_lap + "。正在刷新页面…");
        setOpen(false, true);
        setTimeout(() => location.reload(), 1200);
      })
      .catch(() => {
        busy = false;
        applyBtn.disabled = resetBtn.disabled = toggleBtn.disabled = false;
        say('<span class="bad">请求发不出去</span>，检查本地服务还在不在。');
      });
  });
})();

function speedColor(s, lo, hi) {
  const t = Math.max(0, Math.min(1, (s - lo) / Math.max(hi - lo, 1e-6)));
  // turbo 色带的简化版：蓝 → 青 → 绿 → 黄 → 红
  const stops = [[48,88,200],[34,180,200],[60,200,110],[230,200,60],[225,60,45]];
  const f = t * (stops.length - 1);
  const i = Math.min(Math.floor(f), stops.length - 2);
  const k = f - i;
  const c = stops[i].map((v,j) => Math.round(v + (stops[i+1][j] - v) * k));
  return `rgb(${c[0]},${c[1]},${c[2]})`;
}

// ---------- 每圈走线：把各圈的实测轨迹叠在一起 ----------
// 各圈的轨迹已经在同一张距离网格上对齐（同一下标 = 距起点线同样的距离），
// 所以直接画就是从同一个起跑点出发的一束线。
const LINES = DATA.laps.filter(l => l.valid && l.path && l.path.length);
if (LINES.length && DATA.line_extent) {
  const ext = DATA.line_extent;
  const cLines = new Chart(document.getElementById("cLines"), {
    type: "line",
    data: {datasets: LINES.map((l, i) => ({
      label: "#" + l.index + " " + l.time + (isBest(l) ? " ★" : ""),
      data: l.path.map(p => ({x: p[0], y: p[1]})),
      borderColor: color(i, l),
      borderWidth: isBest(l) ? 3 : 1.4,
      pointRadius: 0, pointHitRadius: 0, fill: false, tension: 0
    }))},
    options: {
      responsive: true, maintainAspectRatio: false,
      interaction: {mode: "nearest", intersect: false},
      plugins: {
        legend: {labels: {boxWidth: 14, boxHeight: 3, font: {size: 11}}},
        tooltip: {callbacks: {label: c => c.dataset.label}}
      },
      // 等比例：x、y 用同一个半径（见 DATA.line_extent），容器再来一个正方形。
      // x 必须显式声明 type:"linear" —— line 类型的 x 轴**默认是 category**，
      // 而我们的 x 是 559xxx 这样的数值坐标，当成类别会变成几十万个刻度，
      // 曲线全挤到最左边（踩过）。scatter 默认就是 linear，所以赛道俯视图不用写。
      scales: {
        x: {type: "linear", min: ext.cx - ext.half, max: ext.cx + ext.half,
            title: {display: true, text: "东向 (m)"}},
        y: {min: ext.cy - ext.half, max: ext.cy + ext.half,
            title: {display: true, text: "北向 (m)"}}
      }
    }
  });
  registerLapChart(cLines, LINES.map(l => l.index));
}

// ---------- 每圈走线偏差：相对平均线的横向偏移 ----------
// 为什么单给一张：GPS 单点噪声 1~3 米，而真实走线差异往往只有零点几米 ——
// 在叠加图上噪声会把差异盖住，看起来"所有圈都跑在同一条线上"。
// 把相对平均线的偏移单独画出来，差异才量化得出来。
if (LINES.length) {
  const cDev = new Chart(document.getElementById("cDev"), {
    type: "line",
    data: {datasets: LINES.map((l, i) => ({
      label: "#" + l.index + " " + l.time + (isBest(l) ? " ★" : ""),
      data: (l.dev || []).map((v, k) => ({x: DATA.grid[k], y: v})),
      borderColor: color(i, l),
      borderWidth: isBest(l) ? 2.6 : 1.2,
      pointRadius: 0, pointHitRadius: 0, fill: false, tension: 0
    }))},
    options: {
      responsive: true, maintainAspectRatio: false,
      interaction: {mode: "nearest", intersect: false},
      plugins: {
        legend: {labels: {boxWidth: 14, boxHeight: 3, font: {size: 11}}},
        bands: {bands: DATA.corner_bands},
        tooltip: {callbacks: {
          label: c => c.dataset.label + "：" + (c.raw.y >= 0 ? "偏左 " : "偏右 ")
                      + Math.abs(c.raw.y).toFixed(2) + " m"
        }}
      },
      scales: {
        x: {type: "linear", title: {display: true, text: "距起点线 (m)"}},
        y: {title: {display: true, text: "相对平均走线的横向偏移 (m)"},
            ticks: {callback: v => v === 0 ? "0（平均线）" : v}}
      }
    }
  });
  registerLapChart(cDev, LINES.map(l => l.index));
}
}  // end Chart available

// ---------- 表格（不依赖 Chart.js） ----------
(function renderTables(){
  const fmt = v => (v===null||v===undefined) ? "—" : v;
  const td = (v, cls) => "<td" + (cls ? ' class="' + cls + '"' : "") + ">" + v + "</td>";

  // ---- 弯道表 ----
  const cHead = ["弯","方向","起点","顶点","长度","半径","顶点速度"].concat(
    DATA.laps.map(l => "#" + l.index)
  ).concat(["速度波动","刹车点离散"]);
  let html = "<thead><tr>" + cHead.map(h => "<th>" + h + "</th>").join("") + "</tr></thead><tbody>";
  for (const c of DATA.corners) {
    let row = "<tr>";
    row += td(c.index) + td(c.direction === "L" ? "左" : "右");
    row += td(c.d_start_m.toFixed(0)) + td(c.d_apex_m.toFixed(0));
    row += td((c.d_end_m - c.d_start_m).toFixed(0)) + td(fmt(c.radius_m));
    row += td(c.apex_avg_kmh.toFixed(1));
    c.apex_speed_kmh.forEach((v, i) => {
      row += td(v.toFixed(1), i === c.best_lap_idx ? "best" : "");
    });
    row += td(fmt(c.spread_kmh)) + td(fmt(c.brake_spread_m));
    html += row + "</tr>";
  }
  document.getElementById("tCorner").innerHTML = html + "</tbody>";

  // ---- 逐圈明细表 ----
  const lHead = ["圈号","圈时","Δ最快"].concat(DATA.sector_labels)
    .concat(["里程","极速","最慢","平均速","峰值横G","峰值刹G","峰值加速","速度增量","加速占比","出片"]);
  let h2 = "<thead><tr>" + lHead.map(h => "<th>" + h + "</th>").join("") + "</tr></thead><tbody>";
  for (const l of DATA.laps) {
    const delta = l.duration_s - BEST.duration_s;
    const dTxt = isBest(l) ? "—" : (delta >= 0 ? "+" : "") + delta.toFixed(3);
    const mark = l.valid ? "" : " *";
    const cls = !l.valid ? "dim" : (isBest(l) ? "best" : "");
    let row = "<tr>";
    row += td("#" + l.index + mark, cls);
    row += td(l.time, cls);
    row += td(dTxt, cls);
    l.sectors_s.forEach(s => row += td(s.toFixed(3), cls));
    row += td(l.length_m.toFixed(0), cls) + td(l.max_speed_kmh.toFixed(1), cls);
    row += td(l.min_speed_kmh.toFixed(1), cls) + td(l.avg_speed_kmh.toFixed(1), cls);
    row += td(l.peak_lat_g.toFixed(2), cls) + td(l.peak_brake_g.toFixed(2), cls);
    row += td(l.peak_accel_g.toFixed(2), cls) + td(l.speed_gain_ms.toFixed(0), cls);
    row += td(l.accel_time_pct.toFixed(0) + "%", cls);
    row += '<td><button type="button" class="mini" data-hudlap="' + l.index + '">出片</button></td>';
    h2 += row + "</tr>";
  }
  document.getElementById("tLap").innerHTML = h2 + "</tbody>";
})();
</script>
</body>
</html>
"""


def _subsample(arr: np.ndarray, n: int) -> np.ndarray:
    """把长数组抽稀到 n 个点，控制 HTML 体积。"""
    m = arr.size
    if m <= n:
        return arr
    idx = np.linspace(0, m - 1, n).astype(int)
    return arr[idx]


# 输出目录里图表 / 数据表的文件名 → 一句话说明。
# 看板只放"结论"，细节大图和原始数据留在这些文件里，所以页尾要给出入口。
_CHART_FILES = [
    ("lap_times.png", "圈速分布"),
    ("speed_trace.png", "速度—距离曲线"),
    ("delta.png", "相对最快圈的时间差"),
    ("gg_diagram.png", "G-G 摩擦圆"),
    ("track_map.png", "赛道俯视图"),
    ("lap_lines.png", "每圈走线对比"),
    ("gps_offsets.png", "GPS 偏移诊断与平移对照"),
    ("corner_apex.png", "逐弯顶点速度"),
]
_TABLE_FILES = [
    ("laps.csv", "每圈汇总"),
    ("corners.csv", "弯道 × 圈 明细"),
    ("laps_aligned_speed.csv", "距离对齐的速度"),
    ("laps_aligned_glat.csv", "距离对齐的横向 G"),
    ("telemetry.csv", "全场高频遥测"),
    ("analysis.json", "结构化结果，喂给别的工具"),
]


def _file_index(outdir: Path, *, inline: bool = False) -> str:
    """
    生成页尾的"其他文件"区块。

    inline=True 是给单文件离线版用的：图表已经用 _chart_gallery() 以 base64
    内嵌在正文里，这里不再列 charts/ 链接。CSV 不内嵌（能让文件大一倍，
    iPad 上也不打开 Excel），只留一句说明。

    联网版这边顺带列一个「离线版」下载链接 —— 只要 dashboard_offline.html
    在旁边（build_pair 会先建它），页面上就能直接拿。
    """
    if inline:
        return (
            "  <section>\n"
            "    <h2>原始数据</h2>\n"
            '    <p class="hint">单文件版没有把 CSV / JSON 打进来（那些是给 Excel / '
            "pandas 用的），它们在 Mac 上的 <code>tables/</code> 目录里；"
            "这一页的两张表已经包含同样的内容。</p>\n"
            "  </section>\n\n"
        )

    groups: list[str] = []
    for folder, title, items in (
        ("charts", "图表（点开看大图）", _CHART_FILES),
        ("tables", "数据表（Excel / pandas 可直接打开）", _TABLE_FILES),
    ):
        links = "".join(
            f'<a href="{folder}/{name}">{name}<span>{desc}</span></a>'
            for name, desc in items
            if (outdir / folder / name).exists()
        )
        if links:
            groups.append(f"<h3>{title}</h3><div class=\"files\">{links}</div>")
    if (outdir / "dashboard_offline.html").exists():
        groups.append(
            "<h3>离线版</h3><div class=\"files\">"
            '<a href="dashboard_offline.html">dashboard_offline.html'
            "<span>单文件，图表内嵌（AirDrop 到 iPad 直接看）</span></a></div>"
        )
    if not groups:
        return ""
    return (
        "  <section>\n"
        "    <h2>其他文件</h2>\n"
        '    <p class="hint">这一页只放结论。想要单张大图发朋友圈，或者拿原始数据自己做表，'
        "从下面拿 —— 它们都在本文件旁边的子目录里。</p>\n"
        "    " + "\n    ".join(groups) + "\n"
        "  </section>\n\n"
    )


def _chart_gallery(outdir: Path) -> str:
    """
    把 charts/ 里的 PNG **内嵌**成一组可展开的大图（单文件离线版用）。

    为什么要 base64 内嵌：iPad 上只需要 AirDrop 一个 HTML，不用连 charts/ 目录
    一起带过去。代价是文件大 2~3 MB（7 张图），完全可以接受。
    用 <details> 收起：七张全展开页面太长，点一张看一张更顺手。
    """
    import base64

    items: list[str] = []
    for name, desc in _CHART_FILES:
        p = outdir / "charts" / name
        if not p.exists():
            continue
        b64 = base64.b64encode(p.read_bytes()).decode("ascii")
        opened = " open" if not items else ""
        items.append(
            f'<details class="shot"{opened}><summary>{desc}'
            f'<span>{name}</span></summary>'
            f'<img src="data:image/png;base64,{b64}" alt="{desc}"></details>'
        )
    if not items:
        return ""
    return (
        '  <section class="shots">\n'
        "    <h2>图表</h2>\n"
        '    <p class="hint">单文件版把图直接嵌进了文件里（静态大图，点开看）。'
        "想要可缩放的交互版本，用 Mac 上的 dashboard.html。</p>\n"
        "    " + "\n    ".join(items) + "\n"
        "  </section>\n\n"
    )


_OFFLINE_BANNER = (
    '<div class="offbanner">这是<b>单文件离线版</b>：图表已经内嵌进来，不联网、'
    "也不需要本地服务，AirDrop 到 iPad 上直接打开就能看。"
    "「生成 HUD 视频」和「改计时线」在离线版里用不了（它们要调 Mac 上的 ffmpeg）；"
    "原始 CSV / JSON 也没有打进来，在 Mac 的输出目录里。</div>"
)


def _cards(sa: ana.SessionAnalysis) -> str:
    ls = sa.lapset
    t = ls.telemetry
    best = ls.best_lap
    max_lat = max((l.peak_lat_g for l in ls.laps), default=0.0)
    max_brk = max((l.peak_brake_g for l in ls.laps), default=0.0)
    max_spd = max((l.max_speed for l in ls.laps), default=0.0)

    items = [
        ("最快圈", laps.format_lap_time(best.duration) if best else "—",
         f"第 {best.index} 圈" if best else "", "best"),
        ("理论最佳圈", laps.format_lap_time(ls.theoretical_best), "各分段最好之和", ""),
        ("连续分段最佳", laps.format_lap_time(sa.rolling_best), "真实可达极限", "accent"),
        ("平均圈", laps.format_lap_time(ls.mean_lap), f"标准差 {ls.std_lap:.3f}s", ""),
        ("稳定性", f"{ls.std_lap / ls.mean_lap * 100:.2f}%" if ls.mean_lap else "—", "变异系数，越小越稳", ""),
        ("最高速度", f"{max_spd * 3.6:.1f}", "km/h", ""),
        ("最大横向G", f"{max_lat:.2f}", "g", ""),
        ("最大刹车G", f"{max_brk:.2f}", "g", ""),
    ]
    if t is not None and t.gfield is not None:
        items.append(("G 与 GPS 一致性", f"{t.gfield.quality:.2f}", "GPS 也参与方向估计", "accent"))

    out = []
    for k, v, sub, cls in items:
        small = f"<small>{sub}</small>" if sub else ""
        out.append(
            f'<div class="card {cls}"><div class="k">{k}</div>'
            f'<div class="v">{v}{small}</div></div>'
        )
    return "\n    ".join(out)


def _check_inline_js(html: str) -> str | None:
    """
    用 node 检查内嵌脚本的语法，返回错误信息（没问题则返回 None）。

    为什么要专门做这一步：看板的图表代码全是内嵌 JS，一旦有语法错误，
    整段脚本都不会执行，页面会变成"标题正常、表格能看、图表全白"。
    这种故障从 Python 侧完全看不出来 —— 文件生成成功了，HTML 也是合法的，
    必须真的把 JS 解析一遍才能发现。（踩过：两个 `const` 重名，
    `Identifier 'yLo' has already been declared`，五个图表全部不显示）
    """
    import re
    import shutil
    import tempfile

    node = shutil.which("node")
    if not node:
        return None  # 没装 node 就跳过，不影响出结果
    blocks = re.findall(r"<script>(.*?)</script>", html, re.S)
    if not blocks:
        return None

    with tempfile.NamedTemporaryFile(
        "w", suffix=".js", delete=False, encoding="utf-8"
    ) as f:
        f.write(blocks[-1])
        tmp = f.name
    try:
        proc = subproc.run([node, "--check", tmp], capture_output=True, text=True)
        if proc.returncode == 0:
            return None
        lines = [ln.strip() for ln in (proc.stderr or "").splitlines() if ln.strip()]
        # node 的输出顺序是「临时文件路径:行号」→ 源码 → 箭头 → 「SyntaxError: 说明」，
        # 真正有用的是最后那行，别把临时文件路径当成错误信息报给用户
        for ln in lines:
            if "Error" in ln:
                return ln
        return lines[0] if lines else "未知语法错误"
    except OSError:
        return None
    finally:
        Path(tmp).unlink(missing_ok=True)


def build(sa: ana.SessionAnalysis, path: str | Path, *, keep_laps: int = 16,
          points_per_lap: int = 260, hud_pad: float = 5.0,
          offline: bool = False) -> Path:
    """
    生成单文件 HTML 看板。

    keep_laps / points_per_lap 用来控制文件体积 —— 圈数太多或采样太密会让
    HTML 变得很大，浏览器渲染也会卡。默认值对 10~20 分钟的练习刚好。

    hud_pad 是「单圈 HUD 视频」在每圈前后各留的秒数，只影响页面上显示的范围，
    实际出片时以 serve.py 的值为准（两边同一个常量）。

    offline=True 生成的是**单文件离线版**：不加载 Chart.js、图表用 base64
    内嵌的静态大图、出片 / 改计时线这些依赖本地服务的区块藏起来。给 iPad
    或发给别人用 —— 一个文件就能看，不用带着 charts/ 和 tables/。
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ls = sa.lapset
    chartjs = ("" if offline else
               '<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js">'
               "</script>")

    laps_used = ls.laps[:keep_laps]
    grid = _subsample(ls.grid, points_per_lap)
    gi = np.linspace(0, ls.grid.size - 1, grid.size).astype(int)

    lap_json = []
    lap_objs: list[laps.Lap] = []
    for k, lap in enumerate(ls.laps):
        if lap not in laps_used:
            continue
        dl = sa.deltas[k]
        lap_objs.append(lap)
        lap_json.append({
            "index": lap.index,
            "valid": lap.valid,
            "duration_s": round(lap.duration, 3),
            "time": laps.format_lap_time(lap.duration),
            "t_start": round(lap.t_start, 3),
            "t_end": round(lap.t_end, 3),
            "sectors_s": [round(s, 3) for s in lap.sectors],
            "length_m": round(lap.length, 1),
            "max_speed_kmh": round(lap.max_speed * 3.6, 1),
            "min_speed_kmh": round(lap.min_speed * 3.6, 1),
            "avg_speed_kmh": round(float(np.mean(lap.speed)) * 3.6, 1),
            "peak_lat_g": round(lap.peak_lat_g, 2),
            "peak_brake_g": round(lap.peak_brake_g, 2),
            "peak_accel_g": round(lap.peak_accel_g, 2),
            "speed_gain_ms": round(lap.speed_gain_ms, 1),
            "accel_time_pct": round(lap.accel_time_pct, 1),
            "speed_kmh": [round(float(v), 2) for v in lap.speed[gi] * 3.6],
            "delta_s": [round(float(v), 3) for v in dl[gi]],
        })

    # ---- 每圈走线（交互图用）----
    # 「偏差」必须在这里算，而不能在图表 JS 里算：它是"各圈相对**平均走线**"的量，
    # 单独一圈算不出来。法向取 +落在行进方向左手边（正 = 偏左）。
    geo_laps = [l for l in lap_objs if l.valid and l.gx is not None]
    if geo_laps:
        mx = np.mean([l.gx for l in geo_laps], axis=0)
        my = np.mean([l.gy for l in geo_laps], axis=0)
        tgx, tgy = np.gradient(mx), np.gradient(my)
        tn = np.hypot(tgx, tgy)
        tn = np.where(tn < 1e-9, 1e-9, tn)
        nx_, ny_ = -tgy / tn, tgx / tn
    path_x: list[float] = []
    path_y: list[float] = []
    for item, lap in zip(lap_json, lap_objs):
        if lap.gx is None or not geo_laps:
            item["path"], item["dev"] = [], []
            continue
        item["path"] = [[round(float(lap.gx[i]), 1), round(float(lap.gy[i]), 1)]
                        for i in gi]
        off = (lap.gx - mx) * nx_ + (lap.gy - my) * ny_
        item["dev"] = [round(float(off[i]), 2) for i in gi]
        if lap.valid:
            path_x.extend(item["path"][j][0] for j in range(len(gi)))
            path_y.extend(item["path"][j][1] for j in range(len(gi)))

    lat, lon = ana.gg_points(ls)
    n_gg = 4000
    if lat.size > n_gg:
        gidx = np.linspace(0, lat.size - 1, n_gg).astype(int)
        lat, lon = lat[gidx], lon[gidx]
    ang, rad = ana.friction_envelope(*ana.gg_points(ls), bins=48)
    env_lat = (rad * np.cos(ang)).tolist() if ang.size else []
    env_lon = (rad * np.sin(ang)).tolist() if ang.size else []
    gg_max = float(max(np.max(np.abs(lat)) if lat.size else 1.0,
                       np.max(np.abs(lon)) if lon.size else 1.0))

    # 赛道俯视图：用所有有效圈的平均走线，单圈 GPS 轨迹毛刺太多
    valid_laps = [l for l in laps_used if l.valid and l.gx is not None]
    if valid_laps:
        cgx = np.mean([l.gx for l in valid_laps], axis=0)
        cgy = np.mean([l.gy for l in valid_laps], axis=0)
        csp = np.mean([l.speed for l in valid_laps], axis=0)
        tx, ty, tspd = _subsample(cgx, 700), _subsample(cgy, 700), _subsample(csp * 3.6, 700)
    else:
        tx = ty = tspd = np.zeros(0)

    g = ls.gate
    nvec = np.array([-g.direction[1], g.direction[0]])
    gate_line = [[g.x - nvec[0] * 14, g.y - nvec[1] * 14],
                 [g.x + nvec[0] * 14, g.y + nvec[1] * 14]]

    corner_json = []
    for c in sa.corners:
        corner_json.append({
            "index": c.index,
            "direction": "L" if c.direction > 0 else "R",
            "d_start_m": c.d_start,
            "d_apex_m": c.d_apex,
            "d_end_m": c.d_end,
            "radius_m": None if not np.isfinite(c.radius) else round(c.radius, 1),
            "apex_avg_kmh": round(float(np.mean(c.valid_apex_speed())) * 3.6, 1),
            "apex_speed_kmh": [round(float(v) * 3.6, 1) for v in c.apex_speed],
            "best_lap_idx": c.best_lap_position(),
            "spread_kmh": round(c.apex_spread() * 3.6, 2) if np.isfinite(c.apex_spread()) else None,
            "brake_spread_m": None if not np.isfinite(c.brake_spread()) else round(c.brake_spread(), 1),
        })

    data = {
        "grid": [round(float(v), 1) for v in grid],
        "laps": lap_json,
        "sector_labels": [f"分段{i + 1}" for i in range(ls.sector_count)],
        # 「单圈 HUD 视频」要用：每圈起止时刻（t_start/t_end）和视频总长，
        # 页面靠它们算出片范围。时长用遥测的，因为出片也是按遥测时间轴切的。
        "hud": {
            "pad": hud_pad,
            "duration": round(ls.telemetry.duration, 3) if ls.telemetry is not None
            else round(max((l.t_end for l in ls.laps), default=0.0), 3),
        },
        "corner_bands": [[round(c.d_start, 1), round(c.d_end, 1)] for c in sa.corners],
        # 每圈走线图的等比例坐标窗口：x、y 取同一个半径，容器再做正方形，
        # 两者同时成立 1 米横向和 1 米纵向才占同样多的像素（Chart.js 没有内置等比例轴）
        "line_extent": ({
            "cx": float((min(path_x) + max(path_x)) / 2),
            "cy": float((min(path_y) + max(path_y)) / 2),
            "half": float(max(max(path_x) - min(path_x),
                              max(path_y) - min(path_y)) / 2 * 1.06),
        } if path_x else None),
        "mean_lap": round(ls.mean_lap, 3) if np.isfinite(ls.mean_lap) else None,
        "mean_lap_text": laps.format_lap_time(ls.mean_lap),
        "theoretical_best": round(ls.theoretical_best, 3) if np.isfinite(ls.theoretical_best) else None,
        "theoretical_best_text": laps.format_lap_time(ls.theoretical_best),
        "rolling_best": round(sa.rolling_best, 3) if np.isfinite(sa.rolling_best) else None,
        "rolling_best_text": laps.format_lap_time(sa.rolling_best),
        "corners": corner_json,
        "gg": {"lat": [round(float(v), 3) for v in lat],
               "lon": [round(float(v), 3) for v in lon],
               "env_lat": [round(float(v), 3) for v in env_lat],
               "env_lon": [round(float(v), 3) for v in env_lon],
               "max": gg_max},
        "track_map": {
            "x": [round(float(v), 1) for v in tx],
            "y": [round(float(v), 1) for v in ty],
            "speed_kmh": [round(float(v), 1) for v in tspd],
            "vmin": float(np.min(tspd)) if tspd.size else 0.0,
            "vmax": float(np.max(tspd)) if tspd.size else 1.0,
            "gate": [[round(v, 1) for v in p] for p in gate_line],
        },
    }

    t = ls.telemetry
    title = f"卡丁车遥测分析 — {t.source if t else ''}" + ("（离线版）" if offline else "")
    html = (
        _TEMPLATE
        .replace("__CHARTJS_TAG__", chartjs)
        .replace("__BODYCLASS__", "offline" if offline else "")
        .replace("__OFFLINE_BANNER__", _OFFLINE_BANNER if offline else "")
        .replace("__OFFLINE_GALLERY__", _chart_gallery(path.parent) if offline else "")
        .replace("__OFFLINE_FLAG__", "true" if offline else "false")
        .replace("__DATA__", json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c"))
        .replace("__PAD__", f"{hud_pad:g}")
        .replace("__CARDS__", _cards(sa))
        .replace("__TITLE__", escape(title))
        .replace("__SOURCE__", escape(t.source) if t else "")
        .replace("__BESTLAP__", laps.format_lap_time(ls.best_lap.duration) if ls.best_lap else "—")
        .replace("__NLAPS__", str(len(ls.laps)))
        .replace("__DIST__", f"{float(t.dist[-1]):.0f}" if t else "—")
        .replace("__DATE__", __import__("datetime").datetime.now().strftime("%Y-%m-%d %H:%M"))
        .replace("__FILES__", _file_index(path.parent, inline=offline))
    )
    path.write_text(html, encoding="utf-8")

    # 安全网：真的把内嵌脚本解析一遍。语法错的话整个看板的图表都会白屏，
    # 而从 Python 这边看文件是正常生成的，根本看不出来。
    err = _check_inline_js(html)
    if err:
        what = "表格和图表" if offline else "图表"
        print(f"  ⚠ 看板内嵌脚本有语法错误，{what}将无法显示：{err}")
        print(f"    （文件已写在 {path}，但用浏览器打开会看到空白）")

    return path


def build_pair(
    sa: ana.SessionAnalysis, outdir: str | Path, *, keep_laps: int = 16,
    points_per_lap: int = 260, hud_pad: float = 5.0,
) -> tuple[Path, Path]:
    """
    一次生成两份看板，返回 (dashboard.html, dashboard_offline.html)。

    为什么两份都要：联网版能出片、能改计时线；离线版不联网、不需要服务，
    一个文件就能 AirDrop 到 iPad。模板只有一份，靠 offline 开关切换。

    先建离线版 —— 联网版的页尾要看到 dashboard_offline.html 在旁边，
    才会列出「离线版」的下载链接（见 _file_index）。
    """
    outdir = Path(outdir)
    offline = build(sa, outdir / "dashboard_offline.html", keep_laps=keep_laps,
                    points_per_lap=points_per_lap, hud_pad=hud_pad, offline=True)
    online = build(sa, outdir / "dashboard.html", keep_laps=keep_laps,
                   points_per_lap=points_per_lap, hud_pad=hud_pad)
    return online, offline


__all__ = ["build", "build_pair"]
