const byId = id => document.getElementById(id);
const runtimeURL = "race-local://runtime/";
let runtime;
let chartJS;
let reportHTML;
let dataset;
let filename;
let hudInfo;
let encoding = false;

async function getRuntime() {
  if (!runtime) runtime = (async () => {
    const script = document.createElement("script");
    script.src = runtimeURL + "pyodide.js";
    await new Promise((resolve, reject) => {
      script.onload = resolve;
      script.onerror = () => {
        script.remove();
        reject(Error("应用内的计算组件无法启动，请重新打开应用"));
      };
      document.head.append(script);
    });
    const py = await loadPyodide({indexURL: runtimeURL});
    await py.loadPackage(["numpy", "scipy", "matplotlib"]);
    // Python 压缩包与应用一起构建，嵌入 Web 页面，避免 file URL 的跨源限制。
    const binary = atob(globalThis.engineZip);
    py.unpackArchive(Uint8Array.from(binary, c => c.charCodeAt(0)), "zip");
    const chart = await fetch(runtimeURL + "chart.umd.min.js");
    if (!chart.ok) throw Error("应用缺少交互图表组件");
    chartJS = await chart.text();
    const font = await fetch(runtimeURL + "NotoSansSC-Regular.otf");
    if (font.ok) py.FS.writeFile("/NotoSansSC-Regular.otf", new Uint8Array(await font.arrayBuffer()));
    py.FS.mkdirTree("/home/pyodide/packaging/fonts");
    for (const name of ["NotoSansSC-Regular.otf", "NotoSansMono-Regular.ttf"]) {
      const response = await fetch(runtimeURL + name);
      if (response.ok) py.FS.writeFile("/home/pyodide/packaging/fonts/" + name, new Uint8Array(await response.arrayBuffer()));
    }
    return py;
  })().catch(error => {
    runtime = undefined;
    throw error;
  });
  return runtime;
}

const status = byId("status");
function setStatus(message, error = false) {
  window.webkit.messageHandlers.state.postMessage({message, error, ready: !!reportHTML, name: filename || "",
    laps: reportHTML ? hudInfo?.laps || [] : [], duration: hudInfo?.duration || 0});
  status.textContent = message;
  status.toggleAttribute("data-error", error);
}

function busy(active) {
  window.webkit.messageHandlers.activity.postMessage(active || encoding);

}

async function update(file, gate = null) {
  busy(true);
  if (file) {
    reportHTML = dataset = undefined;
    byId("report").hidden = true;
    byId("report").removeAttribute("srcdoc");

  }
  try {
    setStatus(file ? "读取 GoPro 遥测轨…" : "正在重新切圈和生成图表…");
    const payload = file && await readTelemetry(file);
    if (file) setStatus("正在初始化计算组件…");
    const py = await getRuntime();
    if (file) {
      filename = file.name.replace(/\.mp4$/i, "");
      py.globals.set("source_name", file.name);
      py.FS.writeFile("/input.gpmd", payload);
      setStatus("正在解析遥测并计算圈速…");
      await new Promise(resolve => setTimeout(resolve, 30));
      try {
        py.runPython("from pathlib import Path\nfrom engine import analyze_video, render\nanalyze_video(source_name, Path('/input.gpmd').read_bytes())");
      } finally {
        py.FS.unlink("/input.gpmd");
      }

    }
    if (gate !== null) py.globals.set("gate_s", gate);
    reportHTML = py.runPython(gate === null ? "render()" : "render(gate_s)");
    dataset = py.FS.readFile("/results.zip").slice();
    hudInfo = JSON.parse(py.FS.readFile("/hud.json", {encoding: "utf8"}));
    const interactive = "<script>" + chartJS.replace(/<\/script/gi, "<\\/script") + "</script>" +
      `<style>
        body.offline .chartsec, body.offline #picker:not([hidden]) {display:block}
        body.offline .offbanner, body.offline .shots .hint {display:none}
        .shots .shot:not(:has(img[alt="GPS 偏移诊断与平移对照"])) {display:none}
      </style>`;
    const gallery = reportHTML.match(/<section class="shots">[\s\S]*?<\/section>/);
    let embedded = reportHTML;
    if (gallery) embedded = embedded.replace(gallery[0], "").replace(
      '<table id="tCorner"></table></div>\n  </section>',
      section => section + gallery[0].replace("<h2>图表</h2>", "<h2>GPS 偏移诊断</h2>"));
    window.reportTemplate = embedded.replace("</head>", () => interactive + "</head>");
    showSection(window.currentSection || "总览");
    byId("report").hidden = false;
    setStatus(filename);
  } catch (error) {
    setStatus(error.message, true);
  } finally {
    busy(false);
  }
}

function share(ext, content) {
  try {
    window.webkit.messageHandlers.exportFile.postMessage({name: filename + ext, content});
  } catch (error) {
    setStatus(error.message, true);
  }
}

window.selectVideo = () => window.webkit.messageHandlers.selectVideo.postMessage(null);
window.openVideo = (name, size) => {
  return update({name, size, slice(start, end) {
    return {async arrayBuffer() {
      const response = await fetch("race-local://video/read?start=" + start + "&size=" + (end - start));
      if (!response.ok) throw Error("读取视频失败，请确认外置存储器仍已连接");
      return response.arrayBuffer();
    }};
  }});
};
window.hudFinished = error => {
  encoding = false;
  busy(false);
  setStatus(error || filename, !!error);
};
window.selectGate = () => window.webkit.messageHandlers.previewGate.postMessage(null);
window.useGateTime = time => update(null,time);
window.exportHTML = () => share(".html", reportHTML);
window.exportTables = () => {
  const blocks = [];
  for (let i = 0; i < dataset.length; i += 16384)
    blocks.push(String.fromCharCode(...dataset.subarray(i, i + 16384)));
  share(".zip", btoa(blocks.join("")));
};

window.showSection = section => {
  window.currentSection = section;
  if (!window.reportTemplate) return;
  const doc = new DOMParser().parseFromString(window.reportTemplate, "text/html");
  const groups = {"总览":["圈速分布"], "圈速对比":["圈速分布","速度—距离","相对最快圈","逐圈明细","选择要显示"],
    "走线与弯道":["赛道俯视","每圈走线","逐弯","GPS 偏移","选择要显示"], "G 值":["G-G 图"]};
  for (const item of doc.querySelectorAll("section")) {
    const title = item.querySelector("h2")?.textContent || "";
    if (!(groups[section] || []).some(prefix => title.includes(prefix))) item.style.setProperty("display","none","important");
  }
  const style = doc.createElement("style");
  style.textContent = "header,.offbanner{display:none!important}.wrap{max-width:1100px;margin:auto}body{background:#11171d}"+(section==="总览"?"":".cards{display:none}");
  doc.head.append(style);
  byId("report").srcdoc = "<!doctype html>"+doc.documentElement.outerHTML;
};
window.hudPNG = async (frame,w,h) => {
  const py = await runtime;
  return py.runPython("from engine import hud_png\nhud_png("+frame+","+w+","+h+")");
};
window.startHUD = (lap,destination) => {
  encoding = true; busy(false); setStatus("正在生成 HUD 叠加视频…");
  window.webkit.messageHandlers.exportHUD.postMessage({data:JSON.stringify(hudInfo),lap,destination});
};
