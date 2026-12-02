# CLAUDE.md

> 给在这个仓库里工作的 AI agent 的项目指南。
> 最后更新：2026-12-02，对应 **v0.2.0**（`bbfb941`）。
>
> 人看的详细说明在 [README.md](README.md)；本文件只记“从代码和 README 里不容易看出来”的约定、坑和当前状态。
> `HANDOFF.md` 是之前会话留下的本机交接草稿，**没有入库**。换一台机器 clone 下来不会有它，
> 不要把关键信息只留在 HANDOFF 里；两边冲突时以本文件 + `git log` + README 为准。
> 改了长期约定/踩坑经验，顺手更新本文件对应段落。

---

## 1. 项目是什么

把 GoPro 原始 MP4 里的 GPMF 遥测（GPS 约 10–18 Hz、IMU 200 Hz）解出来，算圈速、分段、
G 值、弯道、理论最佳圈，产出：

| 产物 | 说明 |
| --- | --- |
| 终端报表 | 圈速表、逐弯表、G 值一致性 |
| `tables/*.csv` + `analysis.json` | 给 Excel / pandas / 别的工具 |
| `charts/*.png` | 7 张静态图（圈速、速度、delta、G-G、赛道图、走线、弯顶） |
| `dashboard.html` | 交互版看板；配合 `--serve` 能出 HUD 片、改计时线 |
| `dashboard_offline.html` | 单文件离线版；图表 base64 内嵌，不联网，AirDrop 到 iPad 直接看 |
| `<视频名>_hud.mp4` | 可选；Pillow 画 HUD，ffmpeg 编码 |

默认输出到**源视频旁边**的 `<视频名>_out/`。用户是卡丁车爱好者，不是职业车队；
默认中文交流，代码注释和文档也用中文，并且要解释**为什么**，不是只写“做了什么”。

---

## 2. 三种入口，一条流水线

| 入口 | 命令 | 场景 |
| --- | --- | --- |
| 命令行 | `.venv/bin/python analyze.py 视频.MP4` | 主要用法 |
| 网页应用 | `.venv/bin/python -m rapp.app` 或双击 `启动.app` | 不想碰命令行 |
| 打包版 | macOS `.app` / Windows `.exe` | 从 Release 下载的用户 |

三者最终都走 `analyze.py` 的 `run_analysis(tel, video_path, source_name, args)`。
**分析、写文件、出片的逻辑只在这里实现一次**；不要在 `rapp/app.py` 里复制一份。

`rapp/app.py` 是“选择视频 → 调 run_analysis → 打开看板”的本地 GUI 外壳，它自己的
HTTP 服务和 `rapp/serve.py` 的看板服务是两套东西，别混。

---

## 3. 环境

- macOS（Apple Silicon）+ Python **3.13.2**，虚拟环境在 `.venv/`。
- 新机器第一次：

  ```bash
  python3.13 -m venv .venv
  .venv/bin/pip install -r requirements.txt
  brew install ffmpeg        # 只跑源码需要；打包版自带 ffmpeg
  ```

  Windows 上把 `.venv/bin/python` 换成 `.venv\Scripts\python`；`启动.app` 只在 macOS 有。
- 运行依赖：`numpy>=1.26 scipy>=1.11 matplotlib>=3.8 pillow>=10.0`（`requirements.txt`）。
- 打包依赖：`pyinstaller>=6.0`（`packaging/requirements.txt`）。
- 源码运行需要 `ffmpeg` / `ffprobe`，本机在 `/opt/homebrew/bin`（`brew install ffmpeg`）。
  打包产物里已经带静态 ffmpeg，用户不用另装。
- **没有装 pytest**。8 个测试都能直接用 `python -m tests.test_xxx` 跑（见 §7）。
- `video/`、`*_out/`、`dist/`、`build/`、`packaging/{ffmpeg,fonts,icon,cache,matplotlib}/`
  都在 `.gitignore` 里；样例 `video/GX010047.MP4` 4.6 GB，**不在仓库里**。
  换机器后没有真实素材是正常的：用 `--demo`，或者自己拷一段 GoPro 原始 MP4。
- 打包缓存（`packaging/ffmpeg` 约 99 MB、`fonts` 约 8.4 MB）也不要提交。

---

## 4. 常用命令

```bash
# 环境自检（不需要视频）
.venv/bin/python analyze.py --selftest

# 合成数据看全套输出（没有真实视频时用这个）
.venv/bin/python analyze.py --demo

# 完整分析
.venv/bin/python analyze.py video/GX010047.MP4

# 只做一小段 HUD（最常用；全片 4K 很慢）
.venv/bin/python analyze.py video/GX010047.MP4 \
    --overlay --overlay-range 120,123 --overlay-preset veryfast

# 看板里能点按钮出片 / 拖滑动条改计时线
.venv/bin/python analyze.py video/GX010047.MP4 --serve

# 排查视频里有没有遥测轨 / 有哪些候选起点线
.venv/bin/python analyze.py video/GX010047.MP4 --list-streams
.venv/bin/python analyze.py video/GX010047.MP4 --list-gates

# 测试（逐个跑；pytest 未装）
.venv/bin/python -m tests.test_gpmf
.venv/bin/python -m tests.test_paths
.venv/bin/python -m tests.test_no_console
.venv/bin/python -m tests.test_subprocess_hygiene
.venv/bin/python -m tests.test_hud_fonts
.venv/bin/python -m tests.test_hud_map
.venv/bin/python -m tests.test_offline_html
.venv/bin/python -m tests.test_icon

# 静态检查（无输出 = 通过）
.venv/bin/python -m pyflakes analyze.py rapp packaging tests
```

`--overlay-fps` 基本不提速：输出帧率跟源视频，HUD 少刷几次不会少编码帧。
真正有效的是 `--overlay-range` 和 `--overlay-preset veryfast`。

---

## 5. 代码地图

| 模块 | 职责 | 关键入口 |
| --- | --- | --- |
| `rapp/gpmf.py` | 私有 GPMF 二进制解析 | `read_streams()`、`parse_gpmf()` |
| `rapp/telemetry.py` | 多路传感器对齐成一张表 | `load()` → `Telemetry` (t/x/y/speed/dist…) |
| `rapp/geo.py` | 经纬度 → 平面米制 | 投影、去异常点 |
| `rapp/imu.py` | 扣重力、投影成纵向/横向 G | `gravity_from_grav()`、`velocity_frame_g()` |
| `rapp/laps.py` | 找计时线、切圈、分段 | `compute_lapset()`、`find_gate()`、`search_gates()` |
| `rapp/analysis.py` | 弯道、摩擦圆、理论最佳圈 | `analyze()` → `SessionAnalysis` |
| `rapp/report.py` | 终端报表 + CSV/JSON | `print_report()`、`export_csv()`、`export_json()` |
| `rapp/charts.py` | 7 张 matplotlib 图 | `make_all()` |
| `rapp/dashboard.py` | 单文件 HTML 看板（在线/离线共用模板） | `build()`、`build_pair()` |
| `rapp/overlay.py` | HUD 逐帧绘制 + ffmpeg 烧录 | `burn()`、`render_hud_frame()`、`_TrackView` |
| `rapp/serve.py` | 看板的本地服务（出片/改计时线） | `run()`、`build_state()`、`PAD_SECONDS` |
| `rapp/app.py` | 双击启动的 GUI 外壳 | `run()` |
| `rapp/subproc.py` | 所有子进程的唯一入口（Windows 不弹黑框） | `run()`、`popen()` |
| `rapp/demo.py` | 合成数据 / 测试画面 | `make()`、`make_test_video()` |
| `packaging/build.py` | 下静态 ffmpeg/fonts → PyInstaller → zip | `VERSION`、`make_zip()` |
| `tests/` | 8 个回归测试 | 每个都有 `__main__` |

`analyze.py` 里的 `Result` 是本次分析的产物清单；新增产物时记得同时改它和输出摘要。

---

## 6. 不能破坏的约定（附原因）

1. **`rapp/__init__.py` 的无控制台护栏必须留在最前面。**
   Windows `console=False` 打包后 `sys.stdout/stderr` 是 `None` 而不是空流，
   模块级任何 `print` / `.isatty()` 都会在导入阶段炸（v0.1.2 真实事故）。
   放在包 `__init__` 是因为所有入口都会先经过它。

2. **所有子进程走 `rapp/subproc.py`。**
   它负责加 `CREATE_NO_WINDOW`。Windows 窗口模式下直接 `subprocess` 会每调一次
   ffmpeg 闪一个黑框；macOS 上完全看不出来。`test_subprocess_hygiene` 盯着这条。

3. **版本号改两处：** `rapp/__init__.py::__version__` 和 `packaging/build.py::VERSION`。
   打包产物文件名和 macOS Info.plist 都用后者。

4. **提交只加显式路径，永远不要 `git add -A`。**
   历史事故：调试脚本生成了名字带反斜杠的文件，`git add -A` 把它带进仓库，
   macOS 正常、Windows CI checkout 直接失败。`test_paths` 就是防这个的。
   `HANDOFF.md` **不要入库**（保持 untracked）。

5. **未经用户明确要求，不要 `git push`、不要打 tag、不要发 Release。**
   用户通常自己决定推送/发版节奏；历史上每一步都是单独要求的。

6. **HUD 文字用 `d.textbbox()` 量墨迹，不要用 `textlength()`。**
   `textlength` 不含字形外扩，居中会偏。字体候选表里 Windows 常规字重必须排在
   前面（否则可能匹配到窄体/斜体）；一个都加载不到时 PIL 会退回 11 px 位图字体，
   4K 上几乎看不见（v0.1.4 事故）。

7. **计时线按“时间”而不是“坐标”处理。**
   用户用 `--gate-time 秒` 指定的是视频里压线那一帧；换线后所有圈按时间重切。
   这是用户最容易上手的方式，不要改成只认经纬度。

8. **HUD 小地图的静态部分只能在构造时画一次。**
   面板底、平均赛道轮廓、起点线、标题属于 `_TrackView` 的 static 层；
   逐帧只画本圈已跑轨迹 + 当前位置。4K 下面板约 600 px 见方，逐帧重画会白白
   抢编码时间（编码才是瓶颈）。
   轮廓用**所有圈的平均走线**（单圈 GPS 噪声会让形状毛糙），轨迹和点用**本圈
   自己的**实测走线（才能看出这圈偏内/偏外）。

9. **看板模板只有一份，靠占位符切换在线/离线。**
   占位符：`__CHARTJS_TAG__`、`__BODYCLASS__`、`__OFFLINE_BANNER__`、
   `__OFFLINE_GALLERY__`、`__OFFLINE_FLAG__` 等。
   离线版必须：不加载 Chart.js/CDN、图表 base64 内嵌、不链接 `charts/`、
   隐藏“生成 HUD 视频 / 改计时线”区块（`body.offline` CSS）。
   在线版保留 Chart.js CDN，并在页尾列出离线版链接。
   `build_pair()` 先建离线版再建在线版，因为在线版页尾要检测离线文件是否存在。
   生成后 `_check_inline_js()` 会用 `node --check` 验内嵌脚本；它报错说明页面会白屏。

10. **输出文件名是事实契约。**
    `dashboard.html`、`dashboard_offline.html`、`charts/`、`tables/`、
    `<视频名>_hud.mp4`、`analysis.json` 都被 README、服务和测试引用，改名要全链路改。

11. **本地服务只绑 `127.0.0.1`，且同一时刻只允许一个出片任务。**
    它能启动 ffmpeg，绝不能暴露到局域网；编码吃满所有核心，并发只会互相拖慢。

12. **`启动.app` 不要换成 `.command`。**
    `.command` 会经过登录 shell；oh-my-zsh 的更新提示会用 `read -k 1` 把路径开头的
    `/` 吃掉，导致 “no such file or directory”。`.app` 由 LaunchServices 直接执行，
    不经过终端和 rc 文件。

13. **Windows 包必须在 Windows 上构建**（PyInstaller 不支持交叉编译），
    正式发布靠 `.github/workflows/build-app.yml`：推 `v*` 标签触发。
    下载 ffmpeg 用 `curl` 而不是 `urllib`（后者对 osxexperts 的 TLS 会被断）。

14. **中文注释/文档要写“为什么”。** 这是这个仓库的长期风格；改代码时跟着写，
    不要把已有的事故说明删掉——那些注释就是防回归的文档。

---

## 7. 测试与验证

8 个测试，全部可独立运行：

| 测试 | 盯什么 |
| --- | --- |
| `test_gpmf.py` | 手工构造 GPMF 字节流，验解析/采样率/单位/时间戳回绕 |
| `test_paths.py` | 仓库文件名是否符合 Windows 规则 |
| `test_no_console.py` | `stdout/stderr=None` 时导入不炸（Windows 打包场景） |
| `test_subprocess_hygiene.py` | 子进程是否都走 `rapp/subproc.py` |
| `test_hud_fonts.py` | 能加载到真字体、OFL 授权在包里、Windows 字重顺序 |
| `test_hud_map.py` | 小地图每帧有位置、不压其他卡片、轨迹随距离变长、白点会动 |
| `test_offline_html.py` | 图表真内嵌、离线无 CDN、服务区块隐藏、在线有离线链接 |
| `test_icon.py` | 各尺寸图标能画出来且不是纯色/空白 |

提交前至少跑：

```bash
.venv/bin/python -m pyflakes analyze.py rapp packaging tests
.venv/bin/python analyze.py --selftest
# 8 个测试逐个跑
grep -c '^```' README.md     # 必须是偶数（当前 54）
```

涉及 HUD：再跑一次 `--demo --overlay` 或真实素材的 3 秒片段，抽一帧看位置/字号。
涉及看板：`build_pair()` 后用 `grep` 确认离线版**没有** `cdn.jsdelivr`、**有**
`data:image/png;base64`；有条件的话用无头 Chrome 截一张图看布局。
（Chrome 截完会挂住，记得 kill；macOS 默认没有 `timeout` 命令。）

---

## 8. 常见改动怎么落

- **加一张图**：`rapp/charts.py` 里生成 PNG → 加进 `dashboard._CHART_FILES`
  （页尾索引和离线 gallery 都靠它）→ 更新 README 图表表。
- **加 CLI 选项**：`analyze.py::build_parser()` → 在 `run_analysis()` 里使用 →
  经过 `rapp/app.py` 的对应参数（如果有 GUI 入口）→ 更新 README “完整选项”。
  HUD 的 `show_track` / `show_trace` 还要透传到 `serve._State` 和 `app.hud_args`。
- **改切圈/计时线**：`rapp/laps.py`（`find_gate`/`search_gates`/`compute_lapset`），
  跑 `--selftest` + 真实素材对比 `analysis.json`；README 附录里有算法解释，
  改结论要同步更新。
- **改 HUD**：`rapp/overlay.py` 的 `_hud_table` / `render_hud_frame` / `_TrackView`；
  跑 `test_hud_map`、`test_hud_fonts`，再看真实帧。
- **改看板**：只改 `rapp/dashboard.py` 的那一份模板；跑 `test_offline_html`，
  确认在线/离线两份都生成、离线不联网。

---

## 9. 发版（维护者流程）

1. 改两处版本号（见 §6.3），更新 README/本文件的当前状态。
2. 跑 §7 的全部检查。
3. 显式 `git add` 改动文件并提交（不要带 HANDOFF.md）。
4. `git tag -a vX.Y.Z -m "…"`，标签名必须和版本号一致。
5. 用户明确要求后：push `main` 和标签；只推分支不会触发打包。
6. 看 CI（`.github/workflows/build-app.yml`）：macOS arm64 + Windows x64 两个
   job 都绿才会跑 release job；任一失败就没有 Release。
   - macOS runner 偶尔排队 15 分钟后被取消（steps 为空、无 runner_name），
     不是代码问题；用 `POST /repos/ZhaoRibo/race-gopro/actions/runs/{id}/rerun-failed-jobs`
     重跑即可。
7. 验证 Release：两个 zip 都挂上、非 draft、tag 指向预期提交。
   - 资产名：`race-gopro-macos-arm64.zip`、`race-gopro-windows-x64.zip`。
   - Release 正文模板在 workflow 文件里。
   - GitHub API 匿名限额 60 次/小时；本机 token 在钥匙串（`git credential fill`），
     带 token 查。

---

## 10. 当前状态（2026-12-02）

- 版本 **0.2.0**，提交 `bbfb941`，`main` 与 `origin/main` 同步。
- 最新 Release：<https://github.com/ZhaoRibo/race-gopro/releases/tag/v0.2.0>
  （macOS arm64 95.9 MB、Windows x64 154.5 MB）。更早的 Release：v0.1.9、v0.1.8、v0.1.6。
- v0.1.3 / v0.1.4 的坏 Release 已删除，**标签保留**（不要重新发同名标签）。
- 最近两个交付物：
  - v0.1.9：HUD 右中实时轨迹小地图（`_TrackView`、`--no-track`）。
  - v0.2.0：单文件离线看板 `dashboard_offline.html`（AirDrop 到 iPad）。
- 待办：**Windows 真机复测 v0.2.0**（打包启动、字体、子进程黑框、HUD 出片）。
- 不做的事：iPad 原生应用 / Pyodide 离线版。讨论过，成本与收益不匹配；
  离线看板就是给 iPad 的答案（原因：iOS 禁子进程、App Store 禁下载可执行代码、
  x264 GPL 冲突，HUD 出片在 iPad 上不可行）。
- 已知限制：GPS 10–18 Hz（圈速与官方差零点几秒）；相机必须刚性固定；
  HUD 4K/medium 约 1 秒素材 3 秒机器时间；一次只分析一个视频；Intel Mac 不在
  打包矩阵里（只能用源码）。

---

## 11. 踩过的坑（别再走回去）

- **`git add -A` + 反斜杠文件名** → Windows CI checkout 失败（`test_paths` 的来源）。
- **Windows 打包版 `sys.stdout=None`** → 启动即 `AttributeError`（`test_no_console` / 包级护栏）。
- **HUD 字体加载失败退回 11 px 位图字体** → 4K 上字几乎看不见（`test_hud_fonts`）。
- **子进程不包 `CREATE_NO_WINDOW`** → Windows 上每点一次看板闪一个黑框。
- **HUD 逐帧重画静态面板** → 4K 下白烧编码时间；静态层必须构造时画一次。
- **看板离线版引用 CDN 或 `charts/`** → iPad 上图表空白；离线必须 base64 内嵌。
- **无头 Chrome 截图后进程挂住** → 截完要 kill；别用 `timeout`（macOS 没有）。
- **URL 级 git 代理指向死端口** → 曾经让 push 失败；本机已清理，不要再往
  `http.https://github.com.proxy` 里写死代理。网络问题先查 `scutil --proxy` 和直连。
- **`urllib` 下载静态 ffmpeg** → 对 osxexperts 的 TLS 握手被断；用 `curl`。
- **`.command` 双击启动** → oh-my-zsh 的更新提示会吃掉路径首字符；用 `.app`。
