# iPhone 与 iPad 版

支持 iOS 与 iPadOS 18 及以上。应用从系统「文件」选择未剪辑的 GoPro MP4。外接存储器需要先出现在「文件」的「位置」里，分析和出片期间保持连接。程序按 MP4 索引读取遥测数据块，使用与桌面版相同的 Python 代码计算圈速、分段、G 值、走线、GPS 偏移和弯道。

- 报告直接在应用内打开，图表可交互。
- 「过线时刻」以原视频的秒数为准，支持从视频画面选择时刻、按秒数重算和恢复自动计时线。
- 「导出离线 HTML」保存可单独打开的文件。「导出数据表」保存 CSV 和 JSON 的 ZIP。
- 「导出 HUD 叠加视频」支持整段或单圈，单圈前后各保留最多 5 秒。HUD 使用桌面版同一套绘制器，按视频宽高比绘制计时卡、速度曲线、轨迹小地图、时速、纵向 G 条和 G-G 圆盘，再由 AVFoundation 合成。可保存到文件或相册，大视频导出需要有足够的设备空间。
- iPad 侧栏可切换总览、圈速对比、走线与弯道、G 值。视频选线面板的进度条、播放/暂停和前后逐帧控件常驻。

## 界面和设备构建

在仓库根目录运行一次，准备固定版本的 Pyodide、科学计算库和 Chart.js。联网仅用于准备构建资源。可将桌面打包缓存中的 `NotoSansSC-Regular.otf` 和 `LICENSE-OFL.txt` 放在 `packaging/fonts/`，构建会把它们放入应用，供静态图表显示中文。

```sh
python3 mobile/fetch_runtime.py mobile/.runtime
```

用 Xcode 打开 `mobile/RaceGoPro.xcodeproj`，选择 `RaceGoPro`。真机安装需在 Signing & Capabilities 选择 Apple Development Team，并连接设备运行。模拟器与无签名设备构建可直接用 Xcode 命令行。现有桌面 Release 包由 GitHub Actions 单独生成。

## 测试样片

可用 FFmpeg 保留真实遥测并替换画面，生成适合模拟器的短码率样片。下面的源样片确有 660 秒画面及第 3 号遥测流，其他输入文件需先用 ffprobe 确认流号和时间范围。

```sh
ffmpeg -f lavfi -i color=s=320x180:r=2:d=660 -i video/GX010047.MP4 \
  -map 0:v -map 1:3 -c:v libx264 -c:d copy -tag:d gpmd fixture.mp4
```

自动化验证可用 `SWIFT_ACTIVE_COMPILATION_CONDITIONS=MOBILE_SMOKE` 构建模拟器应用，安装后复制样片到应用容器的 `Documents/fixture.mp4`，启动时传入 `SIMCTL_CHILD_RACE_SMOKE=1`。结果在 `Documents/smoke.txt` 和 `Documents/smoke-hud.mp4`。正常构建不包含这个调试入口。
