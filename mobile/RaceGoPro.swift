import AVFoundation
import AVKit
import Photos
import SwiftUI
import UniformTypeIdentifiers
import WebKit

@main
struct RaceGoPro: App {
    var body: some Scene {
        WindowGroup { ReportScreen() }
    }
}

private struct ExportDocument: FileDocument {
    static let readableContentTypes: [UTType] = [.html, .zip]
    var data: Data

    init(data: Data) { self.data = data }
    init(configuration: ReadConfiguration) throws {
        guard let data = configuration.file.regularFileContents else {
            throw CocoaError(.fileReadCorruptFile)
        }
        self.data = data
    }

    func fileWrapper(configuration: WriteConfiguration) throws -> FileWrapper {
        FileWrapper(regularFileWithContents: data)
    }
}

private final class Workspace: ObservableObject {
    weak var web: WKWebView?
    @Published var ready = false
    @Published var busy = false
    @Published var name = ""
    @Published var status = ""
    @Published var failure = false
    @Published var laps: [HUDData.Lap] = []
    @Published var duration = 0.0
    func run(_ code: String, _ args: [String: Any] = [:]) {
        web?.callAsyncJavaScript(code, arguments: args, in: nil, in: .page, completionHandler: nil)
    }
}

private struct VideoExportForm: View {
    @ObservedObject var session: Workspace
    @Environment(\.dismiss) private var dismiss
    @State private var lap = ""
    @State private var destination = "files"
    var body: some View {
        NavigationStack {
            Form {
                Section("视频范围") {
                    Picker("导出范围", selection: $lap) {
                        Text("整段视频").tag("")
                        ForEach(session.laps, id: \.index) { item in
                            Text(String(format: "第 %d 圈 · %.3f 秒", item.index, item.end-item.start)).tag(String(item.index))
                        }
                    }
                    if let item = session.laps.first(where: {String($0.index) == lap}) {
                        Text(String(format:"%.2f – %.2f 秒（含前后缓冲）", max(0,item.start-5),min(session.duration,item.end+5)))
                    } else { Text(String(format:"全场时长 %.1f 秒",session.duration)) }
                }
                Section("保存位置") {
                    Picker("保存位置",selection:$destination) {
                        Label("文件",systemImage:"folder").tag("files")
                        Label("相册",systemImage:"photo.on.rectangle").tag("photos")
                    }.pickerStyle(.inline).labelsHidden()
                }
            }.navigationTitle("导出 HUD 叠加视频").navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement:.cancellationAction) { Button("取消") { dismiss() } }
                ToolbarItem(placement:.confirmationAction) {
                    Button("导出") { dismiss(); session.run("startHUD(lap, destination)", ["lap":lap,"destination":destination]) }
                }
            }
        }.presentationDetents([.medium,.large]).presentationDragIndicator(.visible)
    }
}

private struct ReportScreen: View {
    @StateObject private var session = Workspace()
    @State private var section: String? = "总览"
    @State private var showExport = false
    @State private var enteringTime = false
    @State private var seconds = ""
    private let sections = [("总览","flag.checkered"),("圈速对比","stopwatch"),("走线与弯道","point.topleft.down.to.point.bottomright.curvepath"),("G 值","gauge.with.dots.needle.67percent")]
    @State private var document: ExportDocument?
    @State private var fileName = ""
    @State private var contentType = UTType.html
    @State private var exporting = false
    @State private var error: String?

    var body: some View {
        NavigationSplitView {
            List(selection: $section) {
                if let path = Bundle.main.path(forResource: "brand", ofType: "png", inDirectory: "Web"),
                   let logo = UIImage(contentsOfFile: path) {
                    HStack { Image(uiImage: logo).resizable().frame(width:42,height:42).clipShape(.rect(cornerRadius:10))
                        Text("卡丁车遥测分析").font(.headline) }
                }
                Section("场次分析") {
                    ForEach(sections, id: \.0) { item in
                        NavigationLink(value:item.0) { Label(item.0,systemImage:item.1) }
                    }
                }
            }.navigationTitle("赛道工作台")
        } detail: {
          ZStack {
            AnalysisWebView(session: session) { name, content in
            let zipped = name.hasSuffix(".zip")
            guard let data = zipped ? Data(base64Encoded: content) : content.data(using: .utf8) else {
                error = "无法读取导出的内容"
                return
            }
            document = ExportDocument(data: data)
            fileName = (name as NSString).deletingPathExtension
            contentType = zipped ? .zip : .html
            exporting = true
        }
            .opacity(session.ready ? 1 : 0)
            if !session.ready {
                ContentUnavailableView {
                    Label(session.busy ? "正在分析" : "导入赛道视频", systemImage: "flag.checkered")
                } description: {
                    Text(session.status.isEmpty ? "从文件或外置存储器选择 GoPro 原始 MP4" : session.status)
                } actions: {
                    if session.busy { ProgressView() } else {
                        Button("选择视频") { session.run("selectVideo()") }.buttonStyle(.borderedProminent)
                    }
                }
            }
          }.navigationTitle(section ?? "总览").navigationBarTitleDisplayMode(.inline)
          .toolbar {
            ToolbarItem(placement:.principal) { VStack { Text(section ?? "总览").font(.headline)
                if session.ready { Text(session.name).font(.caption).foregroundStyle(.secondary) } } }
            ToolbarItemGroup(placement:.primaryAction) {
                Button { session.run("selectVideo()") } label: { Label("导入视频",systemImage:"folder.badge.plus") }
                Menu("计时线",systemImage:"timeline.selection") {
                    Button("在视频中选取") { session.run("selectGate()") }
                    Button("输入过线时刻") { seconds = ""; enteringTime = true }
                    Button("恢复自动计时线") { session.run("update(null)") }
                }.disabled(!session.ready)
                Menu("导出",systemImage:"square.and.arrow.up") {
                    Button("导出 HUD 叠加视频") { showExport = true }
                    Button("导出离线 HTML") { session.run("exportHTML()") }
                    Button("导出数据表") { session.run("exportTables()") }
                }.disabled(!session.ready)
            }
          }.disabled(session.busy)
          .safeAreaInset(edge:.bottom) {
            if session.ready && (session.busy || session.failure) {
                HStack { if session.busy { ProgressView() }; Text(session.status).font(.callout) }.padding().background(.regularMaterial,in:Capsule())
            }
          }
        }
        .onChange(of:section) { _, new in session.run("showSection(section)",["section":new ?? "总览"]) }
        .alert("输入过线时刻（秒）", isPresented:$enteringTime) {
            TextField("秒",text:$seconds).keyboardType(.decimalPad)
            Button("取消",role:.cancel) {}
            Button("应用") {
                if let time = Double(seconds), time >= 0, time <= session.duration {
                    session.run("useGateTime(time)",["time":time])
                } else { error = "请输入视频范围内的有效秒数。" }
            }
        }
        .sheet(isPresented:$showExport) { VideoExportForm(session:session) }
        .fileExporter(isPresented: $exporting, document: document,
                      contentType: contentType, defaultFilename: fileName) { result in
            if case .failure(let failure) = result { error = failure.localizedDescription }
        }
        .alert("操作未完成", isPresented: Binding(get: { error != nil }, set: { if !$0 { error = nil } })) {
            Button("好") { error = nil }
        } message: {
            Text(error ?? "")
        }
    }
}

private struct AnalysisWebView: UIViewRepresentable {
    let session: Workspace
    let export: (String, String) -> Void

    func makeCoordinator() -> Coordinator { Coordinator(export: export) }

    func makeUIView(context: Context) -> WKWebView {
        let config = WKWebViewConfiguration()
        config.setURLSchemeHandler(context.coordinator.runtime, forURLScheme: "race-local")
        for name in ["state","activity","exportFile", "selectVideo", "exportHUD", "previewGate"] {
            config.userContentController.add(context.coordinator, name: name)
        }
        let view = WKWebView(frame: .zero, configuration: config)
        session.web = view
        context.coordinator.session = session
        view.navigationDelegate = context.coordinator
        context.coordinator.view = view
        if let page = Bundle.main.url(forResource: "index", withExtension: "html", subdirectory: "Web") {
            view.loadFileURL(page, allowingReadAccessTo: page.deletingLastPathComponent())
        } else {
            view.loadHTMLString("<p>应用网页缺失，请重新构建。</p>", baseURL: nil)
        }
        return view
    }

    func updateUIView(_ view: WKWebView, context: Context) {
        context.coordinator.export = export
    }

    final class Coordinator: NSObject, WKScriptMessageHandler, WKNavigationDelegate, UIDocumentPickerDelegate {
        weak var session: Workspace?
        let runtime = LocalRuntime()
        weak var view: WKWebView?
        var exportedVideo: URL?
        var export: (String, String) -> Void

        init(export: @escaping (String, String) -> Void) { self.export = export }

        func userContentController(_ controller: WKUserContentController, didReceive message: WKScriptMessage) {
            guard message.frameInfo.isMainFrame else { return }
            if message.name == "activity" { session?.busy = message.body as? Bool ?? false; return }
            if message.name == "state", let info = message.body as? [String:Any] {
                session?.status = info["message"] as? String ?? ""
                session?.ready = info["ready"] as? Bool ?? false
                session?.failure = info["error"] as? Bool ?? false
                session?.name = info["name"] as? String ?? ""
                session?.duration = info["duration"] as? Double ?? 0
                if let rows = info["laps"], let raw = try? JSONSerialization.data(withJSONObject: rows) {
                    session?.laps = (try? JSONDecoder().decode([HUDData.Lap].self,from:raw)) ?? []
                }
                return
            }
            if message.name == "selectVideo" {
                let picker = UIDocumentPickerViewController(forOpeningContentTypes: [.mpeg4Movie], asCopy: false)
                picker.delegate = self
                presenter?.present(picker, animated: true)
                return
            }
            if message.name == "previewGate", let source = runtime.video {
                let picker = GatePreview(url: source) { [weak self] time in
                    self?.view?.callAsyncJavaScript("window.useGateTime(time)", arguments: ["time": time],
                                                    in: nil, in: .page, completionHandler: nil)
                }
                presenter?.present(picker, animated: true)
                return
            }
            guard let body = message.body as? [String: String] else { return }
            if message.name == "exportHUD", let json = body["data"], let source = runtime.video {
                Task { @MainActor in
                    do {
                        let photos = body["destination"] == "photos"
                        if photos {
                            let permission = await PHPhotoLibrary.requestAuthorization(for:.addOnly)
                            guard permission == .authorized || permission == .limited else {
                                finishHUD("相册写入权限未开启。可以在设置中授权，或选择保存到文件。")
                                return
                            }
                        }
                        guard let view else { return }
                        let url = try await renderHUD(from: source, json: json, lap: Int(body["lap"] ?? ""), web:view)
                        if photos {
                            defer { try? FileManager.default.removeItem(at:url.deletingLastPathComponent()) }
                            try await PHPhotoLibrary.shared().performChanges {
                                PHAssetChangeRequest.creationRequestForAssetFromVideo(atFileURL:url)
                            }
                            finishHUD(nil)
                            return
                        }
                        exportedVideo = url
                        let picker = UIDocumentPickerViewController(forExporting: [url], asCopy: true)
                        picker.delegate = self
                        presenter?.present(picker, animated: true)
                        finishHUD(nil)
                    } catch {
                        finishHUD(error.localizedDescription)
                    }
                }
                return
            }
            if let name = body["name"], let content = body["content"] { export(name, content) }
        }

        private var presenter: UIViewController? {
            var controller = view?.window?.rootViewController
            while let next = controller?.presentedViewController { controller = next }
            return controller
        }

        private func finishHUD(_ error: String?) {
            view?.callAsyncJavaScript("window.hudFinished(error)", arguments: ["error": error as Any? ?? NSNull()],
                                      in: nil, in: .page, completionHandler: nil)
        }

        func documentPicker(_ controller: UIDocumentPickerViewController, didPickDocumentsAt urls: [URL]) {
            if exportedVideo != nil {
                clearExport()
                return
            }
            guard let url = urls.first else { return }
            let access = url.startAccessingSecurityScopedResource()
            defer { if access { url.stopAccessingSecurityScopedResource() } }
            guard let length = try? url.resourceValues(forKeys: [.fileSizeKey]).fileSize else {
                finishHUD("无法读取视频大小，请确认文件可用")
                return
            }
            runtime.video = url
            view?.callAsyncJavaScript("window.openVideo(name, size)", arguments: ["name": url.lastPathComponent, "size": length],
                                      in: nil, in: .page, completionHandler: nil)
        }

        func documentPickerWasCancelled(_ controller: UIDocumentPickerViewController) { clearExport() }

        private func clearExport() {
            if let exportedVideo { try? FileManager.default.removeItem(at: exportedVideo.deletingLastPathComponent()) }
            exportedVideo = nil
        }

        #if MOBILE_SMOKE
        // 显式启用的模拟器冒烟测试。正常发行包不包含该入口。
        func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
            guard ProcessInfo.processInfo.environment["RACE_SMOKE"] == "1" else { return }
            Task { @MainActor in
                let documents = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
                for name in ["smoke.txt", "smoke-hud.mp4"] {
                    try? FileManager.default.removeItem(at: documents.appendingPathComponent(name))
                }
                do {
                    let fixture = documents.appendingPathComponent("fixture.mp4")
                    let length = try fixture.resourceValues(forKeys: [.fileSizeKey]).fileSize!
                    runtime.video = fixture
                    let value = try await webView.callAsyncJavaScript("""
                        await window.openVideo("fixture.mp4", length);
                        if (!document.querySelector("iframe").getAttribute("srcdoc"))
                          throw Error(document.querySelector("#status").textContent);
                        if (!reportHTML.includes("dashboard") || dataset.length < 1000)
                          throw Error("导出文件未生成");
                        await update(null, hudInfo.laps[3].start);
                        if (document.querySelector("#status").hasAttribute("data-error"))
                          throw Error(document.querySelector("#status").textContent);
                        await update(null);
                        return JSON.stringify(hudInfo);
                        """, arguments: ["length": length], in: nil, contentWorld: .page)
                    guard let json = value as? String else { throw CocoaError(.fileReadCorruptFile) }
                    let hud = try JSONDecoder().decode(HUDData.self, from: Data(json.utf8))
                    let out = try await renderHUD(from: fixture, json: json, lap: 8, web:webView)
                    try FileManager.default.moveItem(at: out, to: documents.appendingPathComponent("smoke-hud.mp4"))
                    try "\(hud.laps.count) \(hud.best)".write(to: documents.appendingPathComponent("smoke.txt"),
                                                              atomically: true, encoding: .utf8)
                } catch {
                    try? "\(error) \((error as NSError).userInfo)".write(to: documents.appendingPathComponent("smoke.txt"),
                                                          atomically: true, encoding: .utf8)
                }
            }
        }
        #endif

        func webView(_ webView: WKWebView, decidePolicyFor action: WKNavigationAction,
                     decisionHandler: @escaping (WKNavigationActionPolicy) -> Void) {
            let scheme = action.request.url?.scheme
            decisionHandler(scheme == "file" || scheme == "about" ? .allow : .cancel)
        }
    }
}


private final class LocalRuntime: NSObject, WKURLSchemeHandler {
    var video: URL?

    func webView(_ webView: WKWebView, start task: WKURLSchemeTask) {
        guard let url = task.request.url else {
            task.didFailWithError(URLError(.badURL))
            return
        }
        let data: Data?
        let ext: String
        if url.host == "video" {
            data = readVideo(url)
            ext = ""
        } else if url.host == "runtime", url.pathComponents.count == 2,
                  let directory = Bundle.main.resourceURL?.appendingPathComponent("Web/runtime") {
            let file = directory.appendingPathComponent(url.lastPathComponent)
            data = try? Data(contentsOf: file, options: .mappedIfSafe)
            ext = file.pathExtension
        } else {
            task.didFailWithError(URLError(.badURL))
            return
        }
        let type: String
        switch ext {
        case "wasm": type = "application/wasm"
        case "js", "mjs": type = "text/javascript"
        case "json": type = "application/json"
        default: type = "application/octet-stream"
        }
        let response = HTTPURLResponse(url: url, statusCode: data == nil ? 404 : 200,
                                       httpVersion: nil, headerFields: [
                                        "Content-Type": type, "Access-Control-Allow-Origin": "*"
                                       ])!
        task.didReceive(response)
        if let data { task.didReceive(data) }
        task.didFinish()
    }

    private func readVideo(_ request: URL) -> Data? {
        guard let video, let params = URLComponents(url: request, resolvingAgainstBaseURL: false)?.queryItems,
              let start = params.first(where: { $0.name == "start" })?.value.flatMap(UInt64.init),
              let size = params.first(where: { $0.name == "size" })?.value.flatMap(Int.init),
              (0...64 * 1024 * 1024).contains(size) else { return nil }
        let scoped = video.startAccessingSecurityScopedResource()
        defer { if scoped { video.stopAccessingSecurityScopedResource() } }
        guard let file = try? FileHandle(forReadingFrom: video) else { return nil }
        defer { try? file.close() }
        do {
            try file.seek(toOffset: start)
            let data = try file.read(upToCount: size)
            return data?.count == size ? data : nil
        } catch { return nil }
    }

    func webView(_ webView: WKWebView, stop task: WKURLSchemeTask) {}
}

private struct HUDData: Decodable, Sendable {
    struct Lap: Decodable, Sendable {
        let index: Int
        let start: Double
        let end: Double
    }

    let duration: Double
    let laps: [Lap]
    let best: Double


}

@MainActor
private func renderHUD(from url: URL, json: String, lap index: Int?, web: WKWebView) async throws -> URL {
    let hud = try JSONDecoder().decode(HUDData.self, from: Data(json.utf8))
    let scoped = url.startAccessingSecurityScopedResource()
    defer { if scoped { url.stopAccessingSecurityScopedResource() } }
    let asset = AVURLAsset(url: url)
    let duration = try await asset.load(.duration)
    guard let exporter = AVAssetExportSession(asset: asset, presetName: AVAssetExportPresetHighestQuality) else {
        throw CocoaError(.fileWriteUnknown)
    }
    let cache = NSCache<NSString, CIImage>()
    cache.countLimit = 3
    exporter.videoComposition = try await AVVideoComposition.videoComposition(with: asset) { request in
        Task { @MainActor in
            do {
                let frame = request.sourceImage
                let h = min(1080, max(180, Int(frame.extent.height)))
                let w = Int((CGFloat(h) * frame.extent.width / frame.extent.height).rounded())
                let k = max(0, Int(request.compositionTime.seconds * 15))
                let key = "\(w)-\(h)-\(k)" as NSString
                let overlay: CIImage
                if let hit = cache.object(forKey:key) { overlay = hit }
                else {
                    let value = try await web.callAsyncJavaScript("return await hudPNG(k,w,h)",
                        arguments:["k":k,"w":w,"h":h], in:nil,contentWorld:.page)
                    guard let encoded = value as? String, let bytes = Data(base64Encoded:encoded),
                          let image = CIImage(data:bytes) else { throw CocoaError(.fileReadCorruptFile) }
                    overlay = image
                    cache.setObject(image,forKey:key)
                }
                let scaled = overlay.transformed(by:CGAffineTransform(scaleX:frame.extent.width/CGFloat(w),
                                                                       y:frame.extent.height/CGFloat(h)))
                    .transformed(by:CGAffineTransform(translationX:frame.extent.minX,y:frame.extent.minY))
                request.finish(with:scaled.composited(over:frame).cropped(to:frame.extent),context:nil)
            } catch { request.finish(with:error) }
        }
    }
    if let index, let lap = hud.laps.first(where: { $0.index == index }) {
        let start = max(0, lap.start - 5)
        let end = min(duration.seconds, lap.end + 5)
        exporter.timeRange = CMTimeRange(start: CMTime(seconds: start, preferredTimescale: 600),
                                        end: CMTime(seconds: end, preferredTimescale: 600))
    }
    let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
    let stem = url.deletingPathExtension().lastPathComponent
    let out = dir.appendingPathComponent(stem + (index.map { "_hud_lap\($0)" } ?? "_hud") + ".mp4")
    do {
        try await exporter.export(to: out, as: .mp4)
        return out
    } catch {
        try? FileManager.default.removeItem(at: dir)
        throw error
    }
}

private final class GatePreview: UIViewController {
    private let source: URL
    private let choose: (Double) -> Void
    private let playback = AVPlayerViewController()
    private let slider = UISlider()
    private let clock = UILabel()
    private let play = UIButton(type:.system)
    private var observer: Any?
    private let scoped: Bool

    init(url: URL, choose: @escaping (Double) -> Void) {
        source = url
        self.choose = choose
        scoped = url.startAccessingSecurityScopedResource()
        super.init(nibName: nil, bundle: nil)
    }

    required init?(coder: NSCoder) { nil }

    override func viewDidLoad() {
        super.viewDidLoad()
        view.backgroundColor = .systemBackground
        playback.player = AVPlayer(url: source)
        playback.showsPlaybackControls = false
        addChild(playback)
        let title = UILabel()
        title.text = "选择过线画面"
        title.font = .preferredFont(forTextStyle:.headline)
        title.textAlignment = .center
        clock.font = .monospacedDigitSystemFont(ofSize:16, weight:.medium)
        clock.textAlignment = .center
        clock.text = "00:00.000"
        slider.accessibilityLabel = "视频进度"
        slider.addAction(UIAction { [weak self] _ in
            guard let self else { return }
            playback.player?.pause()
            playback.player?.seek(to:CMTime(seconds:Double(slider.value),preferredTimescale:60000),
                                  toleranceBefore:.zero,toleranceAfter:.zero)
        }, for:.valueChanged)
        func stepButton(_ label:String,_ direction:Int) -> UIButton {
            let button = UIButton(type:.system)
            button.setTitle(label, for:.normal)
            button.addAction(UIAction { [weak self] _ in
                self?.playback.player?.pause()
                self?.playback.player?.currentItem?.step(byCount:direction)
            },for:.touchUpInside)
            return button
        }
        play.setTitle("播放",for:.normal)
        play.addAction(UIAction { [weak self] _ in
            guard let player = self?.playback.player else { return }
            if player.rate == 0 { player.play() } else { player.pause() }
        },for:.touchUpInside)
        let controls = UIStackView(arrangedSubviews:[stepButton("上一帧",-1),play,stepButton("下一帧",1)])
        controls.distribution = .fillEqually
        observer = playback.player?.addPeriodicTimeObserver(forInterval:CMTime(value:1,timescale:30),queue:.main) {
            [weak self] time in
            guard let self, let player = playback.player else { return }
            let seconds = time.seconds
            guard seconds.isFinite else { return }
            clock.text = String(format:"%02d:%06.3f",Int(seconds)/60,seconds.truncatingRemainder(dividingBy:60))
            if let end = player.currentItem?.duration.seconds, end.isFinite {
                slider.maximumValue = Float(end)
                if !slider.isTracking { slider.value = Float(seconds) }
            }
            play.setTitle(player.rate == 0 ? "播放" : "暂停",for:.normal)
        }

        let apply = UIButton(type: .system)
        apply.setTitle("用当前画面设为计时线", for: .normal)
        apply.addAction(UIAction { [weak self] _ in self?.accept() }, for: .touchUpInside)
        let cancel = UIButton(type: .system)
        cancel.setTitle("取消", for: .normal)
        cancel.addAction(UIAction { [weak self] _ in self?.dismiss(animated: true) }, for: .touchUpInside)
        let stack = UIStackView(arrangedSubviews: [title, playback.view, clock, slider, controls, apply, cancel])
        stack.axis = .vertical
        stack.spacing = 8
        stack.translatesAutoresizingMaskIntoConstraints = false
        view.addSubview(stack)
        playback.didMove(toParent: self)
        let safe = view.safeAreaLayoutGuide
        NSLayoutConstraint.activate([
            controls.heightAnchor.constraint(equalToConstant:44),
            stack.topAnchor.constraint(equalTo: safe.topAnchor),
            stack.bottomAnchor.constraint(equalTo: safe.bottomAnchor, constant: -12),
            stack.leadingAnchor.constraint(equalTo: safe.leadingAnchor),
            stack.trailingAnchor.constraint(equalTo: safe.trailingAnchor),
            apply.heightAnchor.constraint(equalToConstant: 44),
            cancel.heightAnchor.constraint(equalToConstant: 44),
        ])
    }

    private func accept() {
        guard let seconds = playback.player?.currentTime().seconds, seconds.isFinite else { return }
        playback.player?.pause()
        dismiss(animated: true) { [choose] in choose(seconds) }
    }

    deinit {
        if let observer { playback.player?.removeTimeObserver(observer) }
        if scoped { source.stopAccessingSecurityScopedResource() }
    }
}
