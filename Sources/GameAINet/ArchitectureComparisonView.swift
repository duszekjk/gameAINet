import SwiftUI
import Combine
import WebKit
#if os(macOS)
import AppKit
#else
import UIKit
#endif
import Foundation

struct ArchitectureComparisonView: View {
#if os(macOS)
    let trainer: TrainingController
    let mlp: MLPTrainingController
    @ObservedObject var controller: ArchitectureGenerationController
#else
    @StateObject private var controller = MobileArchitecturePresentation()
#endif
    var session: ProjectSessionBindings = .local
    private var isGenerating: Bool { session.bool("architecture.running", fallback: controller.isGenerating) }
    private var status: String { session.string("architecture.status", fallback: controller.status) }
    private var generationError: String? {
        if session.isRemote { let error = session.string("architecture.error", fallback: ""); return error.isEmpty ? nil : error }
        return controller.generationError
    }
    private func generate() {
#if os(macOS)
        controller.generate(outputPath: trainer.output)
#endif
    }
    var body: some View {
        GeometryReader { viewport in
        WorkspaceSurface {
                WorkspaceHeading(title: "Network architecture", subtitle: status, icon: "point.3.connected.trianglepath.dotted", trailing: AnyView(HStack { if isGenerating { ProgressView().controlSize(.small) }; Button("Generate / Refresh", systemImage: "arrow.trianglehead.clockwise") { session.action("architecture.generate") { generate() } }.buttonStyle(.glass).disabled(isGenerating || (session.isRemote && session.bool("host.busy", fallback: true))) }))
        GlassEffectContainer(spacing: 12) {
        WorkspaceMosaic(viewport: viewport.size) {
            if let generationError {
                WorkspacePanel(title: "Generation error", icon: "exclamationmark.triangle", kind: .chart) {
                    HStack {
                        Spacer()
                        Button("Copy error", systemImage: "doc.on.doc") {
 #if os(macOS)
                            NSPasteboard.general.clearContents()
                            NSPasteboard.general.setString(generationError, forType: .string)
#else
                            UIPasteboard.general.string = generationError
#endif
                        }.buttonStyle(.glass)
                    }
                    ScrollView {
                        Text(generationError).font(.system(.body, design: .monospaced))
                            .textSelection(.enabled).frame(maxWidth: .infinity, alignment: .leading)
                    }.frame(maxHeight: .infinity)
                }.workspaceCell(.large)
            } else if !session.isRemote, let documentURL = controller.documentURL {
#if os(macOS)
                ForEach(["mlp", "simple", "advanced", "alexnet"].filter { FileManager.default.fileExists(atPath: documentURL.appendingPathComponent($0 + ".svg").path) }, id: \.self) { name in
                    WorkspacePanel(title: ["mlp": "MLP", "simple": "Simple Vision", "advanced": "Advanced Vision", "alexnet": "AlexNet · torchvision"][name] ?? name, icon: "point.3.connected.trianglepath.dotted", kind: .chart) {
                        ArchitectureWebView(url: documentURL.appendingPathComponent(name + ".html"))
                            .frame(maxWidth: .infinity, maxHeight: .infinity)
                    }.workspaceCell(.large)
                }
 #endif
            } else {
                VStack(spacing: 10) {
                    Image(systemName: "point.3.connected.trianglepath.dotted").font(.largeTitle)
                    Text("Generate graphs from the current models").font(.headline)
                    Text(session.isRemote ? "Graph rendering remains on the host." : "Requires torchview and Graphviz.").foregroundStyle(.secondary)
                }.frame(maxWidth: .infinity, maxHeight: .infinity).workspaceCell(.large)
            }
        }
        }
        }
        }
    }

}

#if os(macOS)
final class ArchitectureGenerationController: ObservableObject {
    @Published var status = "Select Generate to trace the installed PyTorch models."
    @Published var documentURL: URL?
    @Published var isGenerating = false
    @Published var generationError: String?

    func resetResults() {
        guard !isGenerating else { return }
        documentURL = nil; generationError = nil
        status = "Select Generate to trace the installed PyTorch models."
    }
    func generate(outputPath: String) {
        guard !isGenerating else { return }
        isGenerating = true
        generationError = nil
        status = "Tracing four network architectures…"
        let configuration = ["--checkpoints", outputPath]
        Task.detached(priority: .userInitiated) { [self] in
            do {
                let root = try Self.repositoryRoot()
                let output = FileManager.default.temporaryDirectory
                    .appendingPathComponent("GameAINetArchitecture-" + UUID().uuidString, isDirectory: true)
                try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
                let python = root.appendingPathComponent(".venv/bin/python")
                let executable = FileManager.default.isExecutableFile(atPath: python.path)
                    ? python.path : "/usr/bin/env"
                let process = Process()
                process.executableURL = URL(fileURLWithPath: executable)
                process.arguments = executable == "/usr/bin/env"
                    ? ["python3", root.appendingPathComponent("training/architecture_graph.py").path,
                       "--output", output.path] + configuration
                    : [root.appendingPathComponent("training/architecture_graph.py").path,
                       "--output", output.path] + configuration
                process.currentDirectoryURL = root
                var environment = ProcessInfo.processInfo.environment
                environment["PATH"] = ["/opt/homebrew/bin", "/usr/local/bin", environment["PATH"] ?? "/usr/bin:/bin:/usr/sbin:/sbin"].joined(separator: ":")
                process.environment = environment
                let log = Pipe()
                process.standardOutput = log
                process.standardError = log
                try process.run()
                let outputData = log.fileHandleForReading.readDataToEndOfFile()
                process.waitUntilExit()
                let message = String(decoding: outputData, as: UTF8.self)
                guard process.terminationStatus == 0 else {
                    throw NSError(domain: "Architecture", code: Int(process.terminationStatus),
                                  userInfo: [NSLocalizedDescriptionKey: message])
                }
                for name in ["mlp", "simple", "advanced", "alexnet"] where FileManager.default.fileExists(atPath: output.appendingPathComponent(name + ".svg").path) {
                    let html = Self.comparisonHTML.replacingOccurrences(of: "GRAPH.svg", with: name + ".svg")
                    try html.write(to: output.appendingPathComponent(name + ".html"), atomically: true, encoding: .utf8)
                }
                await MainActor.run {
                    documentURL = output
                    status = "Latest saved project checkpoints. Fit to view by default; scroll to zoom and drag to pan."
                    isGenerating = false
                }
            } catch {
                await MainActor.run {
                    generationError = error.localizedDescription
                    status = "Generation failed. See the error panel for details."
                    isGenerating = false
                }
            }
        }
    }

    nonisolated private static func repositoryRoot() throws -> URL {
        let cwd = URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
        let candidates = [cwd, cwd.deletingLastPathComponent(),
                          Bundle.main.bundleURL.deletingLastPathComponent()]
        for candidate in candidates {
            if FileManager.default.fileExists(atPath:
                candidate.appendingPathComponent("training/architecture_graph.py").path) {
                return candidate
            }
        }
        throw NSError(domain: "Architecture", code: 1,
                      userInfo: [NSLocalizedDescriptionKey:
                        "Repository not found. Launch GameAINet from the repository root."])
    }

    nonisolated private static let comparisonHTML = #"""
    <!doctype html><html><head><meta charset="utf-8">
    <style>
    body{margin:0;background:#000;font:14px -apple-system,system-ui;color:#17233a}
    .layout{display:grid;grid-template-rows:1fr;height:100vh;gap:0;padding:2px;box-sizing:border-box}
    .pane{position:relative;background:white;border:1px solid #000;border-radius:10px;overflow:hidden}
    .toolbar{position:absolute;top:8px;left:8px;z-index:10;background:#ffffffb8;backdrop-filter:blur(20px);padding:3px;border-radius:14px;box-shadow:0 1px 5px #0002}
    button{margin-left:5px;cursor:pointer;border:1px solid #8884;border-radius:20px;padding:3px 9px;background:#fff9;color:#17233a;font:inherit}
    .viewport{position:absolute;inset:0;overflow:auto}
    .canvas{transform-origin:top left;display:block;width:max-content;padding:0;margin:auto}
    .canvas img{display:block;max-width:none;width:auto;height:auto;pointer-events:none;user-select:none;-webkit-user-drag:none}.viewport{cursor:grab;user-select:none;-webkit-user-select:none;touch-action:none}.viewport:active{cursor:grabbing}
    </style></head><body><div class="layout">
    <section class="pane"><div class="toolbar"><button onclick="zoom(0,1.25)">+</button><button onclick="zoom(0,.8)">−</button><button onclick="fit()">Fit</button></div><div class="viewport" id="v0"><div class="canvas" id="c0"><img src="GRAPH.svg"></div></div></section>
    </div><script>
    const scales=[1];
    const viewport=document.getElementById('v0');
    const canvas=document.getElementById('c0');
    const img=canvas.querySelector('img');
    let fitting=true;
    function apply(scale){
      scales[0]=scale;
      img.style.width=(img.naturalWidth*scale)+'px';
      img.style.height=(img.naturalHeight*scale)+'px';
      canvas.style.marginTop=Math.max(0,(viewport.clientHeight-img.naturalHeight*scale)/2)+'px';
    }
    function fit(){
      fitting=true;
      if(!img.naturalWidth || !img.naturalHeight)return;
      apply(Math.min((Math.max(1,viewport.clientWidth-24))/img.naturalWidth,
                     (Math.max(1,viewport.clientHeight-24))/img.naturalHeight,1));
      viewport.scrollLeft=0;viewport.scrollTop=0;
    }
    function zoom(i,m){fitting=false;apply(Math.max(.0001,Math.min(8,scales[0]*m)));}
    img.addEventListener('load',fit);
    if(img.complete)fit();
    new ResizeObserver(()=>{if(fitting)fit()}).observe(viewport);
    document.querySelectorAll('.viewport').forEach((el,i)=>{
      el.addEventListener('wheel',e=>{e.preventDefault();const before=scales[0], rect=el.getBoundingClientRect(), x=e.clientX-rect.left,y=e.clientY-rect.top;const left=el.scrollLeft,top=el.scrollTop;zoom(i,Math.exp(-e.deltaY*.005));const ratio=scales[0]/before;el.scrollLeft=(left+x)*ratio-x;el.scrollTop=(top+y)*ratio-y;},{passive:false});
      let drag=false,x=0,y=0,left=0,top=0;
      el.addEventListener('pointerdown',e=>{if(e.button!==0)return;e.preventDefault();window.getSelection()?.removeAllRanges();drag=true;x=e.clientX;y=e.clientY;left=el.scrollLeft;top=el.scrollTop;el.setPointerCapture(e.pointerId)});
      el.addEventListener('pointermove',e=>{if(drag){e.preventDefault();el.scrollLeft=left-(e.clientX-x);el.scrollTop=top-(e.clientY-y)}});
      el.addEventListener('selectstart',e=>e.preventDefault());
      el.addEventListener('dragstart',e=>e.preventDefault());
      el.addEventListener('lostpointercapture',()=>drag=false);
      el.addEventListener('pointerup',()=>drag=false);
      el.addEventListener('pointercancel',()=>drag=false);
    });
    </script></body></html>
    """#
}

private struct ArchitectureWebView: NSViewRepresentable {
    let url: URL
    func makeNSView(context: Context) -> WKWebView {
        let web = WKWebView()
        web.loadFileURL(url, allowingReadAccessTo: url.deletingLastPathComponent())
        return web
    }
    func updateNSView(_ web: WKWebView, context: Context) {
        if web.url != url {
            web.loadFileURL(url, allowingReadAccessTo: url.deletingLastPathComponent())
        }
    }
}

#else
private final class MobileArchitecturePresentation: ObservableObject {
    let status = "", isGenerating = false
    let generationError: String? = nil
    let documentURL: URL? = nil
}
#endif
