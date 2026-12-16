import SwiftUI
import WebKit
import AppKit
import Foundation

struct ArchitectureComparisonView: View {
    let trainer: TrainingController
    let mlp: MLPTrainingController
    @State private var status = "Select Generate to trace the installed PyTorch models."
    @State private var documentURL: URL?
    @State private var isGenerating = false
    @State private var generationError: String?

    var body: some View {
        GeometryReader { viewport in
        WorkspaceSurface {
                WorkspaceHeading(title: "Network architecture", subtitle: status, icon: "point.3.connected.trianglepath.dotted", trailing: AnyView(HStack { if isGenerating { ProgressView().controlSize(.small) }; Button("Generate / Refresh", systemImage: "arrow.trianglehead.clockwise") { generate() }.buttonStyle(.glass).disabled(isGenerating) }))
        GlassEffectContainer(spacing: 12) {
        WorkspaceMosaic(viewport: viewport.size) {
            if let generationError {
                WorkspacePanel(title: "Generation error", icon: "exclamationmark.triangle", kind: .chart) {
                    HStack {
                        Spacer()
                        Button("Copy error", systemImage: "doc.on.doc") {
                            NSPasteboard.general.clearContents()
                            NSPasteboard.general.setString(generationError, forType: .string)
                        }.buttonStyle(.glass)
                    }
                    ScrollView {
                        Text(generationError).font(.system(.body, design: .monospaced))
                            .textSelection(.enabled).frame(maxWidth: .infinity, alignment: .leading)
                    }.frame(maxHeight: .infinity)
                }.workspaceCell(.large)
            } else if let documentURL {
                ForEach(["mlp", "simple", "advanced", "alexnet"], id: \.self) { name in
                    WorkspacePanel(title: ["mlp": "MLP · full COCO input example", "simple": "Simple Vision", "advanced": "Advanced Vision", "alexnet": "AlexNet · torchvision"][name] ?? name, icon: "point.3.connected.trianglepath.dotted", kind: .chart) {
                        ArchitectureWebView(url: documentURL.appendingPathComponent(name + ".html"))
                            .frame(maxWidth: .infinity, maxHeight: .infinity)
                    }.workspaceCell(.large)
                }
            } else {
                VStack(spacing: 10) {
                    Image(systemName: "point.3.connected.trianglepath.dotted").font(.largeTitle)
                    Text("Generate graphs from the current models").font(.headline)
                    Text("Requires torchview and Graphviz.").foregroundStyle(.secondary)
                }.frame(maxWidth: .infinity, maxHeight: .infinity).workspaceCell(.large)
            }
        }
        }
        }
        }
    }

    private func generate() {
        guard !isGenerating else { return }
        isGenerating = true
        generationError = nil
        status = "Tracing four network architectures…"
        let configuration = ["--backbone", trainer.backbone, "--simple-backbone", mlp.simpleBackbone, "--hidden", mlp.hidden, "--dropout", String(mlp.dropout), "--fusion", String(trainer.fusionWidth), "--action", String(trainer.actionWidth), "--summary", String(trainer.summaryWidth), "--vocab-size", String(max(2, trainer.selectedAdvancedKeys?.count ?? 8)), "--simple-keys", String(max(1, mlp.selectedSimpleKeys?.count ?? 5)), "--mlp-keys", mlp.keys]
        Task.detached(priority: .userInitiated) {
            do {
                let root = try Self.repositoryRoot()
                let output = FileManager.default.temporaryDirectory
                    .appendingPathComponent("GameAINetArchitecture", isDirectory: true)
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
                for name in ["mlp", "simple", "advanced", "alexnet"] {
                    let html = Self.comparisonHTML.replacingOccurrences(of: "GRAPH.svg", with: name + ".svg")
                    try html.write(to: output.appendingPathComponent(name + ".html"), atomically: true, encoding: .utf8)
                }
                await MainActor.run {
                    documentURL = output
                    status = "Traced from executable models. Scroll to pan; use + / − or ⌘+wheel to zoom."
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
    body{margin:0;background:#f3f5f8;font:14px -apple-system,system-ui;color:#17233a}
    .layout{display:grid;grid-template-rows:1fr;height:100vh;gap:8px;padding:8px;box-sizing:border-box}
    .pane{position:relative;background:white;border:1px solid #ccd4df;border-radius:18px;overflow:hidden}
    .toolbar{position:absolute;top:8px;left:8px;z-index:10;background:#ffffffb8;backdrop-filter:blur(20px);padding:10px;border-radius:22px;box-shadow:0 1px 5px #0002}
    button{margin-left:5px;cursor:pointer;border:1px solid #8884;border-radius:20px;padding:5px 12px;background:#fff9;color:#17233a;font:inherit}
    .viewport{width:100%;height:100%;overflow:auto}
    .canvas{transform-origin:top left;display:inline-block;padding:40px}
    .canvas img{display:block;max-width:none;width:auto;height:auto}
    </style></head><body><div class="layout">
    <section class="pane"><div class="toolbar"><button onclick="zoom(0,1.25)">+</button><button onclick="zoom(0,.8)">−</button><button onclick="reset(0)">100%</button></div><div class="viewport" id="v0"><div class="canvas" id="c0"><img src="GRAPH.svg"></div></div></section>
    </div><script>
    const scales=[1,1];
    function zoom(i,m){scales[i]=Math.max(.15,Math.min(8,scales[i]*m));document.getElementById('c'+i).style.zoom=scales[i];}
    function reset(i){scales[i]=1;document.getElementById('c'+i).style.zoom=1;}
    document.querySelectorAll('.viewport').forEach((el,i)=>{
      el.addEventListener('wheel',e=>{if(e.metaKey||e.ctrlKey){e.preventDefault();zoom(i,e.deltaY<0?1.12:1/1.12)}},{passive:false});
      let drag=false,x=0,y=0,left=0,top=0;
      el.addEventListener('pointerdown',e=>{if(e.button!==0)return;drag=true;x=e.clientX;y=e.clientY;left=el.scrollLeft;top=el.scrollTop;el.setPointerCapture(e.pointerId)});
      el.addEventListener('pointermove',e=>{if(drag){el.scrollLeft=left-(e.clientX-x);el.scrollTop=top-(e.clientY-y)}});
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
