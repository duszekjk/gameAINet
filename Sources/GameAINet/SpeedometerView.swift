import SwiftUI
import AppKit

struct SpeedometerView: View {
    let dataset: URL
    var initialSession: URL? = nil
    var screenshot: URL? = nil
    @State private var unconfiguredOnly = false
    private func configured(_ sample: Sample) -> Bool {
        FileManager.default.fileExists(atPath: sample.folder.appendingPathComponent("speed_region.json").path)
    }
    private var remainingIndices: [Int] { samples.indices.filter { $0 >= index && !configured(samples[$0]) } }
    private struct Quality: Decodable { let total: Int; let valid: Int; let needs_correction: Bool }
    private func quality(_ sample: Sample) -> Quality? {
        guard configured(sample), let data = try? Data(contentsOf: sample.folder.appendingPathComponent("speed_quality.json")) else { return nil }
        return try? JSONDecoder().decode(Quality.self, from: data)
    }
    private var visibleIndices: [Int] { samples.indices.filter { !unconfiguredOnly || !configured(samples[$0]) || quality(samples[$0])?.needs_correction == true } }
    @Environment(\.dismiss) private var dismiss
    private struct Sample { let folder: URL; let images: [URL] }
    @State private var frameIndex = 0
    private var currentImage: URL { samples[index].images[frameIndex] }
    private func switchFrame(_ target: Int) {
        frameIndex = min(max(0,target),samples[index].images.count-1)
        bitmap = (try? Data(contentsOf: currentImage)).flatMap { NSBitmapImageRep(data: $0) }
        refreshPreview()
    }
    private struct Region: Codable {
        var box: [Double]
        var unit: String
        var color: String?
        var tolerance: Int
        var version = 2
    }
    @State private var samples: [Sample] = []
    @State private var index = 0
    @State private var bitmap: NSBitmapImageRep?
    @State private var box: CGRect?
    @State private var origin: CGPoint?
    @State private var unit = "km/h"
    @State private var color = Color.white
    @State private var filter = true
    @State private var tolerance = 60.0
    @State private var picking = false
    @State private var error = ""
    @State private var preview: NSImage?
    @State private var filtered: NSImage?
    @State private var reading = ""
    @State private var testing = false
    @State private var confirmRemaining = false

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            if screenshot == nil {
            Toggle("Unconfigured sessions only", isOn: $unconfiguredOnly).disabled(testing)
                .onChange(of: unconfiguredOnly) {
                    if unconfiguredOnly && !visibleIndices.contains(index), let next = visibleIndices.first(where: { $0 >= index }) ?? visibleIndices.first { index = next; load() }
                }
            }
            if !visibleIndices.isEmpty {
                HStack(alignment: .top, spacing: 16) {
                GeometryReader { geo in
                    if let bitmap {
                        let size = CGSize(width: bitmap.pixelsWide, height: bitmap.pixelsHigh)
                        let scale = min(geo.size.width / size.width, geo.size.height / size.height)
                        let w = size.width * scale
                        let h = size.height * scale
                        ZStack(alignment: .topLeading) {
                            Image(nsImage: image(bitmap)).resizable().frame(width: w, height: h)
                            if let box {
                                Rectangle().stroke(Color.green, lineWidth: 2)
                                    .frame(width: box.width*w, height: box.height*h)
                                    .offset(x: box.minX*w, y: box.minY*h)
                            }
                        }
                        .frame(width: w, height: h)
                        .contentShape(Rectangle())
                        .gesture(DragGesture(minimumDistance: 0).onChanged { value in
                            guard !picking else { return }
                            let p = normalized(value.location, w, h)
                            let start = origin ?? normalized(value.startLocation, w, h)
                            origin = start
                            box = CGRect(x: min(start.x,p.x), y: min(start.y,p.y), width: abs(start.x-p.x), height: abs(start.y-p.y))
                        }.onEnded { value in
                            if picking {
                                let p = normalized(value.location,w,h)
                                if let cg = bitmap.cgImage, let pixel = cg.cropping(to: CGRect(x: min(bitmap.pixelsWide-1,Int(p.x*CGFloat(bitmap.pixelsWide))), y: min(bitmap.pixelsHigh-1,Int(p.y*CGFloat(bitmap.pixelsHigh))), width: 1, height: 1)), let rgb = rgba(pixel) {
                                    let c = NSColor(srgbRed: CGFloat(rgb[0])/255, green: CGFloat(rgb[1])/255, blue: CGFloat(rgb[2])/255, alpha: 1)
                                    color = Color(nsColor: c)
                                    filter = true
                                }
                                picking = false
                            }
                            origin = nil
                            refreshPreview()
                        })
                        .frame(maxWidth: .infinity, maxHeight: .infinity)
                    }
                }
                    Divider()
                    ScrollView {
                        VStack(alignment: .leading, spacing: 14) {
                            Text("Speedometer setup").font(.title2.bold())
                            ProgressView(value: Double(index + 1), total: Double(samples.count))
                            Text("Session \((visibleIndices.firstIndex(of: index) ?? 0) + 1) / \(visibleIndices.count)").font(.subheadline.bold())
                            if let q = quality(samples[index]), q.total > 0 {
                                Text("\(q.needs_correction ? "Needs correction" : "Configured") · \(q.valid * 100 / q.total)% readable")
                                    .padding(6).background(q.needs_correction ? Color.red.opacity(0.2) : Color.clear, in: .rect(cornerRadius: 6))
                            } else {
                                Text(configured(samples[index]) ? "Configured · not evaluated" : "Not configured").font(.caption)
                            }
                            if samples[index].images.count > 1 {
                                Text("Frame \(frameIndex + 1) / \(samples[index].images.count)").monospacedDigit()
                                Slider(value: Binding(get: { Double(frameIndex) }, set: { switchFrame(Int($0)) }), in: 0...Double(samples[index].images.count-1), step: 1).disabled(testing)
                                HStack {
                                    Button("Previous frame") { switchFrame(frameIndex-1) }
                                    Button("Next frame") { switchFrame(frameIndex+1) }
                                    Button("Random") { switchFrame(Int.random(in: samples[index].images.indices)) }
                                }.disabled(testing)
                            }
                            Text(samples[index].folder.lastPathComponent).font(.caption).textSelection(.enabled)
                            Text(picking ? "Click a digit to sample its color." : "Drag a rectangle tightly around the speed digits.").foregroundStyle(.secondary)
                            Divider()
                            Toggle("Filter text color", isOn: $filter)
                            ColorPicker("Text color", selection: $color, supportsOpacity: false)
                            Button(picking ? "Cancel picking" : "Pick from screenshot") { picking.toggle() }
                            HStack {
                                Text("Tolerance")
                                Slider(value: $tolerance, in: 0...255, step: 1)
                                Text("\(Int(tolerance))").monospacedDigit()
                            }
                            Picker("Unit", selection: $unit) { Text("km/h").tag("km/h"); Text("mph").tag("mph") }
                            Divider()
                            cropView("Original crop", preview)
                            cropView("OCR input", filtered)
                            Button("Test OCR", systemImage: "viewfinder") { testOCR() }.buttonStyle(.glass).disabled(testing || region == nil)
                            Text(reading).foregroundStyle(.secondary)
                            Divider()
                            if screenshot == nil { Button("No speedometer") { skip() }.disabled(testing) }
                            Button(screenshot == nil ? "Continue" : "Save configuration", systemImage: "arrow.right") { save() }.buttonStyle(.glassProminent).disabled(region == nil || testing).keyboardShortcut(.defaultAction)
                            if screenshot == nil {
                                Button("Apply to all remaining sessions…") { confirmRemaining = true }.buttonStyle(.glass)
                                    .disabled(region == nil || testing)
                            }
                            Button("Close") { dismiss() }
                            if !error.isEmpty { Text(error).foregroundStyle(.red).textSelection(.enabled) }
                        }.padding(.trailing, 4)
                    }.frame(minWidth: 300, idealWidth: 340, maxWidth: 400)
                }
            } else {
                HStack {
                    Text(error.isEmpty ? (samples.isEmpty ? "Loading sessions…" : "All sessions are configured") : error).textSelection(.enabled)
                    Spacer()
                    Button("Close") { dismiss() }
                }
            }
        }
        .padding(20).frame(minWidth: 850, idealWidth: min(2100, NSScreen.main?.visibleFrame.width ?? 2100), minHeight: 650, idealHeight: min(1350, NSScreen.main?.visibleFrame.height ?? 1350))
        .confirmationDialog("Apply current configuration to all remaining sessions?", isPresented: $confirmRemaining, titleVisibility: .visible) {
            Button("Apply to \(remainingIndices.count) sessions") { applyRemaining() }
            Button("Cancel", role: .cancel) {}
        } message: {
            Text("Only the current and later unconfigured sessions are included. Existing configurations and earlier sessions are unchanged.")
        }
        .task { discover() }
        .onChange(of: color) {  refreshPreview() }
        .onChange(of: filter) {  refreshPreview() }
        .onChange(of: tolerance) {  refreshPreview() }
        .onChange(of: unit) {  reading = "" }
    }

    private func image(_ rep: NSBitmapImageRep) -> NSImage {
        let result = NSImage(size: NSSize(width: rep.pixelsWide, height: rep.pixelsHigh))
        result.addRepresentation(rep)
        return result
    }
    private func cropView(_ title: String, _ img: NSImage?) -> some View {
        VStack {
            Text(title).font(.caption)
            if let img { Image(nsImage: img).resizable().scaledToFit() }
            else { Text("Select a region").foregroundStyle(.secondary) }
        }.frame(maxWidth: .infinity).frame(height: 160)
            .background(.quaternary, in: RoundedRectangle(cornerRadius: 16))
    }
    private func normalized(_ p: CGPoint, _ w: CGFloat, _ h: CGFloat) -> CGPoint {
        CGPoint(x: max(0,min(1,p.x/w)), y: max(0,min(1,p.y/h)))
    }
    private var hex: String {
        let c = NSColor(color).usingColorSpace(.sRGB) ?? .white
        return String(format: "#%02x%02x%02x", Int((c.redComponent*255).rounded()), Int((c.greenComponent*255).rounded()), Int((c.blueComponent*255).rounded()))
    }
    private var region: Region? {
        guard let b = box, b.width >= 0.003, b.height >= 0.003 else { return nil }
        return Region(box: [Double(b.minX),Double(b.minY),Double(min(b.width,1-b.minX)),Double(min(b.height,1-b.minY))], unit: unit, color: filter ? hex : nil, tolerance: Int(tolerance))
    }
    private func discover() {
        if let screenshot { samples = [Sample(folder: dataset, images: [screenshot])]; index = 0; load(); return }
        let fm = FileManager.default
        var files: [URL] = []
        let direct = dataset.appendingPathComponent("frames.csv")
        if fm.fileExists(atPath: direct.path) { files = [direct] }
        else if let entries = fm.enumerator(at: dataset, includingPropertiesForKeys: nil, options: [.skipsHiddenFiles]) {
            for case let url as URL in entries where url.lastPathComponent == "frames.csv" { files.append(url) }
        }
        samples = files.sorted { $0.path < $1.path }.compactMap { csv in
            guard let text = try? String(contentsOf: csv, encoding: .utf8) else { return nil }
            let rows = text.split(whereSeparator: \.isNewline)
            guard let header = rows.first, let col = fields(String(header)).firstIndex(of: "file") else { return nil }
            let folder = csv.deletingLastPathComponent()
            let paths = rows.dropFirst().compactMap { row -> URL? in
                let values = fields(String(row))
                guard col < values.count else { return nil }
                let url = folder.appendingPathComponent(values[col])
                return fm.fileExists(atPath: url.path) ? url : nil
            }
            guard !paths.isEmpty else { return nil }
            return Sample(folder: folder, images: paths)
        }
        if samples.isEmpty { error = "No recording sessions with saved screenshots in \(dataset.path)" }
        else {
            if let initialSession, let match = samples.firstIndex(where: { $0.folder.standardizedFileURL == initialSession.standardizedFileURL }) { index = match }
            load()
        }
    }
    private func fields(_ line: String) -> [String] {
        var result: [String] = []; var value = ""; var quoted = false
        for c in line {
            if c == "\"" { quoted.toggle() }
            else if c == "," && !quoted { result.append(value); value = "" }
            else { value.append(c) }
        }
        result.append(value)
        return result.map { $0.replacingOccurrences(of: "\u{FEFF}", with: "") }
    }
    private func load() {
        error = ""; reading = ""
        frameIndex = samples[index].images.count / 2
        bitmap = (try? Data(contentsOf: currentImage)).flatMap { NSBitmapImageRep(data: $0) }
        if bitmap == nil { error = "Cannot open screenshot: \(currentImage.path)" }
        let url = samples[index].folder.appendingPathComponent("speed_region.json")
        if let data = try? Data(contentsOf: url), let r = try? JSONDecoder().decode(Region.self, from: data), r.box.count == 4 {
            box = CGRect(x:r.box[0],y:r.box[1],width:r.box[2],height:r.box[3])
            unit = r.unit; tolerance = Double(r.tolerance); filter = r.color != nil
            if let h = r.color, let n = UInt32(h.dropFirst(),radix:16) {
                color = Color(red:Double((n>>16)&255)/255,green:Double((n>>8)&255)/255,blue:Double(n&255)/255)
            }
        }
        refreshPreview()
    }
    private func refreshPreview() {
        reading = ""
        guard let b = bitmap, let r = region else { preview = nil; filtered = nil; return }
        let x = Int((r.box[0]*Double(b.pixelsWide)).rounded())
        let y = Int((r.box[1]*Double(b.pixelsHigh)).rounded())
        let w = Int(((r.box[0]+r.box[2])*Double(b.pixelsWide)).rounded())-x
        let h = Int(((r.box[1]+r.box[3])*Double(b.pixelsHigh)).rounded())-y
        guard w > 0, h > 0, let crop = b.cgImage?.cropping(to: CGRect(x:x,y:y,width:w,height:h)) else { preview = nil; filtered = nil; return }
        let rep = NSBitmapImageRep(cgImage: crop)
        preview = image(rep)
        guard filter else { filtered = preview; return }
        guard let rgb = rgba(crop) else { filtered = nil; return }
        let target = NSColor(color).usingColorSpace(.sRGB) ?? .white
        let red = Int((target.redComponent*255).rounded())
        let green = Int((target.greenComponent*255).rounded())
        let blue = Int((target.blueComponent*255).rounded())
        var mask = [UInt8](repeating: 255, count: w*h)
        for i in 0..<(w*h) {
            let j = i*4
            let distance = max(abs(Int(rgb[j])-red), max(abs(Int(rgb[j+1])-green), abs(Int(rgb[j+2])-blue)))
            mask[i] = distance <= Int(tolerance) ? 0 : 255
        }
        guard let provider = CGDataProvider(data: Data(mask) as CFData),
              let output = CGImage(width: w, height: h, bitsPerComponent: 8, bitsPerPixel: 8, bytesPerRow: w, space: CGColorSpaceCreateDeviceGray(), bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue), provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent) else { filtered = nil; return }
        filtered = NSImage(cgImage: output, size: NSSize(width: w, height: h))
    }
    private func rgba(_ image: CGImage) -> [UInt8]? {
        let w = image.width, h = image.height
        var bytes = [UInt8](repeating: 0, count: w*h*4)
        let ok = bytes.withUnsafeMutableBytes { buffer -> Bool in
            guard let space = CGColorSpace(name: CGColorSpace.sRGB),
                  let context = CGContext(data: buffer.baseAddress, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w*4, space: space, bitmapInfo: CGBitmapInfo.byteOrder32Big.rawValue | CGImageAlphaInfo.noneSkipLast.rawValue) else { return false }
            context.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))
            return true
        }
        return ok ? bytes : nil
    }

    private func save() {
        guard let r = region else { return }
        do { try JSONEncoder().encode(r).write(to:samples[index].folder.appendingPathComponent("speed_region.json"),options:.atomic); try? FileManager.default.removeItem(at: samples[index].folder.appendingPathComponent("speed_quality.json")); next() }
        catch { self.error = error.localizedDescription }
    }
    private func applyRemaining() {
        guard let r = region, index < samples.count else { return }
        do {
            let data = try JSONEncoder().encode(r)
            for target in remainingIndices {
                index = target
                guard !configured(samples[target]) else { continue }
                try data.write(to: samples[target].folder.appendingPathComponent("speed_region.json"), options: .withoutOverwriting)
            }
            dismiss()
        } catch {
            load()
            self.error = "Bulk apply stopped at session \(index + 1): \(error.localizedDescription). Earlier writes were saved."
        }
    }
    private func skip() {
        let url = samples[index].folder.appendingPathComponent("speed_region.json")
        do {
            if FileManager.default.fileExists(atPath:url.path) { try FileManager.default.removeItem(at:url) }
            box = nil; next()
        } catch { self.error = error.localizedDescription }
    }
    private func next() {
        if let following = visibleIndices.first(where: { $0 > index }) { index = following; load() }
        else if unconfiguredOnly && !visibleIndices.isEmpty, let first = visibleIndices.first, first < index { index = first; load() }
        else { dismiss() }
    }
    private func testOCR() {
        guard let r = region, let data = try? JSONEncoder().encode(r), let json = String(data:data,encoding:.utf8) else { return }
        let root = URL(fileURLWithPath:FileManager.default.currentDirectoryPath)
        let python = root.appendingPathComponent(".venv/bin/python")
        let path = currentImage.path
        testing = true; reading = "Testing…"
        Task {
            let result = await Task.detached { () -> String in
                let p = Process(); let pipe = Pipe()
                p.executableURL = FileManager.default.fileExists(atPath:python.path) ? python : URL(fileURLWithPath:"/usr/bin/python3")
                p.currentDirectoryURL = root.appendingPathComponent("training")
                p.arguments = ["-c","import sys,json,numpy as np; from PIL import Image; from speed_ocr import read_speed; v=read_speed(np.asarray(Image.open(sys.argv[1]).convert('RGB')),json.loads(sys.argv[2])); print('No digits detected' if v is None else str(round(v,1))+' km/h')",path,json]
                p.standardOutput = pipe; p.standardError = pipe
                do { try p.run(); let output = pipe.fileHandleForReading.readDataToEndOfFile(); p.waitUntilExit(); return String(data:output,encoding:.utf8)?.trimmingCharacters(in:.whitespacesAndNewlines) ?? "OCR failed" }
                catch { return error.localizedDescription }
            }.value
            reading = result.contains("No module named 'rapidocr_onnxruntime'") ? "OCR dependency missing. Install rapidocr-onnxruntime in the project Python environment." : result; testing = false
        }
    }
}
