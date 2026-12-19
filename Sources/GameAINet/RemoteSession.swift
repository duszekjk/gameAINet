import Foundation
import Combine
import SwiftUI

// Main-queue session coordinator. Host adapters must validate every command.
final class RemoteSession: ObservableObject {
    @Published private(set) var devices: [RemoteProtocol.Device] = []
    @Published private(set) var snapshots: [UUID: RemoteProtocol.Snapshot] = [:]
    @Published private(set) var lastError: String?
    @Published private(set) var pending: Set<UUID> = []

    private let transport = RemoteTransport()
    private let fast = RemoteTransport(serviceType: "_gameainet-fast._tcp")
    private var fastPeers: [UUID: UUID] = [:]
    private var fastRequests: [UUID: RemoteProtocol.Command] = [:]
    private let criticalActions: Set<String> = ["record.start", "record.stop", "play.start", "play.stop"]
    private var peers: [UUID: RemoteProtocol.Device] = [:]
    private var completed: [UUID: [UUID: RemoteProtocol.CommandResult]] = [:]
    private var requests: [UUID: UUID] = [:]
    private var snapshotRequests: Set<UUID> = []
    private var completedOrder: [UUID: [UUID]] = [:]
    private let completedLimit = 4096
    private var local: RemoteProtocol.Device?
    private var lastSent: [UUID: RemoteProtocol.Snapshot] = [:]
    private var lastFullSnapshot: [UUID: Date] = [:]
    var execute: ((RemoteProtocol.Command, Bool) -> RemoteProtocol.CommandResult)?
    var snapshot: ((String) -> RemoteProtocol.Snapshot?)?

    init() {
        transport.onConnect = { [weak self] link in
            guard let self, let local = self.local else { return }
            self.transport.send(.hello(local), to: link)
        }
        transport.onMessage = { [weak self] link, message in self?.receive(link, message.payload) }
        transport.onDisconnect = { [weak self] link in
            guard let self else { return }
            if let peer = self.peers.removeValue(forKey: link) {
                self.snapshots.removeValue(forKey: peer.id)
                self.snapshotRequests.remove(peer.id)
                for fastLink in self.fastPeers.filter({ $0.value == peer.id }).map({ $0.key }) { self.fast.close(fastLink) }
            }
            self.lastSent.removeValue(forKey: link)
            self.lastFullSnapshot.removeValue(forKey: link)
            for id in self.requests.filter({ $0.value == link }).map({ $0.key }) {
                self.fastRequests.removeValue(forKey: id)
                self.pending.remove(id)
                self.requests.removeValue(forKey: id)
                self.lastError = "Connection lost; command outcome unknown."
            }
            self.refreshDevices()
        }
        transport.onError = { [weak self] error in self?.lastError = error }
        fast.onConnect = { [weak self] link in
            guard let self, let local = self.local else { return }
            self.fast.send(.hello(local), to: link)
        }
        fast.onMessage = { [weak self] link, message in self?.receiveFast(link, message.payload) }
        fast.onDisconnect = { [weak self] link in
            guard let self, let peer = self.fastPeers.removeValue(forKey: link) else { return }
            for (id, command) in Array(self.fastRequests) {
                guard let ordinary = self.requests[id], self.peers[ordinary]?.id == peer else { continue }
                self.fastRequests.removeValue(forKey: id)
                self.transport.send(.command(command), to: ordinary)
            }
        }
    }

    func start(_ device: RemoteProtocol.Device) {
        stop()
        local = device
        do { try transport.start(deviceID: device.id, username: device.username) }
        catch { lastError = error.localizedDescription }
        do { try fast.start(deviceID: device.id, username: device.username) }
        catch { /* Ordinary transport remains available. */ }
    }

    func stop() {
        fastRequests.removeAll()
        fastPeers.removeAll()
        fast.stop()
        transport.stop()
        local = nil
        peers.removeAll()
        lastSent.removeAll()
        lastFullSnapshot.removeAll()
        completed.removeAll()
        completedOrder.removeAll()
        snapshots.removeAll()
        snapshotRequests.removeAll()
        lastError = nil
        pending.removeAll()
        requests.removeAll()
        devices = []
    }

    func updateCatalog(_ device: RemoteProtocol.Device) {
        guard let local, local.id == device.id, local.username == device.username else { return }
        guard local != device else { return }
        self.local = device
        for link in peers.keys { transport.send(.catalog(device), to: link) }
    }

    func publish(_ state: RemoteProtocol.Snapshot) {
        guard state.projectID == local?.activeProjectID else { return }
        for link in peers.keys {
            if Date().timeIntervalSince(lastFullSnapshot[link] ?? .distantPast) >= 5 {
                transport.send(.snapshot(state), to: link)
                lastFullSnapshot[link] = Date()
            } else if let previous = lastSent[link], previous.projectID == state.projectID {
                let changed = state.fields.filter { previous.fields[$0.key] != $0.value }
                let removed = previous.fields.keys.filter { state.fields[$0] == nil }
                guard !changed.isEmpty || !removed.isEmpty else { continue }
                if state.revision > previous.revision {
                    transport.send(.snapshotDelta(.init(projectID: state.projectID,
                        baseRevision: previous.revision, revision: state.revision,
                        changed: changed, removed: removed)), to: link)
                } else {
                    transport.send(.snapshot(state), to: link)
                }
            } else {
                transport.send(.snapshot(state), to: link)
            }
            lastSent[link] = state
        }
    }

    @discardableResult
    func send(deviceID: UUID, projectID: String, action: String,
              arguments: [String: RemoteProtocol.Value] = [:], open: Bool = false) -> UUID? {
        guard let link = peers.first(where: { $0.value.id == deviceID })?.key else {
            lastError = "Device is not connected."
            return nil
        }
        guard open || peers[link]?.activeProjectID == projectID else {
            lastError = "The selected project is no longer active on the host."
            return nil
        }
        let command = RemoteProtocol.Command(id: UUID(), projectID: projectID, action: action, arguments: arguments)
        lastError = nil
        pending.insert(command.id)
        requests[command.id] = link
        if !open, arguments.isEmpty, criticalActions.contains(action),
           let priority = fastPeers.first(where: { $0.value == deviceID })?.key {
            fastRequests[command.id] = command
            fast.send(.command(command), to: priority)
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.25) { [weak self] in
                guard let self, let retry = self.fastRequests.removeValue(forKey: command.id),
                      self.requests[command.id] == link else { return }
                self.transport.send(.command(retry), to: link)
            }
        } else {
            transport.send(open ? .openProject(command) : .command(command), to: link)
        }
        DispatchQueue.main.asyncAfter(deadline: .now() + 5) { [weak self] in
            guard let self, self.requests.removeValue(forKey: command.id) != nil else { return }
            self.fastRequests.removeValue(forKey: command.id)
            self.pending.remove(command.id)
            self.lastError = "Host acknowledgement timed out; command outcome unknown."
            if let current = self.peers[link]?.activeProjectID {
                self.transport.send(.requestSnapshot(current), to: link)
            }
        }
        return command.id
    }

    private func refreshDevices() {
        devices = peers.values.sorted { ($0.name, $0.id.uuidString) < ($1.name, $1.id.uuidString) }
    }

    private func receive(_ link: UUID, _ payload: RemoteProtocol.Payload) {
        guard let local else { transport.close(link); return }
        if case .hello(let device) = payload {
            guard peers[link] == nil, device.username == local.username, device.id != local.id,
                  !local.username.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
                  !peers.contains(where: { $0.key != link && $0.value.id == device.id }) else {
                transport.close(link)
                return
            }
            peers[link] = device
            refreshDevices()
            if let project = device.activeProjectID {
                transport.send(.requestSnapshot(project), to: link)
            }
            return
        }
        guard let peer = peers[link] else { transport.close(link); return }
        switch payload {
        case .hello: break
        case .catalog(let device):
            guard device.id == peer.id, device.username == local.username else { transport.close(link); return }
            peers[link] = device
            if peer.activeProjectID != device.activeProjectID {
                snapshots.removeValue(forKey: peer.id)
                snapshotRequests.remove(peer.id)
                if let project = device.activeProjectID { transport.send(.requestSnapshot(project), to: link) }
            }
            refreshDevices()
        case .snapshot(let state):
            guard state.projectID == peer.activeProjectID else { return }
            if let previous = snapshots[peer.id], previous.projectID == state.projectID, previous.revision > state.revision { return }
            snapshots[peer.id] = state
            snapshotRequests.remove(peer.id)
        case .snapshotDelta(let delta):
            guard delta.projectID == peer.activeProjectID else { return }
            guard let previous = snapshots[peer.id],
                  previous.projectID == delta.projectID,
                  previous.revision == delta.baseRevision,
                  delta.revision > delta.baseRevision else {
                if snapshotRequests.insert(peer.id).inserted {
                    transport.send(.requestSnapshot(delta.projectID), to: link)
                    DispatchQueue.main.asyncAfter(deadline: .now() + 2) { [weak self] in
                        guard let self, self.snapshotRequests.remove(peer.id) != nil, self.peers[link]?.activeProjectID == delta.projectID else { return }
                        self.transport.send(.requestSnapshot(delta.projectID), to: link)
                    }
                }
                return
            }
            var fields = previous.fields
            for key in delta.removed { fields.removeValue(forKey: key) }
            for (key, value) in delta.changed { fields[key] = value }
            snapshots[peer.id] = .init(projectID: delta.projectID, revision: delta.revision, fields: fields)
        case .requestSnapshot(let project):
            if project == local.activeProjectID, let state = snapshot?(project) {
                transport.send(.snapshot(state), to: link)
                lastSent[link] = state
            }
        case .result(let result):
            guard requests[result.id] == link else { return }
            fastRequests.removeValue(forKey: result.id)
            requests.removeValue(forKey: result.id)
            pending.remove(result.id)
            if !result.accepted { lastError = result.error ?? "Command rejected." }
        case .openProject(let command):
            handle(command, peer: peer.id, link: link, open: true)
        case .command(let command):
            handle(command, peer: peer.id, link: link, open: false)
        }
    }

    private func receiveFast(_ link: UUID, _ payload: RemoteProtocol.Payload) {
        guard let local else { fast.close(link); return }
        if case .hello(let device) = payload {
            guard fastPeers[link] == nil, device.username == local.username, device.id != local.id,
                  !fastPeers.values.contains(device.id) else { fast.close(link); return }
            fastPeers[link] = device.id
            return
        }
        guard let peer = fastPeers[link], let ordinary = peers.first(where: { $0.value.id == peer })?.key else {
            fast.close(link); return
        }
        switch payload {
        case .command(let command):
            guard command.arguments.isEmpty, criticalActions.contains(command.action) else { fast.close(link); return }
            let result: RemoteProtocol.CommandResult
            if let cached = completed[peer]?[command.id] { result = cached }
            else {
                result = execute?(command, false) ?? .init(id: command.id, accepted: false, error: "Host action unavailable.")
                remember(result, for: peer)
            }
            fast.send(.result(result), to: link)
            if result.accepted, let state = snapshot?(command.projectID) { publish(state) }
        case .result(let result):
            guard requests[result.id] == ordinary else { return }
            fastRequests.removeValue(forKey: result.id)
            requests.removeValue(forKey: result.id)
            pending.remove(result.id)
            if !result.accepted { lastError = result.error ?? "Command rejected." }
        default: fast.close(link)
        }
    }

    private func remember(_ result: RemoteProtocol.CommandResult, for peer: UUID) {
        completed[peer, default: [:]][result.id] = result
        completedOrder[peer, default: []].append(result.id)
        if let count = completedOrder[peer]?.count, count > completedLimit {
            let expired = completedOrder[peer, default: []].removeFirst()
            completed[peer]?.removeValue(forKey: expired)
        }
    }

    private func handle(_ command: RemoteProtocol.Command, peer: UUID, link: UUID, open: Bool) {
        if let result = completed[peer]?[command.id] {
            transport.send(.result(result), to: link)
            return
        }
        let result = execute?(command, open) ?? .init(id: command.id, accepted: false, error: "Host action unavailable.")
        remember(result, for: peer)
        transport.send(.result(result), to: link)
        if result.accepted, let state = snapshot?(command.projectID) { publish(state) }
    }
}


// Shared view-facing adapter. Local bindings retain their original behavior;
// remote bindings read authoritative host state and submit typed field edits.
struct ProjectSessionBindings {
    let remoteState: (() -> RemoteProtocol.Snapshot?)?
    let remoteAction: ((String, [String: RemoteProtocol.Value]) -> Void)?

    var hostPlatform: RemoteProtocol.PresentationPlatform? = nil
    var snapshotRevision: UInt64 = 0

    static var local: Self { .init(remoteState: nil, remoteAction: nil) }
    var isRemote: Bool { remoteAction != nil }

    func binding<T>(_ local: Binding<T>, field: String,
                    decode: @escaping (RemoteProtocol.Value) -> T?,
                    encode: @escaping (T) -> RemoteProtocol.Value) -> Binding<T> {
        guard let remoteAction else { return local }
        return Binding(get: {
            guard let value = remoteState?()?.fields[field], let decoded = decode(value) else {
                return local.wrappedValue
            }
            return decoded
        }, set: { value in
            remoteAction("setting.set", ["field": .text(field), "value": encode(value)])
        })
    }

    func toggle(_ local: Binding<Bool>, field: String) -> Binding<Bool> {
        guard let remoteAction else { return local }
        return Binding(get: { if case .bool(let value)? = remoteState?()?.fields[field] { return value }; return false },
                       set: { remoteAction("setting.set", ["field": .text(field), "value": .bool($0)]) })
    }

    func integer(_ local: Binding<Int>, field: String) -> Binding<Int> {
        guard let remoteAction else { return local }
        return Binding(get: { if case .integer(let value)? = remoteState?()?.fields[field] { return value }; return 0 },
                       set: { remoteAction("setting.set", ["field": .text(field), "value": .integer($0)]) })
    }

    func number(_ local: Binding<Double>, field: String) -> Binding<Double> {
        guard let remoteAction else { return local }
        return Binding(get: { if case .number(let value)? = remoteState?()?.fields[field], value.isFinite { return value }; return 0 },
                       set: { remoteAction("setting.set", ["field": .text(field), "value": $0.isFinite ? .number($0) : .null]) })
    }

    func text(_ local: Binding<String>, field: String) -> Binding<String> {
        guard let remoteAction else { return local }
        return Binding(get: { if case .text(let value)? = remoteState?()?.fields[field] { return value }; return "" },
                       set: { remoteAction("setting.set", ["field": .text(field), "value": .text($0)]) })
    }

    func trainingMode(_ local: Binding<String>) -> Binding<String> {
        guard let remoteAction else { return local }
        return Binding(get: { self.string("training.mode", fallback: local.wrappedValue) },
                       set: { mode in remoteAction("training.mode", ["value": .text(mode)]) })
    }

    var isMobileHost: Bool { hostPlatform == .iPad || hostPlatform == .iPhone }

    func action(_ name: String, arguments: [String: RemoteProtocol.Value] = [:], local: () -> Void) {
        if let remoteAction { remoteAction(name, arguments) } else { local() }
    }
    func value(_ field: String) -> RemoteProtocol.Value? { remoteState?()?.fields[field] }
    func bool(_ field: String, fallback: Bool) -> Bool {
        guard isRemote else { return fallback }
        guard case .bool(let v)? = value(field) else { return false }
        return v
    }
    func string(_ field: String, fallback: String) -> String {
        guard isRemote else { return fallback }
        guard case .text(let v)? = value(field) else { return "" }
        return v
    }
    func integerValue(_ field: String, fallback: Int) -> Int {
        guard isRemote else { return fallback }
        guard case .integer(let v)? = value(field) else { return 0 }
        return v
    }
    func doubleValue(_ field: String, fallback: Double) -> Double {
        guard isRemote else { return fallback }
        guard case .number(let v)? = value(field), v.isFinite else { return 0 }
        return v
    }
    func integers(_ field: String, fallback: [Int]) -> [Int] {
        guard isRemote else { return fallback }
        guard case .array(let array)? = value(field) else { return [] }
        return array.compactMap { if case .integer(let v) = $0 { return v }; return nil }
    }
    func optionalNumber(_ field: String, local: Double? = nil) -> Double? {
        guard isRemote else { return local }
        guard case .number(let v)? = value(field), v.isFinite else { return nil }
        return v
    }
    func objects(_ field: String) -> [[String: RemoteProtocol.Value]] {
        guard case .array(let values)? = value(field) else { return [] }
        return values.compactMap { if case .object(let object) = $0 { return object }; return nil }
    }
    func numbers(_ field: String, local: [String: Double] = [:]) -> [String: Double] {
        guard isRemote else { return local }
        guard case .object(let values)? = value(field) else { return [:] }
        return values.compactMapValues { if case .number(let v) = $0, v.isFinite { return v }; return nil }
    }
    func keySelection(_ local: Binding<Set<Int>?>, field: String) -> Binding<Set<Int>?> {
        binding(local, field: field, decode: { value -> Set<Int>?? in
            if case .null = value { return .some(nil) }
            guard case .array(let values) = value else { return nil }
            return .some(Set(values.compactMap { if case .integer(let key) = $0 { return key }; return nil }))
        }, encode: { keys in keys.map { .array($0.sorted().map { .integer($0) }) } ?? .null })
    }
    func remoteConfiguration(_ fallback: RecorderConfiguration) -> RecorderConfiguration {
        guard isRemote, case .text(let json)? = value("record.configuration"),
              let decoded = try? JSONDecoder().decode(RecorderConfiguration.self, from: Data(json.utf8)) else { return fallback }
        return decoded
    }
    func set(_ field: String, _ value: RemoteProtocol.Value, local: () -> Void) {
        action("setting.set", arguments: ["field": .text(field), "value": value], local: local)
    }
}

// Explicit allowlist of typed writable settings. No arbitrary key-path access
// from the network. The same registration supplies state and applies edits.
struct ProjectSettingRegistry {
    private struct Entry {
        let read: () -> RemoteProtocol.Value
        let write: (RemoteProtocol.Value) -> Bool
    }
    private var entries: [String: Entry] = [:]

    mutating func register<T>(_ field: String, binding: Binding<T>,
                              decode: @escaping (RemoteProtocol.Value) -> T?,
                              encode: @escaping (T) -> RemoteProtocol.Value,
                              validate: @escaping (T) -> Bool = { _ in true }) {
        entries[field] = Entry(read: { encode(binding.wrappedValue) }, write: { value in
            guard let decoded = decode(value), validate(decoded) else { return false }
            binding.wrappedValue = decoded
            return true
        })
    }

    var fields: [String: RemoteProtocol.Value] { entries.mapValues { $0.read() } }
    func set(_ field: String, value: RemoteProtocol.Value) -> Bool { entries[field]?.write(value) ?? false }
}
