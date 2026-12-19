import Foundation
import Combine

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
    private var completedOrder: [UUID: [UUID]] = [:]
    private let completedLimit = 4096
    private var local: RemoteProtocol.Device?
    private var lastSent: [UUID: RemoteProtocol.Snapshot] = [:]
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
            }
            self.lastSent.removeValue(forKey: link)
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
        completed.removeAll()
        completedOrder.removeAll()
        snapshots.removeAll()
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
        for link in peers.keys {
            if let previous = lastSent[link], previous.projectID == state.projectID {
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
            guard device.username == local.username, device.id != local.id,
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
                if let project = device.activeProjectID { transport.send(.requestSnapshot(project), to: link) }
            }
            refreshDevices()
        case .snapshot(let state):
            guard state.projectID == peer.activeProjectID else { return }
            if let previous = snapshots[peer.id], previous.projectID == state.projectID, previous.revision > state.revision { return }
            snapshots[peer.id] = state
        case .snapshotDelta(let delta):
            guard delta.projectID == peer.activeProjectID else { return }
            guard let previous = snapshots[peer.id],
                  previous.projectID == delta.projectID,
                  previous.revision == delta.baseRevision,
                  delta.revision > delta.baseRevision else {
                transport.send(.requestSnapshot(delta.projectID), to: link)
                return
            }
            var fields = previous.fields
            for key in delta.removed { fields.removeValue(forKey: key) }
            for (key, value) in delta.changed { fields[key] = value }
            snapshots[peer.id] = .init(projectID: delta.projectID, revision: delta.revision, fields: fields)
        case .requestSnapshot(let project):
            if let state = snapshot?(project) {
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
            guard device.username == local.username, device.id != local.id,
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
