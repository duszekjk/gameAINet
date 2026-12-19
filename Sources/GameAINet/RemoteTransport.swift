import Foundation
import Network

// All callbacks and mutable connection state are confined to the main queue.
final class RemoteTransport {
    var onMessage: ((UUID, RemoteProtocol.Envelope) -> Void)?
    var onDisconnect: ((UUID) -> Void)?
    var onError: ((String) -> Void)?
    var onConnect: ((UUID) -> Void)?

    private let serviceType: String
    init(serviceType: String = RemoteProtocol.serviceType) { self.serviceType = serviceType }

    private var listener: NWListener?
    private var browser: NWBrowser?
    private var links: [UUID: NWConnection] = [:]
    private var decoders: [UUID: RemoteProtocol.Decoder] = [:]
    private var outgoing: [NWEndpoint: UUID] = [:]
    private var discovered: Set<NWEndpoint> = []
    private var serviceName = ""
    private var generation = UUID()

    private func parameters() -> NWParameters {
        let tcp = NWProtocolTCP.Options()
        tcp.noDelay = true
        let p = NWParameters(tls: nil, tcp: tcp)
        p.includePeerToPeer = true
        return p
    }

    func start(deviceID: UUID, username: String) throws {
        stop()
        let group = username.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !group.isEmpty else { return }
        // Stable discovery name, without exposing the username in plaintext.
        // This is a grouping filter, not authentication.
        let prefix = group.utf8.reduce(UInt64(14695981039346656037)) {
            ($0 ^ UInt64($1)) &* 1099511628211
        }
        let groupPrefix = String(prefix, radix: 16) + "-"
        serviceName = groupPrefix + deviceID.uuidString.lowercased()
        let current = generation
        let l = try NWListener(using: parameters())
        l.service = NWListener.Service(name: serviceName, type: serviceType)
        l.newConnectionHandler = { [weak self] connection in
            guard let self, self.generation == current else { connection.cancel(); return }
            self.attach(connection)
        }
        l.stateUpdateHandler = { [weak self] state in
            guard let self, self.generation == current else { return }
            if case .failed(let error) = state { self.onError?(error.localizedDescription) }
        }
        listener = l
        l.start(queue: .main)

        let b = NWBrowser(for: .bonjour(type: serviceType, domain: nil), using: parameters())
        b.browseResultsChangedHandler = { [weak self] results, _ in
            guard let self, self.generation == current else { return }
            self.discovered = Set(results.compactMap { result in
                guard case .service(let name, _, _, _) = result.endpoint,
                      name.hasPrefix(groupPrefix), name > self.serviceName else { return nil }
                return result.endpoint
            })
            for endpoint in self.discovered where self.outgoing[endpoint] == nil {
                self.connect(endpoint)
            }
        }
        b.stateUpdateHandler = { [weak self] state in
            guard let self, self.generation == current else { return }
            if case .failed(let error) = state { self.onError?(error.localizedDescription) }
        }
        browser = b
        b.start(queue: .main)
    }

    private func connect(_ endpoint: NWEndpoint) {
        let id = UUID()
        outgoing[endpoint] = id
        attach(NWConnection(to: endpoint, using: parameters()), id: id)
    }

    private func attach(_ connection: NWConnection, id: UUID = UUID()) {
        links[id] = connection
        decoders[id] = RemoteProtocol.Decoder()
        connection.stateUpdateHandler = { [weak self] state in
            guard let self, self.links[id] != nil else { return }
            switch state {
            case .ready:
                self.onConnect?(id)
                self.receive(id)
            case .failed(let error):
                self.onError?(error.localizedDescription)
                self.close(id)
            case .cancelled:
                self.close(id)
            default: break
            }
        }
        connection.start(queue: .main)
    }

    private func receive(_ id: UUID) {
        links[id]?.receive(minimumIncompleteLength: 1, maximumLength: 65536) { [weak self] data, _, complete, error in
            guard let self, var decoder = self.decoders[id] else { return }
            do {
                if let data {
                    let messages = try decoder.append(data)
                    self.decoders[id] = decoder
                    for message in messages {
                        guard self.links[id] != nil else { return }
                        self.onMessage?(id, message)
                    }
                }
            } catch {
                self.onError?(error.localizedDescription)
                self.close(id)
                return
            }
            if complete || error != nil { self.close(id) }
            else { self.receive(id) }
        }
    }

    func send(_ payload: RemoteProtocol.Payload, to id: UUID) {
        guard let connection = links[id] else { return }
        do {
            let bytes = try RemoteProtocol.encode(.init(payload: payload))
            connection.send(content: bytes, completion: .contentProcessed { [weak self] error in
                if error != nil { self?.close(id) }
            })
        } catch { onError?(error.localizedDescription) }
    }

    func close(_ id: UUID) {
        guard let connection = links.removeValue(forKey: id) else { return }
        decoders.removeValue(forKey: id)
        connection.cancel()
        let endpoint = outgoing.first(where: { $0.value == id })?.key
        if let endpoint { outgoing.removeValue(forKey: endpoint) }
        onDisconnect?(id)
        if let endpoint, discovered.contains(endpoint) {
            let current = generation
            DispatchQueue.main.asyncAfter(deadline: .now() + 2) { [weak self] in
                guard let self, self.generation == current,
                      self.discovered.contains(endpoint), self.outgoing[endpoint] == nil else { return }
                self.connect(endpoint)
            }
        }
    }

    func stop() {
        generation = UUID()
        browser?.cancel()
        listener?.cancel()
        browser = nil
        listener = nil
        discovered.removeAll()
        for id in Array(links.keys) { close(id) }
        outgoing.removeAll()
    }
}
