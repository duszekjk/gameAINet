import Foundation
import Network
import CryptoKit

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
    private struct SecureLink {
        let privateKey = Curve25519.KeyAgreement.PrivateKey()
        var buffer = Data()
        var sendKey: SymmetricKey?
        var receiveKey: SymmetricKey?
        var sent: UInt64 = 0
        var received: UInt64 = 0
    }
    private enum SecurityError: Error { case invalidHandshake, invalidFrame, sequenceExhausted }
    private var security: [UUID: SecureLink] = [:]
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
        security[id] = SecureLink()
        connection.stateUpdateHandler = { [weak self] state in
            guard let self, self.links[id] != nil else { return }
            switch state {
            case .ready:
                guard let secure = self.security[id] else { self.close(id); return }
                connection.send(content: secure.privateKey.publicKey.rawRepresentation, completion: .contentProcessed { [weak self] error in
                    if error != nil { self?.close(id) }
                })
                self.receive(id)
                DispatchQueue.main.asyncAfter(deadline: .now() + 5) { [weak self] in
                    if let self, let state = self.security[id], state.receiveKey == nil { self.close(id) }
                }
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
            guard let self, var secure = self.security[id] else { return }
            do {
                if let data { secure.buffer.append(data) }
                if secure.receiveKey == nil, secure.buffer.count >= 32 {
                    let remoteBytes = Data(secure.buffer.prefix(32))
                    secure.buffer.removeFirst(32)
                    let ownBytes = secure.privateKey.publicKey.rawRepresentation
                    guard remoteBytes != ownBytes else { throw SecurityError.invalidHandshake }
                    let remoteKey = try Curve25519.KeyAgreement.PublicKey(rawRepresentation: remoteBytes)
                    let secret = try secure.privateKey.sharedSecretFromKeyAgreement(with: remoteKey)
                    let salt = Data(("GameAINet/3/" + self.serviceType).utf8)
                    func derive(_ from: Data, _ to: Data) -> SymmetricKey {
                        secret.hkdfDerivedSymmetricKey(using: SHA256.self, salt: salt, sharedInfo: from + to, outputByteCount: 32)
                    }
                    secure.sendKey = derive(ownBytes, remoteBytes)
                    secure.receiveKey = derive(remoteBytes, ownBytes)
                    self.security[id] = secure
                    self.onConnect?(id)
                    guard let current = self.security[id] else { return }
                    secure.sent = current.sent
                }
                var messages: [RemoteProtocol.Envelope] = []
                if let key = secure.receiveKey, var decoder = self.decoders[id] {
                    while secure.buffer.count >= 4 {
                        let length = secure.buffer.prefix(4).reduce(0) { ($0 << 8) | Int($1) }
                        guard length >= 28, length <= RemoteProtocol.maximumMessageBytes + 32 else { throw SecurityError.invalidFrame }
                        guard secure.buffer.count >= 4 + length else { break }
                        let sealed = try AES.GCM.SealedBox(combined: Data(secure.buffer.dropFirst(4).prefix(length)))
                        guard secure.received < UInt64.max else { throw SecurityError.sequenceExhausted }
                        let plain = try AES.GCM.open(sealed, using: key, authenticating: Self.sequence(secure.received))
                        secure.received += 1
                        secure.buffer.removeFirst(4 + length)
                        messages.append(contentsOf: try decoder.append(plain))
                    }
                    self.decoders[id] = decoder
                }
                self.security[id] = secure
                for message in messages {
                    guard self.links[id] != nil else { return }
                    self.onMessage?(id, message)
                }
            } catch {
                self.onError?("Secure connection failed: " + error.localizedDescription)
                self.close(id)
                return
            }
            if complete || error != nil { self.close(id) }
            else { self.receive(id) }
        }
    }

    private static func sequence(_ value: UInt64) -> Data {
        var big = value.bigEndian
        return withUnsafeBytes(of: &big) { Data($0) }
    }

    func send(_ payload: RemoteProtocol.Payload, to id: UUID) {
        guard let connection = links[id], var secure = security[id], let key = secure.sendKey else { return }
        do {
            guard secure.sent < UInt64.max else { throw SecurityError.sequenceExhausted }
            let plain = try RemoteProtocol.encode(.init(payload: payload))
            let sealed = try AES.GCM.seal(plain, using: key, authenticating: Self.sequence(secure.sent))
            guard let combined = sealed.combined else { throw SecurityError.invalidFrame }
            let length = UInt32(combined.count)
            var bytes = Data([UInt8(length >> 24), UInt8((length >> 16) & 255), UInt8((length >> 8) & 255), UInt8(length & 255)])
            bytes.append(combined)
            secure.sent += 1
            security[id] = secure
            connection.send(content: bytes, completion: .contentProcessed { [weak self] error in
                if error != nil { self?.close(id) }
            })
        } catch { onError?(error.localizedDescription); close(id) }
    }

    func close(_ id: UUID) {
        guard let connection = links.removeValue(forKey: id) else { return }
        decoders.removeValue(forKey: id)
        security.removeValue(forKey: id)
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
