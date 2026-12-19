import Foundation

// Transport-independent wire types. No image payloads or local credentials.
enum RemoteProtocol {
    static let version = 3
    static let serviceType = "_gameainet._tcp"
    static let maximumMessageBytes = 8 * 1024 * 1024

    struct Project: Codable, Equatable, Identifiable {
        let id: String
        let name: String
    }

    enum PresentationPlatform: String, Codable, Equatable {
        case mac, iPad, iPhone
    }

    struct Device: Codable, Equatable, Identifiable {
        let id: UUID
        let name: String
        let username: String
        let projects: [Project]
        let activeProjectID: String?
        var presentationPlatform: PresentationPlatform? = nil
    }

    enum Value: Codable, Equatable {
        case bool(Bool)
        case integer(Int)
        case number(Double)
        case text(String)
        case array([Value])
        case object([String: Value])
        case null
    }

    struct Snapshot: Codable, Equatable {
        let projectID: String
        let revision: UInt64
        let fields: [String: Value]
    }

    struct SnapshotDelta: Codable, Equatable {
        let projectID: String
        let baseRevision: UInt64
        let revision: UInt64
        let changed: [String: Value]
        let removed: [String]
    }

    struct Command: Codable, Equatable {
        let id: UUID
        let projectID: String
        let action: String
        let arguments: [String: Value]
    }

    struct CommandResult: Codable, Equatable {
        let id: UUID
        let accepted: Bool
        let error: String?
    }

    enum CriticalAction: UInt8, Codable {
        case startRecording = 1, stopRecording = 2, startPlaying = 3, stopPlaying = 4
        var command: String {
            switch self {
            case .startRecording: return "record.start"
            case .stopRecording: return "record.stop"
            case .startPlaying: return "play.start"
            case .stopPlaying: return "play.stop"
            }
        }
    }

    enum Payload: Codable, Equatable {
        case hello(Device)
        case catalog(Device)
        case openProject(Command)
        case command(Command)
        case result(CommandResult)
        case snapshot(Snapshot)
        case snapshotDelta(SnapshotDelta)
        case requestSnapshot(String)
    }

    struct Envelope: Codable, Equatable {
        var version: Int = RemoteProtocol.version
        let payload: Payload
    }

    enum WireError: Error {
        case invalidLength
        case unsupportedVersion
    }

    // Length-prefixed JSON; TCP reads may split or combine messages.
    static func encode(_ envelope: Envelope) throws -> Data {
        let payload: Data
        if case .command(let command) = envelope.payload,
           command.arguments.isEmpty,
           let action = [CriticalAction.startRecording, .stopRecording, .startPlaying, .stopPlaying].first(where: { $0.command == command.action }) {
            // Binary fast path: marker, version, action, UUID, UTF-8 project ID.
            var uuid = command.id.uuid
            var bytes = Data([0xFF, UInt8(version), action.rawValue])
            withUnsafeBytes(of: &uuid) { bytes.append(contentsOf: $0) }
            bytes.append(contentsOf: command.projectID.utf8)
            payload = bytes
        } else {
            payload = try JSONEncoder().encode(envelope)
        }
        guard !payload.isEmpty, payload.count <= maximumMessageBytes else {
            throw WireError.invalidLength
        }
        let count = UInt32(payload.count)
        var frame = Data([UInt8(count >> 24), UInt8((count >> 16) & 255),
                          UInt8((count >> 8) & 255), UInt8(count & 255)])
        frame.append(payload)
        return frame
    }

    struct Decoder {
        private var buffer = Data()

        mutating func append(_ bytes: Data) throws -> [Envelope] {
            buffer.append(bytes)
            var messages: [Envelope] = []
            while buffer.count >= 4 {
                let length = buffer.prefix(4).reduce(0) { ($0 << 8) | Int($1) }
                guard length > 0, length <= RemoteProtocol.maximumMessageBytes else {
                    throw WireError.invalidLength
                }
                guard buffer.count >= length + 4 else { break }
                let payload = Data(buffer.dropFirst(4).prefix(length))
                let message: Envelope
                if payload.first == 0xFF {
                    let bytes = Array(payload)
                    guard bytes.count >= 20, Int(bytes[1]) == RemoteProtocol.version,
                          let action = CriticalAction(rawValue: bytes[2]),
                          let project = String(bytes: bytes.dropFirst(19), encoding: .utf8),
                          !project.isEmpty else {
                        throw WireError.invalidLength
                    }
                    let id = UUID(uuid: (bytes[3], bytes[4], bytes[5], bytes[6], bytes[7], bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15], bytes[16], bytes[17], bytes[18]))
                    message = Envelope(payload: .command(.init(id: id, projectID: project, action: action.command, arguments: [:])))
                } else {
                    message = try JSONDecoder().decode(Envelope.self, from: payload)
                }
                guard message.version == RemoteProtocol.version else {
                    throw WireError.unsupportedVersion
                }
                messages.append(message)
                buffer = Data(buffer.dropFirst(length + 4))
            }
            return messages
        }
    }
}
