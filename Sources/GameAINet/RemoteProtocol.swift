import Foundation

// Transport-independent wire types. No image payloads or local credentials.
enum RemoteProtocol {
    static let version = 1
    static let serviceType = "_gameainet._tcp"
    static let maximumMessageBytes = 8 * 1024 * 1024

    struct Project: Codable, Equatable, Identifiable {
        let id: String
        let name: String
    }

    struct Device: Codable, Equatable, Identifiable {
        let id: UUID
        let name: String
        let username: String
        let projects: [Project]
        let activeProjectID: String?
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

    enum Payload: Codable, Equatable {
        case hello(Device)
        case catalog(Device)
        case openProject(Command)
        case command(Command)
        case result(CommandResult)
        case snapshot(Snapshot)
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
        let payload = try JSONEncoder().encode(envelope)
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
                let message = try JSONDecoder().decode(Envelope.self, from: Data(buffer.dropFirst(4).prefix(length)))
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
