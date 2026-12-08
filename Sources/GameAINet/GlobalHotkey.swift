import Carbon
import Foundation

/// System-wide recording toggle: Control + Option + Command + F12.
/// Carbon registers this shortcut with the system so it works when games have focus.
final class GlobalHotkey {
    private var hotkeyRef: EventHotKeyRef?
    private var handlerRef: EventHandlerRef?
    private let action: () -> Void
    private static let signature: OSType = 0x4741494E // "GAIN"
    private static let identifier: UInt32 = 1

    init(action: @escaping () -> Void) {
        self.action = action
    }

    func start() throws {
        guard hotkeyRef == nil else { return }
        var eventType = EventTypeSpec(eventClass: OSType(kEventClassKeyboard),
                                      eventKind: UInt32(kEventHotKeyPressed))
        let status = InstallEventHandler(
            GetApplicationEventTarget(),
            { _, event, userData in
                guard let userData, let event else { return noErr }
                var identifier = EventHotKeyID()
                let result = GetEventParameter(event, EventParamName(kEventParamDirectObject),
                                               EventParamType(typeEventHotKeyID), nil,
                                               MemoryLayout<EventHotKeyID>.size, nil, &identifier)
                guard result == noErr,
                      identifier.signature == GlobalHotkey.signature,
                      identifier.id == GlobalHotkey.identifier else {
                    return eventNotHandledErr
                }
                let hotkey = Unmanaged<GlobalHotkey>.fromOpaque(userData).takeUnretainedValue()
                hotkey.action()
                return noErr
            },
            1, &eventType, Unmanaged.passUnretained(self).toOpaque(), &handlerRef
        )
        guard status == noErr else {
            throw HotkeyError.registration(status)
        }
        let id = EventHotKeyID(signature: Self.signature, id: Self.identifier)
        let registration = RegisterEventHotKey(
            111, UInt32(controlKey | optionKey | cmdKey), id,
            GetApplicationEventTarget(), 0, &hotkeyRef
        )
        guard registration == noErr else {
            if let handlerRef { RemoveEventHandler(handlerRef) }
            handlerRef = nil
            throw HotkeyError.registration(registration)
        }
    }

    func stop() {
        if let hotkeyRef { UnregisterEventHotKey(hotkeyRef) }
        if let handlerRef { RemoveEventHandler(handlerRef) }
        hotkeyRef = nil
        handlerRef = nil
    }

    deinit { stop() }
}

private enum HotkeyError: LocalizedError {
    case registration(OSStatus)
    var errorDescription: String? {
        switch self {
        case .registration(let status):
            return "Could not register global shortcut (macOS status \(status)). It may already be assigned to another app."
        }
    }
}
