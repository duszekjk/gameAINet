import Carbon
import Foundation

/// System-wide recording toggle: the § / ± key (physical keycode 10).
/// Carbon registers this shortcut with the system so it works when games have focus.
final class GlobalHotkey {
    private var hotkeyRef: EventHotKeyRef?
    private var handlerRef: EventHandlerRef?
    private let action: () -> Void
    private static let signature: OSType = 0x4741494E // "GAIN"
    private let identifier: UInt32
    private let keyCode: UInt32
    private let modifiers: UInt32

    init(keyCode: UInt32 = 10, modifiers: UInt32 = 0, identifier: UInt32 = 1, action: @escaping () -> Void) {
        self.keyCode = keyCode
        self.modifiers = modifiers
        self.identifier = identifier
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
                      identifier.id == hotkey.identifier else {
                    return OSStatus(eventNotHandledErr)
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
        let id = EventHotKeyID(signature: Self.signature, id: identifier)
        let registration = RegisterEventHotKey(
            keyCode, modifiers, id,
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
