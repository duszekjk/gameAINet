#if os(iOS)
import Foundation
import CoreMotion
import CoreLocation

/// Foreground-only sensor capture. All CSV timestamps share the camera session's
/// monotonic time origin; unavailable values are omitted rather than zero-filled.
@MainActor
final class MobileSensorRecorder: NSObject, CLLocationManagerDelegate {
    private let motion = CMMotionManager()
    private let altitude = CMAltimeter()
    private let location = CLLocationManager()
    private var log: EventLog?
    private var metrics: RecordingMetrics?
    private var settings = MobileSensorConfiguration()
    private var generation = UUID()
    private var startedAt: TimeInterval = 0

    override init() {
        super.init()
        location.delegate = self
        location.desiredAccuracy = kCLLocationAccuracyBest
        location.distanceFilter = kCLDistanceFilterNone
    }

    var availability: [String: Bool] {
        ["accelerometer": motion.isAccelerometerAvailable,
         "gyroscope": motion.isGyroAvailable,
         "deviceMotion": motion.isDeviceMotionAvailable,
         "location": CLLocationManager.locationServicesEnabled(),
         "speed": CLLocationManager.locationServicesEnabled(),
         "compass": CLLocationManager.headingAvailable(),
         "barometer": CMAltimeter.isRelativeAltitudeAvailable()]
    }

    func start(directory: URL, startedAt: TimeInterval,
               settings: MobileSensorConfiguration, metrics: RecordingMetrics) throws {
        stop()
        self.settings = settings
        self.metrics = metrics
        self.startedAt = startedAt
        let token = generation
        log = try EventLog(url: directory.appendingPathComponent("sensors.csv"),
                           startedAt: startedAt,
                           columns: ["t", "type", "x", "y", "z", "w", "latitude", "longitude",
                                     "altitude_m", "horizontal_accuracy_m", "vertical_accuracy_m",
                                     "speed_mps", "speed_accuracy_mps", "magnetic_heading_deg",
                                     "true_heading_deg", "heading_accuracy_deg", "pressure_kpa",
                                     "relative_altitude_m"])
        let interval = 1 / min(100, max(1, settings.sampleRateHz.isFinite ? settings.sampleRateHz : 20))
        motion.accelerometerUpdateInterval = interval
        motion.gyroUpdateInterval = interval
        motion.deviceMotionUpdateInterval = interval
        if settings.accelerometer && motion.isAccelerometerAvailable {
            motion.startAccelerometerUpdates(to: .main) { [weak self] sample, _ in
                guard let sample else { return }
                let a = sample.acceleration
                Task { @MainActor in
                    guard let self, self.generation == token else { return }
                    self.vector("accelerometer_g", a.x, a.y, a.z, at: sample.timestamp)
                }
            }
        }
        if settings.gyroscope && motion.isGyroAvailable {
            motion.startGyroUpdates(to: .main) { [weak self] sample, _ in
                guard let sample else { return }
                let a = sample.rotationRate
                Task { @MainActor in
                    guard let self, self.generation == token else { return }
                    self.vector("gyroscope_rad_s", a.x, a.y, a.z, at: sample.timestamp)
                }
            }
        }
        if settings.deviceMotion && motion.isDeviceMotionAvailable {
            motion.startDeviceMotionUpdates(to: .main) { [weak self] sample, _ in
                guard let sample else { return }
                Task { @MainActor in
                    guard let self, self.generation == token else { return }
                    let a = sample.attitude
                    self.vector("attitude_rad", a.roll, a.pitch, a.yaw, at: sample.timestamp)
                    let g = sample.gravity
                    self.vector("gravity_g", g.x, g.y, g.z, at: sample.timestamp)
                    let u = sample.userAcceleration
                    self.vector("user_acceleration_g", u.x, u.y, u.z, at: sample.timestamp)
                }
            }
        }
        if settings.barometer && CMAltimeter.isRelativeAltitudeAvailable() {
            altitude.startRelativeAltitudeUpdates(to: .main) { [weak self] sample, _ in
                guard let sample else { return }
                Task { @MainActor in
                    guard let self, self.generation == token else { return }
                    self.append("barometer", ["pressure_kpa": .number(sample.pressure.doubleValue),
                                              "relative_altitude_m": .number(sample.relativeAltitude.doubleValue)],
                                at: sample.timestamp)
                }
            }
        }
        if settings.location || settings.speed || settings.compass {
            location.requestWhenInUseAuthorization()
            updateLocationServices()
        }
    }

    private func vector(_ type: String, _ x: Double, _ y: Double, _ z: Double, at time: TimeInterval) {
        append(type, ["x": .number(x), "y": .number(y), "z": .number(z)], at: time)
    }

    private func append(_ type: String, _ values: [String: JSONValue], at time: TimeInterval) {
        guard let log, time >= startedAt else { return }
        var row = values
        row["type"] = .string(type)
        log.append(row, at: time)
        metrics?.recordInput("sensor")
    }

    private func monotonic(_ date: Date) -> TimeInterval {
        ProcessInfo.processInfo.systemUptime + date.timeIntervalSinceNow
    }

    private func updateLocationServices() {
        guard log != nil else { return }
        guard location.authorizationStatus == .authorizedWhenInUse ||
              location.authorizationStatus == .authorizedAlways else { return }
        if settings.location || settings.speed { location.startUpdatingLocation() }
        if settings.compass && CLLocationManager.headingAvailable() { location.startUpdatingHeading() }
    }

    func locationManagerDidChangeAuthorization(_ manager: CLLocationManager) {
        updateLocationServices()
    }

    func locationManager(_ manager: CLLocationManager, didUpdateLocations locations: [CLLocation]) {
        for sample in locations {
            var values: [String: JSONValue] = [:]
            if settings.location && sample.horizontalAccuracy >= 0 {
                values["latitude"] = .number(sample.coordinate.latitude)
                values["longitude"] = .number(sample.coordinate.longitude)
                values["horizontal_accuracy_m"] = .number(sample.horizontalAccuracy)
                if sample.verticalAccuracy >= 0 {
                    values["altitude_m"] = .number(sample.altitude)
                    values["vertical_accuracy_m"] = .number(sample.verticalAccuracy)
                }
            }
            if settings.speed && sample.speed >= 0 {
                values["speed_mps"] = .number(sample.speed)
                if sample.speedAccuracy >= 0 { values["speed_accuracy_mps"] = .number(sample.speedAccuracy) }
            }
            if !values.isEmpty { append("gps", values, at: monotonic(sample.timestamp)) }
        }
    }

    func locationManager(_ manager: CLLocationManager, didUpdateHeading heading: CLHeading) {
        guard settings.compass, heading.headingAccuracy >= 0 else { return }
        var values: [String: JSONValue] = ["magnetic_heading_deg": .number(heading.magneticHeading),
                                          "heading_accuracy_deg": .number(heading.headingAccuracy)]
        if heading.trueHeading >= 0 { values["true_heading_deg"] = .number(heading.trueHeading) }
        append("compass", values, at: monotonic(heading.timestamp))
    }

    func stop() {
        generation = UUID()
        motion.stopAccelerometerUpdates()
        motion.stopGyroUpdates()
        motion.stopDeviceMotionUpdates()
        altitude.stopRelativeAltitudeUpdates()
        location.stopUpdatingLocation()
        location.stopUpdatingHeading()
        log?.close()
        log = nil
        metrics = nil
    }
}
#endif
