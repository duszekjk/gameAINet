import Foundation

struct RecordingProject: Codable, Identifiable {
    var id: String
    var name: String
    var configuration: RecorderConfiguration
    var destinationPath: String
    var lastUsed: Date
}

@MainActor
final class ProjectStore: ObservableObject {
    @Published private(set) var projects: [RecordingProject] = []
    private let key = "GameAINet.recordingProjects.v1"

    init() {
        guard let data = UserDefaults.standard.data(forKey: key),
              let saved = try? JSONDecoder().decode([RecordingProject].self, from: data) else { return }
        projects = saved.sorted { $0.lastUsed > $1.lastUsed }
    }

    func project(id: String) -> RecordingProject? {
        projects.first { $0.id == id }
    }

    func save(id: String, name: String, configuration: RecorderConfiguration, destination: URL) {
        let project = RecordingProject(id: id, name: name, configuration: configuration,
                                       destinationPath: destination.path, lastUsed: Date())
        projects.removeAll { $0.id == id }
        projects.insert(project, at: 0)
        if let data = try? JSONEncoder().encode(projects) {
            UserDefaults.standard.set(data, forKey: key)
        }
    }
}
