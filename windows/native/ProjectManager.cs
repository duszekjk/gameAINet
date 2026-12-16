using System.Text.Json;
using System.Text.Json.Nodes;

namespace GameAINet.Native;

public sealed record GameProject(string Name, string Root)
{
    public string Recordings => Path.Combine(Root, "recordings");
    public string Checkpoints => Path.Combine(Root, "checkpoints");
    public string Output(string approach) => approach == "advanced"
        ? Path.Combine(Checkpoints, "advanced")
        : Checkpoints;
    public string Checkpoint(string approach, string name) =>
        Path.Combine(Checkpoints, approach, name);
}

public sealed class ProjectManager
{
    private readonly string _recentsFile = Path.Combine(
        Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
        "GameAINet", "native-windows-recent.json");
    public List<GameProject> Projects { get; } = new();
    public GameProject? Active { get; private set; }

    public ProjectManager()
    {
        try
        {
            foreach (string root in JsonSerializer.Deserialize<List<string>>(
                File.ReadAllText(_recentsFile)) ?? new())
                if (Directory.Exists(root)) {
                    try { Open(root, false); }
                    catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or ArgumentException or InvalidOperationException) { }
                }
            Active = Projects.FirstOrDefault();
        }
        catch (IOException) { }
        catch (JsonException) { }
        catch (UnauthorizedAccessException) { }
    }

    private void Save()
    {
        Directory.CreateDirectory(Path.GetDirectoryName(_recentsFile)!);
        File.WriteAllText(_recentsFile, JsonSerializer.Serialize(Projects.Select(p => p.Root)));
    }

    public GameProject Create(string parent, string name)
    {
        name = name.Trim();
        if (string.IsNullOrEmpty(name) || name is "." or ".." ||
            name.IndexOfAny(Path.GetInvalidFileNameChars()) >= 0)
            throw new ArgumentException("Enter a valid project name");
        string root = Path.Combine(parent, name);
        if (Directory.Exists(root)) throw new IOException("Project directory already exists");
        Directory.CreateDirectory(Path.Combine(root, "recordings"));
        foreach (string mode in new[] { "advanced", "simple", "mlp" })
            Directory.CreateDirectory(Path.Combine(root, "checkpoints", mode));
        File.WriteAllText(Path.Combine(root, "project.json"),
            JsonSerializer.Serialize(new {
                name,
                configuration = new {
                    area = "Entire display",
                    centerFraction = 0.5,
                    centerAspectRatio = "16:9",
                    centerCustomWidth = 16.0,
                    centerCustomHeight = 9.0,
                    outputSize = "Half resolution",
                    resolutionPreset = "960×540",
                    framesPerSecond = 5.0,
                    parallelRecordingStreams = 1,
                    imageEncoding = "JPEG",
                    jpegQuality = 0.85,
                    captureKeyboard = true,
                    captureMouseMovement = true,
                    captureMouseButtons = true,
                    captureScroll = true,
                    captureGameAudio = false
                }
            }));
        return Open(root);
    }

    public GameProject Open(string root, bool select = true)
    {
        root = Path.GetFullPath(root);
        if (!Directory.Exists(Path.Combine(root, "recordings")) ||
            !Directory.Exists(Path.Combine(root, "checkpoints")))
            throw new IOException("Project must contain recordings/ and checkpoints/");
        string name = Path.GetFileName(root);
        string manifest = Path.Combine(root, "project.json");
        if (File.Exists(manifest))
        {
            try { name = JsonNode.Parse(File.ReadAllText(manifest))?["name"]?.ToString() ?? name; }
            catch (JsonException) { }
        }
        var result = new GameProject(name, root);
        Projects.RemoveAll(p => string.Equals(p.Root, root, StringComparison.OrdinalIgnoreCase));
        Projects.Insert(0, result);
        if (select) Active = result;
        if (select) Save();
        return result;
    }

    public void Select(GameProject project)
    {
        if (!Projects.Any(p => string.Equals(p.Root, project.Root, StringComparison.OrdinalIgnoreCase)))
            throw new ArgumentException("Project is not open");
        Active = project;
        Save();
    }

    public void Rename(GameProject project, string name)
    {
        name = name.Trim();
        if (name.Length == 0) throw new ArgumentException("Project name is empty");
        string path = Path.Combine(project.Root, "project.json");
        var data = File.Exists(path) ? JsonNode.Parse(File.ReadAllText(path)) as JsonObject : new JsonObject();
        data ??= new JsonObject();
        data["name"] = name;
        File.WriteAllText(path, data.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
        Open(project.Root);
    }

    public void RemoveFromRecent(GameProject project)
    {
        Projects.RemoveAll(p => string.Equals(p.Root, project.Root, StringComparison.OrdinalIgnoreCase));
        if (Active?.Root == project.Root) Active = Projects.FirstOrDefault();
        Save();
    }
}