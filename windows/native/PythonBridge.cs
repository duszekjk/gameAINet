using System.Collections.Concurrent;
using System.Diagnostics;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace GameAINet.Native;

public sealed class PythonBridge : IDisposable
{
    private readonly Process _process;
    private readonly ConcurrentDictionary<long, TaskCompletionSource<JsonObject>> _pending = new();
    private readonly SemaphoreSlim _inputLock = new(1, 1);
    private long _nextId;
    private bool _disposed;

    public event Action<JsonObject>? EventReceived;
    public string RepositoryRoot { get; }

    public PythonBridge()
    {
        RepositoryRoot = FindRepositoryRoot();
        string? configured = Environment.GetEnvironmentVariable("GAMEAINET_PYTHON");
        string venv = Path.Combine(RepositoryRoot, ".venv", "Scripts", "python.exe");
        string python = !string.IsNullOrWhiteSpace(configured) ? configured :
                        File.Exists(venv) ? venv : "python";
        _process = new Process
        {
            StartInfo = new ProcessStartInfo
            {
                FileName = python,
                WorkingDirectory = RepositoryRoot,
                RedirectStandardInput = true,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                UseShellExecute = false,
                CreateNoWindow = true,
            },
            EnableRaisingEvents = true
        };
        _process.StartInfo.ArgumentList.Add("-u");
        _process.StartInfo.ArgumentList.Add(Path.Combine(RepositoryRoot, "windows", "native_bridge.py"));
        _process.Exited += (_, _) => FailPending("Python bridge exited unexpectedly");
        App.Log("Starting Python bridge: " + python);
        _process.Start();
        _ = Task.Run(ReadOutputAsync);
        _ = Task.Run(ReadErrorsAsync);
    }

    private static string FindRepositoryRoot()
    {
        var current = new DirectoryInfo(AppContext.BaseDirectory);
        while (current is not null)
        {
            if (File.Exists(Path.Combine(current.FullName, "windows", "native_bridge.py"))
                && File.Exists(Path.Combine(current.FullName, "training", "train.py")))
                return current.FullName;
            current = current.Parent;
        }
        throw new DirectoryNotFoundException(
            "Launch from a gameAINet source checkout containing windows/native_bridge.py and training/train.py.");
    }

    public async Task<JsonObject> RequestAsync(string command, object? arguments = null)
    {
        if (_disposed) throw new ObjectDisposedException(nameof(PythonBridge));
        long id = Interlocked.Increment(ref _nextId);
        var completion = new TaskCompletionSource<JsonObject>(TaskCreationOptions.RunContinuationsAsynchronously);
        if (!_pending.TryAdd(id, completion)) throw new InvalidOperationException("Request ID collision");
        App.Log("Python request: " + command + " #" + id);
        var payload = JsonSerializer.Serialize(new { id, command, args = arguments ?? new { } });
        await _inputLock.WaitAsync();
        try
        {
            await _process.StandardInput.WriteLineAsync(payload);
            await _process.StandardInput.FlushAsync();
        }
        catch
        {
            _pending.TryRemove(id, out _);
            throw;
        }
        finally { _inputLock.Release(); }
        return await completion.Task.WaitAsync(TimeSpan.FromSeconds(command is "speed_test" or "speed_sessions" or "equalize_plan" ? 120 : 30));
    }

    private async Task ReadOutputAsync()
    {
        try
        {
            while (await _process.StandardOutput.ReadLineAsync() is { } line)
            {
                try
                {
                    App.Log("Python stdout: " + line);
                    if (JsonNode.Parse(line) is not JsonObject node) continue;
                    if (node["type"]?.ToString() == "response")
                    {
                        if (long.TryParse(node["id"]?.ToString(), out long id) &&
                            _pending.TryRemove(id, out var pending))
                        {
                            if (node["ok"]?.ToString() == "true")
                                pending.TrySetResult(node["data"] as JsonObject ?? new JsonObject());
                            else
                                pending.TrySetException(new InvalidOperationException(
                                    node["error"]?.ToString() ?? "Python command failed"));
                        }
                    }
                    else if (node["type"]?.ToString() == "event")
                        EventReceived?.Invoke(node);
                }
                catch (JsonException)
                {
                    EventReceived?.Invoke(new JsonObject {
                        ["topic"] = "bridge", ["status"] = "Invalid JSON from worker: " + line
                    });
                }
            }
        }
        catch (Exception ex) { FailPending(ex.Message); }
        FailPending("Python bridge disconnected");
    }

    private async Task ReadErrorsAsync()
    {
        try
        {
            while (await _process.StandardError.ReadLineAsync() is { } line)
            { App.Log("Python stderr: " + line); // Stderr includes library diagnostics; request failures are reported through structured responses.
            }
        }
        catch (Exception) { }
    }

    private void FailPending(string reason)
    {
        App.Log("Python bridge: " + reason);
        foreach (var pair in _pending)
            if (_pending.TryRemove(pair.Key, out var pending))
                pending.TrySetException(new IOException(reason));
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        try
        {
            // EOF tells Python to stop the controller and release all injected keys.
            _process.StandardInput.Close();
            if (!_process.WaitForExit(4000)) _process.Kill(entireProcessTree: true);
        }
        catch (InvalidOperationException) { }
        catch (IOException) { }
        finally
        {
            _process.Dispose();
            _inputLock.Dispose();
        }
    }
}