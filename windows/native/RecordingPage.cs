using System.Globalization;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;

namespace GameAINet.Native;

public sealed class RecordingPage : UserControl
{
    private readonly MainWindow _shell;
    private readonly TextBlock _destination = Ui.Text("No project selected");
    private readonly TextBlock _status = Ui.Text("Ready to record", 15, true);
    private readonly TextBlock _frames = Ui.Text("Frames: —");
    private readonly TextBlock _events = Ui.Text("Events: —");
    private readonly TextBlock _elapsed = Ui.Text("0 s", 24, true);
    private readonly TextBlock _bytes = Ui.Text("0 MB", 24, true);
    private readonly TextBlock _keys = Ui.Text("0", 24, true);
    private readonly TextBlock _moves = Ui.Text("0", 24, true);
    private readonly TextBlock _clicks = Ui.Text("0", 24, true);
    private readonly TextBlock _scrolls = Ui.Text("0", 24, true);
    private readonly TextBlock _actualFps = Ui.Text("0", 24, true);
    private readonly Canvas _frameHistory = new() { Height = 140 };
    private readonly Canvas _eventHistory = new() { Height = 140 };
    private readonly List<(double time, double frames, double events)> _history = new();
    private Button? _start;
    private Button? _stop;
    private bool _recording;
    private void SetRecording(bool active) {
        _recording = active;
        if (_start is not null) _start.IsEnabled = !active;
        if (_stop is not null) _stop.IsEnabled = active;
    }
    private static void DrawHistory(Canvas canvas, double[] values) {
        canvas.Children.Clear();
        if (values.Length < 2 || canvas.ActualWidth <= 0) return;
        var line = new Microsoft.UI.Xaml.Shapes.Polyline { Stroke = new Microsoft.UI.Xaml.Media.SolidColorBrush(global::Windows.UI.Color.FromArgb(255,45,140,220)), StrokeThickness = 2 };
        double max = Math.Max(1, values.Max());
        for (int i=0;i<values.Length;i++) line.Points.Add(new global::Windows.Foundation.Point(i * canvas.ActualWidth / (values.Length-1), canvas.Height - 8 - (canvas.Height-16)*values[i]/max));
        canvas.Children.Add(line);
    }
    private void UpdateCharts() {
        var rates = _history.Zip(_history.Skip(1), (a,b) => (frames: 60*(b.frames-a.frames)/Math.Max(.001,b.time-a.time), events: 60*(b.events-a.events)/Math.Max(.001,b.time-a.time))).ToArray();
        DrawHistory(_frameHistory, rates.Select(x=>x.frames).ToArray());
        DrawHistory(_eventHistory, rates.Select(x=>x.events).ToArray());
    }
    private readonly TextBlock _lastSession = Ui.Text("");
    private readonly TextBlock _datasetSummary = Ui.Text("No dataset");
    private readonly ListView _sessions = new() { MaxHeight = 260 };
    private readonly Image _sessionPreview = new() { Height = 220, Stretch = Microsoft.UI.Xaml.Media.Stretch.Uniform };
    private readonly TextBlock _sessionDetails = Ui.Text("");
    private sealed record SessionItem(string Folder, string Label) { public override string ToString() => Label; }
    private int _scanVersion;
    private readonly List<SessionItem> _sessionRows = new();
    private readonly StackPanel _distribution = Ui.Stack(4);
    private void DrawDistribution(IEnumerable<(string label, int count)> rows)
    {
        _distribution.Children.Clear();
        var values = rows.ToArray();
        int max = Math.Max(1, values.Select(x => x.count).DefaultIfEmpty(0).Max());
        foreach (var row in values.Take(30)) {
            _distribution.Children.Add(Ui.Text(row.label));
            _distribution.Children.Add(Ui.Text(row.count + " frames"));
        }
        if (values.Length > 30) _distribution.Children.Add(Ui.Text("Showing 30 longest sessions of " + values.Length));
    }
    private readonly Image _livePreview = new() { Height = 240, Stretch = Microsoft.UI.Xaml.Media.Stretch.Uniform };
    private readonly TextBlock _liveInfo = Ui.Text("Waiting for recorded frames");
    private readonly DispatcherTimer _previewTimer = new() { Interval = TimeSpan.FromSeconds(1) };
    private string? _liveRoot;
    private string? _lastPreviewFile;
    private bool _previewBusy;
    private async Task RefreshLivePreviewAsync()
    {
        if (_previewBusy || _liveRoot is not { } root) return;
        _previewBusy = true;
        try {
            string? file = await Task.Run(() => {
                var session = Directory.EnumerateDirectories(root, "session_*").OrderByDescending(x => x).FirstOrDefault();
                if (session is null) return null;
                string frames = Path.Combine(session, "frames");
                if (!Directory.Exists(frames)) return null;
                return Directory.EnumerateFiles(frames).Where(x => new[] { ".jpg", ".jpeg", ".png" }.Contains(Path.GetExtension(x).ToLowerInvariant())).OrderByDescending(x => x).FirstOrDefault();
            });
            if (root != _liveRoot || file is null || file == _lastPreviewFile) return;
            var bitmap = new Microsoft.UI.Xaml.Media.Imaging.BitmapImage();
            bitmap.DecodePixelWidth = 640;
            var storageFile = await global::Windows.Storage.StorageFile.GetFileFromPathAsync(file);
            using var stream = await storageFile.OpenAsync(global::Windows.Storage.FileAccessMode.Read);
            await bitmap.SetSourceAsync(stream);
            if (root != _liveRoot) return;
            _livePreview.Source = bitmap;
            _lastPreviewFile = file;
            _liveInfo.Text = Path.GetFileName(file);
        } catch (Exception ex) { _liveInfo.Text = "Preview: " + ex.Message; }
        finally { _previewBusy = false; }
    }
    private async Task ScanSessionsAsync()
    {
        int version = ++_scanVersion;
        string? root = _shell.ActiveProject?.Recordings;
        _sessions.Items.Clear();
        _sessionRows.Clear();
        _distribution.Children.Clear();
        _sessionPreview.Source = null;
        _sessionDetails.Text = "";
        if (root is null) { _datasetSummary.Text = "No dataset"; return; }
        try {
            var rows = await Task.Run(() => Directory.EnumerateFiles(root, "frames.csv", SearchOption.AllDirectories)
                .Select(file => {
                    string folder = Path.GetDirectoryName(file)!;
                    int count = Math.Max(0, File.ReadLines(file).Count() - 1);
                    return (item: new SessionItem(folder, Path.GetRelativePath(root, folder) + " · " + count + " frames"), count);
                }).OrderByDescending(x => x.item.Folder).ToList());
            if (version != _scanVersion) return;
            foreach (var row in rows) { _sessionRows.Add(row.item); _sessions.Items.Add(row.item.Label); }
            DrawDistribution(rows.OrderByDescending(x => x.count).Select(x => (x.item.Label, x.count)));
            _datasetSummary.Text = rows.Count + " sessions · " + rows.Sum(x => (long)x.count) + " frames";
        } catch (Exception ex) { if (version == _scanVersion) _datasetSummary.Text = ex.Message; }
    }
    private void PreviewSession()
    {
        _sessionPreview.Source = null;
        if (_sessions.SelectedIndex < 0 || _sessions.SelectedIndex >= _sessionRows.Count) return;
        var item = _sessionRows[_sessions.SelectedIndex];
        _sessionDetails.Text = item.Folder;
        try {
            var images = Directory.EnumerateFiles(item.Folder, "*", SearchOption.AllDirectories)
                .Where(f => new[] { ".jpg", ".jpeg", ".png" }.Contains(Path.GetExtension(f).ToLowerInvariant()))
                .OrderBy(f => f).ToArray();
            if (images.Length > 0) _sessionPreview.Source = new Microsoft.UI.Xaml.Media.Imaging.BitmapImage(new Uri(images[images.Length / 2]));
        } catch (Exception ex) { _sessionDetails.Text = ex.Message; }
    }
    private readonly ComboBox _area = Ui.Choice(new[] {
        "Selected window", "Entire display", "Center of display" });
    private readonly ComboBox _display = Ui.Choice(new[] { "Display 1" });
    private readonly ComboBox _fps = Ui.Choice(new[] {
        "0.1", "0.5", "1", "2", "3", "4", "5", "10", "15", "24", "30", "60", "120" }, 6);
    private readonly ComboBox _resolution = Ui.Choice(new[] {
        "128 × 128", "224 × 224", "256 × 256", "384 × 384", "512 × 512", "640 × 640",
        "640 × 360", "854 × 480", "960 × 540", "1280 × 720", "1600 × 900",
        "1920 × 1080", "2560 × 1440", "3840 × 2160" }, 8);
    private readonly ComboBox _format = Ui.Choice(new[] { "JPEG", "PNG" });
    private readonly Slider _quality = new() {
        Minimum = 30, Maximum = 100, StepFrequency = 1, Value = 85, MinWidth = 220
    };
    private readonly ComboBox _mode = Ui.Choice(new[] { "Screenshots", "Screenshots + YOLO", "YOLO only" });
    private readonly TextBox _yolo = Ui.Entry("yolo11n.pt");
    private readonly Slider _confidence = new() { Minimum = .05, Maximum = .9, StepFrequency = .05, Value = .25 };
    private readonly CheckBox _keyboard = new() { Content = "Keyboard key down/up", IsChecked = true };
    private readonly CheckBox _movement = new() { Content = "Mouse movement", IsChecked = true };
    private readonly CheckBox _buttons = new() { Content = "Mouse buttons", IsChecked = true };
    private readonly CheckBox _scroll = new() { Content = "Scrolling", IsChecked = true };
    private readonly CheckBox _audio = new() { Content = "Game audio (Windows capture not implemented)", IsEnabled = false };
    private readonly ComboBox _ratio = Ui.Choice(new[] { "16:9", "16:10", "4:3", "5:4", "3:2", "1:1" });
    private readonly Slider _centerFraction = new() {
        Minimum = .1, Maximum = 1, StepFrequency = .05, Value = .5
    };
    private readonly TextBlock _cropDescription = Ui.Text("Center 50% of the maximum 16:9 region");
    private readonly TextBox _log = new() {
        IsReadOnly = true, AcceptsReturn = true, TextWrapping = TextWrapping.NoWrap,
        MinHeight = 150, MaxHeight = 230, FontFamily =
            new Microsoft.UI.Xaml.Media.FontFamily("Consolas")
    };

    public RecordingPage(MainWindow shell)
    {
        _shell = shell;
        var body = new WorkspaceMosaic();
        body.Margin = new Thickness(18);
        body.Children.Add(Ui.Text("Recording", 28, true));
        body.Children.Add(Ui.Text("Record synchronized gameplay screenshots and timestamped keyboard/mouse actions. Global shortcut: F8."));

        var toolbar = Ui.Stack(8);
        _start = Ui.Button("Start recording · F8", async (_, _) => await StartAsync());
        _stop = Ui.Button("Stop recording", async (_, _) => await StopAsync());
        toolbar.Children.Add(Ui.Row(_start, _stop, _status));
        SetRecording(false);
        toolbar.Children.Add(Ui.Row(_frames, _events));
        body.Children.Add(Ui.Card(toolbar));
        body.Children.Add(Ui.Section("Live recording preview", _liveInfo, _livePreview));
        body.Children.Add(Ui.Section("Elapsed", _elapsed));
        body.Children.Add(Ui.Section("Size", _bytes));
        body.Children.Add(Ui.Section("Keys", _keys));
        body.Children.Add(Ui.Section("Mouse moves", _moves));
        body.Children.Add(Ui.Section("Clicks", _clicks));
        body.Children.Add(Ui.Section("Scroll events", _scrolls));
        body.Children.Add(Ui.Section("Actual FPS", _actualFps));
        body.Children.Add(Ui.Section("Frames per minute", _frameHistory));
        body.Children.Add(Ui.Section("Input events per minute", _eventHistory));
        _frameHistory.SizeChanged += (_,_) => DispatcherQueue.TryEnqueue(UpdateCharts);
        _eventHistory.SizeChanged += (_,_) => DispatcherQueue.TryEnqueue(UpdateCharts);
        _previewTimer.Tick += async (_,_) => await RefreshLivePreviewAsync();
        Unloaded += (_,_) => _previewTimer.Stop();
        Loaded += (_,_) => { if (_liveRoot is not null) _previewTimer.Start(); };

        var capture = Ui.Stack();
        capture.Children.Add(Ui.Field("Output directory (active project)", _destination));
        capture.Children.Add(Ui.Row(Ui.Field("Capture area", _area), Ui.Field("Display source", _display)));
        capture.Children.Add(Ui.Text("Selected window uses the window shown in the workspace toolbar. Refresh the display list when monitors change."));
        _area.SelectionChanged += (_, _) => UpdateArea();
        capture.Children.Add(Ui.Button("Refresh displays", async (_, _) => await RefreshDisplaysAsync()));
        var crop = Ui.Stack(8);
        crop.Children.Add(Ui.Row(Ui.Field("Center crop aspect ratio", _ratio),
                                 Ui.Field("Crop fraction", _centerFraction)));
        crop.Children.Add(_cropDescription);
        _centerFraction.ValueChanged += (_, _) => UpdateCropText();
        _ratio.SelectionChanged += (_, _) => UpdateCropText();
        capture.Children.Add(crop);
        _crop = crop;
        body.Children.Add(Ui.Section("Capture source", capture));

        var screenshots = Ui.Stack();
        screenshots.Children.Add(Ui.Row(Ui.Field("Resolution", _resolution), Ui.Field("Frames per second", _fps)));
        screenshots.Children.Add(Ui.Row(Ui.Field("Encoding", _format), Ui.Field("JPEG quality", _quality)));
        screenshots.Children.Add(Ui.Text("Each recording becomes a session with frames.csv, events.csv, metadata.json and a frames/ folder."));
        body.Children.Add(Ui.Section("Screenshots", screenshots));

        body.Children.Add(Ui.Section("Timestamped events", new StackPanel { Spacing = 6, Children = { _keyboard, _movement, _buttons, _scroll, _audio, Ui.Text("Windows virtual-key codes differ from macOS keycodes. Retrain or remap before cross-platform playback.") } }));

        body.Children.Add(Ui.Section("Optional detection during recording",
            Ui.Row(Ui.Field("Recording mode", _mode), Ui.Field("YOLO weights", _yolo)),
            Ui.Field("Minimum YOLO confidence", _confidence)));

        body.Children.Add(Ui.Section("Speedometer OCR and dataset tools",
            Ui.Row(Ui.Button("Configure speedometers…", (_, _) => OpenSpeedometers()),
                   Ui.Button("Equalize dataset…", async (_, _) => await EqualizeAsync())),
            Ui.Text("Speedometer boxes and color selection are saved per recording. Dataset equalization splits long sessions, retaining originals in a backup folder.")));
        body.Children.Add(Ui.Section("Latest session", _lastSession,
            Ui.Text("Recordings are saved directly to the selected project's recordings folder.")));
        _sessions.SelectionChanged += (_,_) => PreviewSession();
        body.Children.Add(Ui.Section("Recorded dataset", _datasetSummary,
            Ui.Button("Refresh sessions", async (_,_) => await ScanSessionsAsync()),
            _sessions, _sessionDetails, _sessionPreview));
        body.Children.Add(Ui.Section("Session length distribution (frames)", _distribution));
        body.Children.Add(Ui.Section("Process output", _log));
        Content = new ScrollViewer {
            Content = body, HorizontalScrollBarVisibility = ScrollBarVisibility.Disabled
        };
        UpdateArea();
        foreach (var combo in new[] { _area,_display,_fps,_resolution,_format,_mode,_ratio }) combo.SelectionChanged += (_,_) => SaveSettings();
        foreach (var slider in new[] { _quality,_confidence,_centerFraction }) slider.ValueChanged += (_,_) => SaveSettings();
        foreach (var check in new[] { _keyboard,_movement,_buttons,_scroll }) { check.Checked += (_,_) => SaveSettings(); check.Unchecked += (_,_) => SaveSettings(); }
        _yolo.TextChanged += (_,_) => SaveSettings();
    }

    private string? _settingsRoot;
    private bool _loadingSettings;
    private string SettingsPath(string root) => Path.Combine(root, "windows-recording-settings.json");
    private void SaveSettings()
    {
        if (_loadingSettings || _settingsRoot is null) return;
        try {
            var data = new JsonObject {
                ["area"] = _area.SelectedIndex, ["display"] = _display.SelectedIndex,
                ["fps"] = _fps.SelectedIndex, ["resolution"] = _resolution.SelectedIndex,
                ["format"] = _format.SelectedIndex, ["quality"] = _quality.Value,
                ["mode"] = _mode.SelectedIndex, ["weights"] = _yolo.Text,
                ["confidence"] = _confidence.Value, ["keyboard"] = _keyboard.IsChecked == true,
                ["movement"] = _movement.IsChecked == true, ["buttons"] = _buttons.IsChecked == true,
                ["scroll"] = _scroll.IsChecked == true, ["ratio"] = _ratio.SelectedIndex,
                ["fraction"] = _centerFraction.Value
            };
            string file = SettingsPath(_settingsRoot);
            File.WriteAllText(file + ".tmp", data.ToJsonString());
            File.Move(file + ".tmp", file, true);
        } catch (Exception ex) { _shell.Report("Cannot save recording settings: " + ex.Message); }
    }
    private void LoadSettings(string? root)
    {
        if (root == _settingsRoot) return;
        SaveSettings();
        _settingsRoot = root;
        _loadingSettings = true;
        try {
            var d = root is not null && File.Exists(SettingsPath(root))
                ? JsonNode.Parse(File.ReadAllText(SettingsPath(root))) as JsonObject : null;
            foreach (var (combo, key, fallback) in new[] {
                (_area,"area",0), (_display,"display",0), (_fps,"fps",6),
                (_resolution,"resolution",8), (_format,"format",0), (_mode,"mode",0), (_ratio,"ratio",0)
            }) combo.SelectedIndex = Math.Clamp(Ui.Integer(d?[key], fallback), 0, Math.Max(0, combo.Items.Count-1));
            _quality.Value = Ui.Number(d?["quality"],85);
            _confidence.Value = Ui.Number(d?["confidence"],.25);
            _centerFraction.Value = Ui.Number(d?["fraction"],.5);
            _yolo.Text = Ui.Value(d?["weights"],"yolo11n.pt");
            _keyboard.IsChecked = d?["keyboard"]?.GetValue<bool>() ?? true;
            _movement.IsChecked = d?["movement"]?.GetValue<bool>() ?? true;
            _buttons.IsChecked = d?["buttons"]?.GetValue<bool>() ?? true;
            _scroll.IsChecked = d?["scroll"]?.GetValue<bool>() ?? true;
        } catch (Exception ex) { _shell.Report("Cannot load recording settings: " + ex.Message); }
        finally { _loadingSettings = false; }
    }
    private readonly StackPanel _crop;
    private SpeedometerWizard? _wizard;

    private void OpenSpeedometers()
    {
        if (_shell.ActiveProject is null)
        {
            _shell.Report("Select a project first", InfoBarSeverity.Warning);
            return;
        }
        _wizard = new SpeedometerWizard(_shell);
        _wizard.Activate();
    }

    private async Task EqualizeAsync()
    {
        if (_shell.ActiveProject is not { } project) return;
        try
        {
            var plan = await _shell.SendAsync("equalize_plan", new { dataset = project.Recordings });
            int originals = Ui.Integer(plan["original_sessions"]);
            int splits = Ui.Integer(plan["split_sessions"]);
            if (originals == 0)
            {
                _shell.Report("The recording sessions are already balanced.");
                return;
            }
            var dialog = new ContentDialog {
                Title = "Equalize dataset",
                Content = "Split " + originals + " long recordings into " + splits +
                    " sessions? Original folders will be backed up beside the dataset. Stop training before continuing.",
                PrimaryButtonText = "Equalize", CloseButtonText = "Cancel", XamlRoot = XamlRoot
            };
            if (await dialog.ShowAsync() == ContentDialogResult.Primary)
            {
                await _shell.SendAsync("equalize_run", new { dataset = project.Recordings });
                _status.Text = "Equalizing sessions...";
            }
        }
        catch (Exception ex) { _shell.Report(ex.Message, InfoBarSeverity.Error); }
    }

    private void UpdateArea()
    {
        _display.IsEnabled = _area.SelectedIndex != 0;
        if (_crop is not null)
            _crop.Visibility = _area.SelectedIndex == 2 ? Visibility.Visible : Visibility.Collapsed;
    }

    private void UpdateCropText() =>
        _cropDescription.Text = "Center " + Math.Round(_centerFraction.Value * 100) +
                                "% of the maximum " + Ui.Chosen(_ratio) + " region";

    public void RefreshProject()
    {
        var project = _shell.ActiveProject;
        LoadSettings(project?.Root);
        _datasetSummary.Text = project is null ? "No dataset" : "Select Refresh sessions to inspect recordings";
        _destination.Text = project?.Recordings ?? "Create or open a project first";
        _lastSession.Text = "—";
        try
        {
            if (project?.Recordings is { } path && Directory.Exists(path))
                _lastSession.Text = Directory.GetDirectories(path, "session_*")
                    .OrderByDescending(name => name).Select(Path.GetFileName).FirstOrDefault() ?? "No sessions yet";
        }
        catch (IOException) { }
    }

    private async Task RefreshDisplaysAsync()
    {
        try
        {
            var result = await _shell.SendAsync("list_displays");
            _display.Items.Clear();
            if (result["displays"] is JsonArray displays)
                foreach (var display in displays.OfType<JsonObject>())
                    _display.Items.Add("Display " + Ui.Value(display["id"]) + " (" +
                        Ui.Value(display["width"]) + " × " + Ui.Value(display["height"]) + ")");
            if (_display.Items.Count > 0) _display.SelectedIndex = 0;
        }
        catch (Exception ex) { _shell.Report(ex.Message, InfoBarSeverity.Error); }
    }

    private async Task StartAsync()
    {
        if (_recording) return;
        if (_shell.ActiveProject is not { } project)
        {
            _shell.Report("Create or open a project first", InfoBarSeverity.Warning);
            return;
        }
        if (_area.SelectedIndex == 0 && _shell.SelectedWindow is null)
        {
            _shell.Report("Select a game window in the workspace toolbar", InfoBarSeverity.Warning);
            return;
        }
        var dims = Ui.Chosen(_resolution).Split('×');
        try
        {
            SetRecording(true);
            _history.Clear(); _log.Text = ""; UpdateCharts();
            await _shell.SendAsync("record_start", new {
                output = project.Recordings,
                area = _area.SelectedIndex switch { 0 => "window", 2 => "center", _ => "display" },
                hwnd = _shell.SelectedWindow?.Hwnd ?? 0,
                display = _display.SelectedIndex + 1,
                fps = double.Parse(Ui.Chosen(_fps), CultureInfo.InvariantCulture),
                width = int.Parse(dims[0].Trim(), CultureInfo.InvariantCulture),
                height = int.Parse(dims[1].Trim(), CultureInfo.InvariantCulture),
                format = Ui.Chosen(_format).ToLowerInvariant(),
                quality = (int)Math.Round(_quality.Value),
                mode = _mode.SelectedIndex switch { 1 => "both", 2 => "yolo", _ => "screenshots" },
                weights = _yolo.Text,
                confidence = _confidence.Value,
                keyboard = _keyboard.IsChecked == true,
                mouse_movement = _movement.IsChecked == true,
                mouse_buttons = _buttons.IsChecked == true,
                scroll = _scroll.IsChecked == true,
                center_fraction = _centerFraction.Value,
                center_ratio = Ui.Chosen(_ratio)
            });
            _liveRoot = project.Recordings;
            _lastPreviewFile = null;

        }
        catch (Exception ex) { SetRecording(false); _shell.Report(ex.Message, InfoBarSeverity.Error); }
    }

    private async Task StopAsync()
    {
        try { await _shell.SendAsync("record_stop"); }
        catch (Exception ex) { _shell.Report(ex.Message, InfoBarSeverity.Error); }
    }

    public void Receive(JsonObject eventObject)
    {
        if (eventObject["status"] is { } status) _status.Text = status.ToString();
        string stage = Ui.Value(eventObject["stage"], "");
        if (stage == "request_start") { _ = StartAsync(); return; }
        if (stage == "starting") { _frames.Text = "Frames: 0"; _events.Text = "Events: 0"; }
        if (stage == "recording") { _liveRoot = _shell.ActiveProject?.Recordings; _lastPreviewFile = null; _previewTimer.Start(); }
        if (stage == "exited" || stage == "error") { SetRecording(false); _previewTimer.Stop(); _liveRoot = null; if (stage == "error" || Ui.Integer(eventObject["exit_code"]) != 0) _shell.Report(_status.Text + "\n" + _log.Text, InfoBarSeverity.Error); }
        if (Ui.Value(eventObject["kind"], "") == "recording_stats" && eventObject["data"] is JsonObject stats) {
            double elapsed = Ui.Number(stats["elapsed"]), frames = Ui.Number(stats["frames"]), events = Ui.Number(stats["events"]);
            _frames.Text = $"Frames: {frames:0}"; _events.Text = $"Events: {events:0}";
            _elapsed.Text = $"{elapsed:F0} s"; _bytes.Text = $"{Ui.Number(stats["bytes"])/1048576:F1} MiB";
            var eventCounts = stats["counts"] as JsonObject;
            _keys.Text = (Ui.Number(eventCounts?["key_down"]) + Ui.Number(eventCounts?["key_up"])).ToString("F0");
            _moves.Text = Ui.Number(eventCounts?["mouse_move"]).ToString("F0");
            _clicks.Text = Ui.Number(eventCounts?["mouse_down"]).ToString("F0");
            _scrolls.Text = Ui.Number(eventCounts?["scroll"]).ToString("F0");
            _actualFps.Text = (frames/Math.Max(.001,elapsed)).ToString("F1");
            _history.Add((elapsed,frames,events)); if (_history.Count > 120) _history.RemoveAt(0); UpdateCharts();
        }
        if (eventObject["line"] is not { } raw) return;
        string line = raw.ToString();
        _log.Text = (_log.Text + line + Environment.NewLine);
        if (_log.Text.Length > 24000) _log.Text = _log.Text[^20000..];
        var counts = Regex.Match(line, @"Frames:\s*(\d+)\s*\|\s*Events:\s*(\d+)");
        if (counts.Success)
        {
            if (int.TryParse(counts.Groups[1].Value, out int captured) && captured > 0) {
                _status.Text = "Recording";
                if (!_previewTimer.IsEnabled) { _liveRoot = _shell.ActiveProject?.Recordings; _previewTimer.Start(); }
            }
            _frames.Text = "Frames: " + counts.Groups[1].Value;
            _events.Text = "Events: " + counts.Groups[2].Value;
        }
        // Dataset refresh is explicit to avoid scanning while the worker is flushing files.
    }
}