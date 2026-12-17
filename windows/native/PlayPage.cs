using Path = System.IO.Path;
using System.Globalization;
using System.Text.Json.Nodes;
using Microsoft.UI;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Media;
using Microsoft.UI.Xaml.Shapes;
using Windows.Foundation;

namespace GameAINet.Native;

public sealed class PlayPage : UserControl
{
    private readonly MainWindow _shell;
    private readonly TextBox _checkpoint = Ui.Entry();
    private readonly TextBox _correction = Ui.Entry();
    private readonly TextBox _speedSession = Ui.Entry();
    private readonly TextBlock _status = Ui.Text("Select a game window and checkpoint.", 15, true);
    private readonly TextBlock _modeLabel = Ui.Text("Vision + controls (advanced)");
    private readonly TextBlock _frames = Ui.Text("0", 22, true);
    private readonly TextBlock _predictions = Ui.Text("0", 22, true);
    private readonly TextBlock _actions = Ui.Text("0", 22, true);
    private readonly Canvas _speedDial = new() { Width = 240, Height = 240 };
    private readonly TextBlock _speedStatus = Ui.Text("Waiting for OCR");
    private FrameworkElement? _speedPanel;
    private double? _liveLimit;
    private readonly TextBlock _latestLatency = Ui.Text("—", 22, true);
    private readonly TextBlock _meanLatency = Ui.Text("—", 22, true);
    private readonly TextBlock _maxLatency = Ui.Text("—", 22, true);
    private readonly TextBlock _p95Latency = Ui.Text("—", 22, true);
    private readonly TextBlock _processingFps = Ui.Text("—", 22, true);
    private readonly TextBlock _actualFps = Ui.Text("—", 22, true);
    private readonly TextBlock _predictionAge = Ui.Text("—", 22, true);
    private readonly DispatcherTimer _ageTimer = new() { Interval = TimeSpan.FromMilliseconds(250) };
    private DateTimeOffset? _lastPredictionAt;
    private long _predictionCount;
    private readonly WorkspaceFlow _keyboard = new() { Gap = 4 };
    private readonly Dictionary<int, Border> _keyTiles = new();
    private readonly TextBlock _diagnostics = Ui.Text("Idle");
    private Button? _startButton, _resumeButton, _stopButton;
    private bool _active;
    private UIElement? _drivingPanel;
    private readonly TextBlock _lastAction = Ui.Text("No action sent");
    private readonly TextBlock _held = Ui.Text("No keys held");
    private readonly TextBlock _stage = Ui.Text("Idle");
    private readonly TextBlock _hint = Ui.Text("F8 starts AI or toggles AI/human control. Stop ends playback.");
    private readonly Slider _confidence = new() {
        Minimum = .50, Maximum = .99, StepFrequency = .01, Value = .70, MinWidth = 250
    };
    private readonly TextBlock _confidenceValue = Ui.Text("70%");
    private readonly CheckBox _unlimited = new() { Content = "Unlimited inference FPS" };
    private readonly CheckBox _limiter = new() { Content = "Virtual speed limiter" };
    private readonly TextBox _speedLimit = Ui.Entry("50");
    private readonly CheckBox _recovery = new() { Content = "Automatic standstill recovery" };
    private readonly TextBox _recoveryWait = Ui.Entry("15");
    private readonly TextBox _recoveryPulse = Ui.Entry("0.5");
    private readonly ListView _planned = new() { MinHeight = 120, MaxHeight = 230, SelectionMode = ListViewSelectionMode.None };
    private readonly Canvas _mouseChart = new() { Height = 145, MinWidth = 350 };
    private readonly List<(double dx, double dy)> _mouseHistory = new();
    private readonly StackPanel _metrics = new() {
        Orientation = Orientation.Horizontal, Spacing = 16
    };
    private string _current = "advanced";
    private string? _settingsRoot;
    private bool _loading;
    private string SettingsFile => Path.Combine(_settingsRoot!, "windows-play-" + _current + ".json");
    private void SaveSettings()
    {
        if (_loading || _settingsRoot is null) return;
        try {
            var data = new JsonObject {
                ["checkpoint"] = _checkpoint.Text, ["correction"] = _correction.Text,
                ["speedSession"] = _speedSession.Text, ["confidence"] = _confidence.Value,
                ["unlimited"] = _unlimited.IsChecked == true, ["limiter"] = _limiter.IsChecked == true,
                ["recovery"] = _recovery.IsChecked == true, ["speedLimit"] = _speedLimit.Text,
                ["recoveryWait"] = _recoveryWait.Text, ["recoveryPulse"] = _recoveryPulse.Text
            };
            File.WriteAllText(SettingsFile + ".tmp", data.ToJsonString());
            File.Move(SettingsFile + ".tmp", SettingsFile, true);
        } catch (Exception ex) { _shell.Report("Cannot save play settings: " + ex.Message); }
    }
    private void LoadSettings()
    {
        _loading = true;
        try {
            ChooseCheckpoint("best.pt");
            _correction.Text = _shell.ActiveProject?.Recordings ?? "";
            var d = _settingsRoot is not null && File.Exists(SettingsFile)
                ? JsonNode.Parse(File.ReadAllText(SettingsFile)) as JsonObject : null;
            _checkpoint.Text = Ui.Value(d?["checkpoint"], _checkpoint.Text);
            _correction.Text = Ui.Value(d?["correction"], _correction.Text);
            _speedSession.Text = Ui.Value(d?["speedSession"], "");
            _confidence.Value = Ui.Number(d?["confidence"], .70);
            _unlimited.IsChecked = _current != "advanced" && (d?["unlimited"]?.GetValue<bool>() ?? true);
            _limiter.IsChecked = _current == "mlp" && (d?["limiter"]?.GetValue<bool>() ?? false);
            _recovery.IsChecked = _current == "mlp" && (d?["recovery"]?.GetValue<bool>() ?? false);
            _speedLimit.Text = Ui.Value(d?["speedLimit"], "50");
            _recoveryWait.Text = Ui.Value(d?["recoveryWait"], "15");
            _recoveryPulse.Text = Ui.Value(d?["recoveryPulse"], "0.5");
        } catch (Exception ex) { _shell.Report("Cannot load play settings: " + ex.Message); }
        finally { _loading = false; }
    }

    public PlayPage(MainWindow shell)
    {
        _shell = shell;
        var body = new WorkspaceMosaic();
        body.Margin = new Thickness(18);
        body.Children.Add(Ui.Heading("Play studio", "Run trained models and monitor gameplay", "\uE7FC", "Start / toggle control"));
        body.Children.Add(_shell.CreateCapturePanel());
        body.Children.Add(_shell.CreateApproachPanel());

        var toolbar = Ui.Stack(10);
        _startButton = Ui.Action("Play · F8", "\uE768", async (_, _) => await StartAsync());
        _resumeButton = Ui.Action("Resume · F8", "\uE768", async (_, _) => await ResumeAsync());
        _stopButton = Ui.Action("Stop AI", "\uE71A", async (_, _) => await StopAsync());
        
        SetState("idle");
        toolbar.Children.Add(_status);
        toolbar.Children.Add(_stage);
        toolbar.Children.Add(_hint);
        

        var model = Ui.Stack();
        model.Children.Add(_modeLabel);
        model.Children.Add(Ui.Row(Ui.Button("Best", (_, _) => ChooseCheckpoint("best.pt")),
            Ui.Button("Latest", (_, _) => ChooseCheckpoint("latest.pt")),
            Ui.Button("Browse…", async (_, _) => {
                var file = await _shell.PickCheckpointAsync();
                if (file is not null) await ImportCheckpointAsync(file);
            })));
        model.Children.Add(_checkpoint);
        model.Children.Add(Ui.Button("Edit output mapping", async (_, _) => { if (File.Exists(_checkpoint.Text)) await ImportCheckpointAsync(_checkpoint.Text); }));
        body.Children.Add(Ui.Section("Project and model", model));

        var inference = Ui.Stack(3);
        inference.Children.Add(_unlimited);
        inference.Children.Add(Ui.Text("Unlimited mode captures the next frame as soon as inference completes. It is intended for simple vision and YOLO + MLP. Correction recording stays at 5 FPS."));
        var prediction = Ui.Stack(3);
        prediction.Children.Add(Ui.InlineField("Confidence", _confidence)); prediction.Children.Add(_confidenceValue);
        _confidence.ValueChanged += (_, _) =>
            _confidenceValue.Text = Math.Round(_confidence.Value * 100) + "%";
        body.Children.Add(Ui.Sized(Ui.Section("Inference frame rate", inference), 1));
        body.Children.Add(Ui.Sized(Ui.Section("Keyboard prediction", prediction), 1));

        var correction = Ui.Stack();
        correction.Children.Add(Ui.Field("Human correction dataset destination", _correction));
        correction.Children.Add(Ui.Button("Change correction folder…", async (_, _) => {
            var folder = await _shell.PickFolderAsync();
            if (folder is not null) _correction.Text = folder;
        }));
        correction.Children.Add(Ui.Text("Physical input pauses AI control and appends a new session with recent screenshot context. F8 toggles AI and human correction. Stop ends playback and releases inputs."));
        body.Children.Add(Ui.Section("Human corrections", correction));

        var speed = Ui.Stack(3);
        var ocr = Ui.Stack(3);
        ocr.Children.Add(Ui.Row(Ui.Field("Speedometer session (with speed_region.json)", _speedSession),
            Ui.Button("Browse session…", async (_, _) => {
                var folder = await _shell.PickFolderAsync();
                if (folder is not null) _speedSession.Text = folder;
            })));
        _ocrPanel = Ui.Sized(Ui.Section("Speedometer OCR (optional, YOLO + MLP)", ocr), 1);
        body.Children.Add(_ocrPanel);
        speed.Children.Add(Ui.Row(_limiter, Ui.Field("Speed limit, km/h", _speedLimit)));
        speed.Children.Add(Ui.Row(_recovery,
            Ui.Field("Standstill wait, seconds", _recoveryWait),
            Ui.Field("Recovery pulse, seconds", _recoveryPulse)));
        _drivingPanel = Ui.Section("Driving assistance · YOLO + MLP", speed);
        body.Children.Add(_drivingPanel);
        _setupPanels.AddRange(body.Children.OfType<FrameworkElement>().Where(x => x.Tag is not int tag || tag != -1));
        body.Children.Add(_startButton);
        body.Children.Add(_resumeButton);
        body.Children.Add(_stopButton);
        body.Children.Add(Ui.Sized(Ui.Section("Playback status", toolbar), 2));

        int liveStart = body.Children.Count;
        AddMetrics(body,
            ("Captured frames", _frames),
            ("Predictions", _predictions),
            ("Actions sent", _actions),
            ("Last prediction", _predictionAge));
        _speedPanel = Ui.Section("Driving telemetry", _speedDial, _speedStatus);
        body.Children.Add(_speedPanel);
        DrawSpeed(null);
        AddMetrics(body,
            ("Latest latency", _latestLatency),
            ("Mean latency", _meanLatency),
            ("Maximum latency", _maxLatency),
            ("P95 latency", _p95Latency));
        AddMetrics(body,
            ("Processing FPS", _processingFps),
            ("Actual FPS (5 sec)", _actualFps));

        foreach (int key in new[] { 87,65,83,68,38,37,40,39,32,16,17,69,81,82,70 }) AddKeyTile(key);
        body.Children.Add(Ui.Section("Keyboard and mouse actions", _keyboard, _held, _lastAction));
        body.Children.Add(Ui.Section("Diagnostics", _diagnostics));
        _ageTimer.Tick += (_,_) => { _predictionAge.Text = _lastPredictionAt is { } time ? $"{(DateTimeOffset.UtcNow-time).TotalSeconds:F1} s" : "—"; };
        Loaded += (_,_) => _ageTimer.Start(); Unloaded += (_,_) => _ageTimer.Stop();
        body.Children.Add(Ui.Section("Scheduled actions", _planned));

        _mouseChart.SizeChanged += (_, _) => DispatcherQueue.TryEnqueue(DrawMouse);
        body.Children.Add(Ui.Section("Executed mouse movements · normalized dx / dy", _mouseChart));
        _livePanels.AddRange(body.Children.Skip(liveStart).OfType<FrameworkElement>());
        Content = new ScrollViewer {
            Content = body, HorizontalScrollBarVisibility = ScrollBarVisibility.Disabled
        };
        ChangeApproach("advanced");
        SetState("idle");
        foreach (var field in new[] { _checkpoint,_correction,_speedSession,_speedLimit,_recoveryWait,_recoveryPulse }) field.TextChanged += (_,_) => SaveSettings();
        foreach (var check in new[] { _unlimited,_limiter,_recovery }) { check.Checked += (_,_) => SaveSettings(); check.Unchecked += (_,_) => SaveSettings(); }
        _confidence.ValueChanged += (_,_) => SaveSettings();
    }

    private static void AddMetrics(WorkspaceMosaic grid, params (string Name, TextBlock Value)[] items)
    {
        foreach (var item in items) grid.Children.Add(Ui.Metric(item.Name, item.Value));
    }

    private UIElement? _ocrPanel;

    public void ChangeApproach(string approach)
    {
        SaveSettings();
        _loading = true;
        _current = approach;
        _modeLabel.Text = approach switch {
            "simple" => "Single-frame image classifier",
            "mlp" => "Frozen detector → feature arrays → dense MLP",
            _ => "Visual encoder + recurrent controls"
        };
        if (_drivingPanel is not null) _drivingPanel.Visibility = !_active && approach == "mlp" ? Visibility.Visible : Visibility.Collapsed;
        if (_ocrPanel is not null) _ocrPanel.Visibility = !_active && approach == "mlp" ? Visibility.Visible : Visibility.Collapsed;
        _unlimited.IsEnabled = approach != "advanced";
        _unlimited.IsChecked = approach != "advanced";
        _limiter.IsEnabled = approach == "mlp";
        _recovery.IsEnabled = approach == "mlp";
        LoadSettings();
    }

    public void RefreshProject()
    {
        var root = _shell.ActiveProject?.Root;
        if (root == _settingsRoot) return;
        SaveSettings();
        _settingsRoot = root;
        LoadSettings();
    }

    private string? MappingPath(string checkpoint)
    {
        if (_shell.ActiveProject is not { } p) return null;
        var hash = Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(System.Text.Encoding.UTF8.GetBytes(Path.GetFullPath(checkpoint))));
        return Path.Combine(p.Root, "windows-keymap-" + hash + ".json");
    }

    private Dictionary<int,int>? ReadMapping()
    {
        var path = MappingPath(_checkpoint.Text);
        return path is not null && File.Exists(path) ? System.Text.Json.JsonSerializer.Deserialize<Dictionary<int,int>>(File.ReadAllText(path)) : null;
    }

    private static readonly Dictionary<int,int> MacKeys = new() {
        [0]=65,[1]=83,[2]=68,[3]=70,[4]=72,[5]=71,[6]=90,[7]=88,[8]=67,[9]=86,[11]=66,[12]=81,[13]=87,[14]=69,[15]=82,[16]=89,[17]=84,[18]=49,[19]=50,[20]=51,[21]=52,[22]=54,[23]=53,[25]=57,[26]=55,[28]=56,[29]=48,[31]=79,[32]=85,[34]=73,[35]=80,[37]=76,[38]=74,[40]=75,[45]=78,[46]=77,[49]=32,[36]=13,[53]=27,[123]=37,[124]=39,[125]=40,[126]=38
    };
    private static string MappingKeyName(int k) => k switch {
        -1 => "Unassigned", 32 => "Space", 37 => "Left", 38 => "Up", 39 => "Right", 40 => "Down", 13 => "Enter", 27 => "Escape",
        >=65 and <=90 => ((char)k).ToString(), >=48 and <=57 => ((char)k).ToString(), _ => "VK " + k
    };

    private async Task ImportCheckpointAsync(string file)
    {
        try {
            var info = await _shell.SendAsync("checkpoint_keys", new { checkpoint = file });
            var mode = Ui.Value(info["mode"]);
            if (mode != _current) { _shell.Report("Select the matching training approach first: " + mode); return; }
            var keys = (info["keys"] as JsonArray)?.Select(k => Ui.Integer(k)).ToArray() ?? Array.Empty<int>();
            if (keys.Length == 0) { _shell.Report("Checkpoint has no keyboard outputs"); return; }
            var projectKeys = Array.Empty<int>();
            if (_shell.ActiveProject is { } p) {
                var settings = Path.Combine(p.Root, "windows-training-settings.json");
                var values = File.Exists(settings) ? JsonNode.Parse(File.ReadAllText(settings)) : null;
                var raw = Ui.Value(values?["values"]?[mode]?["keys"], mode == "mlp" ? "38,40,37,39,32" : "");
                projectKeys = raw.Split(',').Select(k => int.TryParse(k.Trim(), out int n) ? n : -1).Where(k => k >= 0).ToArray();
            }
            var platform = Ui.Choice(new[] { "Select checkpoint platform", "Windows", "macOS" }, Ui.Value(info["platform"]).ToLowerInvariant() switch { "windows" => 1, "darwin" or "macos" => 2, _ => 0 });
            var strategy = Ui.Choice(new[] { "Use checkpoint keys", "Use current project keys", "Customize mapping" });
            var body = Ui.Stack(10);
            body.Children.Add(Ui.Field("Checkpoint source platform", platform));
            body.Children.Add(Ui.Field("Mapping strategy", strategy));
            var warning = Ui.Text("");
            var table = new Grid { ColumnSpacing = 10, RowSpacing = 6 };
            foreach (var w in new[] { 105, 145, 145, 145 }) table.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(w) });
            void Cell(FrameworkElement el, int row, int col) { Grid.SetRow(el,row); Grid.SetColumn(el,col); table.Children.Add(el); }
            table.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });
            string[] headings = { "Output", "Checkpoint", "Project", "Final mapping" };
            for (int c=0;c<4;c++) Cell(Ui.Text(headings[c],13,true),0,c);
            var sourceLabels = new List<TextBlock>();
            var editors = new List<TextBox>();
            var dialog = new ContentDialog { Title = "Import checkpoint", PrimaryButtonText = "Import", CloseButtonText = "Cancel", XamlRoot = XamlRoot };
            string[] roles = { "Accelerate", "Brake", "Left", "Right", "Handbrake" };
            for (int i=0;i<keys.Length;i++) {
                table.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });
                Cell(Ui.Text(i + (mode == "mlp" && i<roles.Length ? " · " + roles[i] : "")),i+1,0);
                var source = Ui.Text(""); sourceLabels.Add(source); Cell(source,i+1,1);
                Cell(Ui.Text(i<projectKeys.Length ? MappingKeyName(projectKeys[i]) + " (" + projectKeys[i] + ")" : "Not configured"),i+1,2);
                var editor = Ui.Entry(); editors.Add(editor); Cell(editor,i+1,3);
            }
            bool updating = false;
            void Validate() {
                if (updating) return;
                var assigned = editors.Select(e => int.TryParse(e.Text,out int k) ? k : -2).ToArray();
                bool valid = assigned.All(k => k >= -1 && k <= 255) && assigned.Where(k=>k>=0).Distinct().Count()==assigned.Count(k=>k>=0);
                bool countMatch = strategy.SelectedIndex != 1 || projectKeys.Length == keys.Length;
                dialog.IsPrimaryButtonEnabled = platform.SelectedIndex > 0 && valid && countMatch;
                warning.Text = !countMatch ? "Project and checkpoint output counts differ." : !valid ? "Use unique Windows VK codes (0–255), or -1 to disable." : assigned.Contains(-1) ? "Some outputs will be disabled." : "All outputs mapped. Final mapping uses Windows VK codes.";
            }
            void Refresh() {
                updating = true;
                for (int i=0;i<keys.Length;i++) {
                    int translated = platform.SelectedIndex == 2 ? MacKeys.GetValueOrDefault(keys[i],-1) : keys[i];
                    sourceLabels[i].Text = platform.SelectedIndex == 0 ? "Code " + keys[i] : MappingKeyName(translated) + " (" + keys[i] + ")";
                    if (strategy.SelectedIndex != 2 || string.IsNullOrEmpty(editors[i].Text))
                        editors[i].Text = (strategy.SelectedIndex == 1 ? i<projectKeys.Length ? projectKeys[i] : -1 : translated).ToString();
                    editors[i].IsReadOnly = strategy.SelectedIndex != 2;
                }
                updating = false; Validate();
            }
            platform.SelectionChanged += (_,_) => Refresh();
            strategy.SelectionChanged += (_,_) => Refresh();
            foreach (var editor in editors) editor.TextChanged += (_,_) => Validate();
            body.Children.Add(new ScrollViewer { Content = table, MaxHeight = 340, HorizontalScrollBarVisibility = ScrollBarVisibility.Auto });
            body.Children.Add(warning);
            dialog.Content = body;
            Refresh();
            if (await dialog.ShowAsync() != ContentDialogResult.Primary) return;
            var mapping = keys.Select((k,i)=>(k,v:int.Parse(editors[i].Text))).ToDictionary(x=>x.k,x=>x.v);
            if (MappingPath(file) is { } path) File.WriteAllText(path,System.Text.Json.JsonSerializer.Serialize(mapping));
            _checkpoint.Text = file;
            SaveSettings();
        } catch (Exception ex) { _shell.Report("Checkpoint import: " + ex.Message, InfoBarSeverity.Error); }
    }

    private void ChooseCheckpoint(string name)
    {
        if (_shell.ActiveProject is not { } project)
        {
            _checkpoint.Text = "";
            return;
        }
        string preferred = project.Checkpoint(_current, name);
        string legacy = Path.Combine(project.Checkpoints, name);
        _checkpoint.Text = _current == "advanced" && !File.Exists(preferred) && File.Exists(legacy)
            ? legacy : preferred;
    }

    private async Task StartAsync()
    {
        if (_active) return;
        if (_shell.SelectedWindow is not { } gameWindow)
        {
            _shell.Report("Select a game window from the workspace toolbar", InfoBarSeverity.Warning);
            return;
        }
        if (!File.Exists(_checkpoint.Text))
        {
            _shell.Report("Choose an existing .pt, .keras or .h5 model checkpoint", InfoBarSeverity.Warning);
            return;
        }
        if (!double.TryParse(_speedLimit.Text, NumberStyles.Float, CultureInfo.InvariantCulture, out double speedLimit) ||
            !double.TryParse(_recoveryWait.Text, NumberStyles.Float, CultureInfo.InvariantCulture, out double recoveryWait) ||
            !double.TryParse(_recoveryPulse.Text, NumberStyles.Float, CultureInfo.InvariantCulture, out double recoveryPulse))
        {
            _shell.Report("Driving assistance parameters must be valid numbers", InfoBarSeverity.Warning);
            return;
        }
        if (_current == "mlp" && (_limiter.IsChecked == true || _recovery.IsChecked == true) && string.IsNullOrWhiteSpace(_speedSession.Text))
        {
            _shell.Report("Select a configured speedometer session or disable driving assistance.", InfoBarSeverity.Warning);
            return;
        }
        if (!double.IsFinite(speedLimit) || speedLimit < 0 || speedLimit > 400 || !double.IsFinite(recoveryWait) || recoveryWait < 0 || recoveryWait > 300 || !double.IsFinite(recoveryPulse) || recoveryPulse <= 0 || recoveryPulse > 5)
        {
            _shell.Report("Driving assistance parameters are outside the supported range.", InfoBarSeverity.Warning);
            return;
        }
        try
        {
            _liveLimit = _current == "mlp" && _limiter.IsChecked == true && speedLimit > 0 ? speedLimit : null;
            _speedStatus.Text = "Waiting for OCR";
            DrawSpeed(null);
            SetState("starting");
            _lastPredictionAt = null; _predictionCount = 0;
            _frames.Text = _predictions.Text = _actions.Text = "0";
            _mouseHistory.Clear(); _planned.Items.Clear(); DrawMouse();
            await _shell.SendAsync("play_start", new {
                hwnd = gameWindow.Hwnd,
                checkpoint = _checkpoint.Text,
                threshold = _confidence.Value,
                correction_root = _correction.Text,
                speed_session = _speedSession.Text,
                unlimited = _unlimited.IsChecked == true,
                speed_limit = _current == "mlp" && _limiter.IsChecked == true ? speedLimit : 0,
                recovery_wait = _current == "mlp" && _recovery.IsChecked == true ? recoveryWait : 0,
                key_mapping = ReadMapping(),
                recovery_pulse = recoveryPulse
            });

        }
        catch (Exception ex) { SetState("error"); _shell.Report(ex.Message, InfoBarSeverity.Error); }
    }

    private async Task StopAsync()
    {
        try { await _shell.SendAsync("play_stop"); }
        catch (Exception ex) { _shell.Report(ex.Message, InfoBarSeverity.Error); }
    }

    private async Task ResumeAsync()
    {
        try { await _shell.SendAsync("play_resume"); }
        catch (Exception ex) { _shell.Report(ex.Message, InfoBarSeverity.Error); }
    }

    public void Receive(JsonObject eventObject)
    {
        if (eventObject["status"] is { } status) _status.Text = status.ToString();
        if (Ui.Value(eventObject["stage"], "") == "request_start") { _ = StartAsync(); return; }
        if (eventObject["stage"] is { } stage) { _stage.Text = "Play stage: " + stage; SetState(stage.ToString()); }
        if (eventObject["status"] is { } diagnostic) _diagnostics.Text = diagnostic.ToString();
        if (eventObject["captured_frames"] is { } frames) _frames.Text = frames.ToString();
        if (eventObject["predictions"] is { } predictions) { _predictions.Text = predictions.ToString(); long predictionCount = (long)Ui.Number(predictions); if (predictionCount > _predictionCount) _lastPredictionAt = DateTimeOffset.UtcNow; _predictionCount = predictionCount; }
        if (eventObject["applied_actions"] is { } count) _actions.Text = count.ToString();
        if (eventObject.ContainsKey("speed_kmh"))
        {
            double? speed = eventObject["speed_kmh"] is JsonValue v && v.TryGetValue<double>(out double n) && double.IsFinite(n) ? n : null;
            DrawSpeed(speed);
            _speedStatus.Text = Ui.Value(eventObject["speed_status"], "OCR not reported by this model");
        }
        if (eventObject["last_action"] is { } last) _lastAction.Text = last.ToString();
        if (eventObject["held_keys"] is JsonArray keys)
        {
            var heldKeys = keys.Select(k => Ui.Integer(k)).ToHashSet();
            foreach (int key in heldKeys) AddKeyTile(key);
            foreach (var tile in _keyTiles) tile.Value.Background = new SolidColorBrush(global::Windows.UI.Color.FromArgb(tile.Key is int code && heldKeys.Contains(code) ? (byte)210 : (byte)30, 25, 150, 145));
            string keySummary = string.Join(", ", heldKeys.Select(KeyName));
            string mouseSummary = eventObject["held_buttons"] is JsonArray buttons
                ? string.Join(", ", buttons.Select(b => Ui.Value(b))) : "";
            _held.Text = "Keys: " + (keySummary.Length == 0 ? "none" : keySummary) +
                         "  ·  Mouse buttons: " + (mouseSummary.Length == 0 ? "none" : mouseSummary);
        }
        if (eventObject["planned_actions"] is JsonArray actions)
        {
            _planned.Items.Clear();
            foreach (var action in actions.OfType<JsonObject>())
                _planned.Items.Add(Ui.Value(action["kind"]) + " · " +
                    Ui.Value(action["code"], "") + " " +
                    Ui.Value(action["down"], "") + " · " +
                    Ui.Number(action["delay"]).ToString("F3") + " s");
        }
        if (eventObject["mouse_delta"] is JsonArray delta && delta.Count >= 2)
        {
            _mouseHistory.Add((Ui.Number(delta[0]), Ui.Number(delta[1])));
            if (_mouseHistory.Count > 100) _mouseHistory.RemoveAt(0);
            DrawMouse();
        }
        ShowMs(eventObject, "latest_latency_ms", _latestLatency);
        ShowMs(eventObject, "mean_latency_ms", _meanLatency);
        ShowMs(eventObject, "max_latency_ms", _maxLatency);
        ShowMs(eventObject, "p95_latency_ms", _p95Latency);
        if (eventObject["mean_latency_ms"] is { } mean && Ui.Number(mean) > 0)
            _processingFps.Text = (1000.0 / Ui.Number(mean)).ToString("F1", CultureInfo.InvariantCulture);
        if (eventObject["actual_fps"] is { } actual)
            _actualFps.Text = Ui.Number(actual).ToString("F1", CultureInfo.InvariantCulture);
    }

    private readonly List<FrameworkElement> _setupPanels = new();
    private readonly List<FrameworkElement> _livePanels = new();
    private void SetState(string stage)
    {
        _active = stage is not ("idle" or "stopped" or "error" or "exited" or "finished");
        foreach (var panel in _setupPanels) panel.Visibility = _active ? Visibility.Collapsed : Visibility.Visible;
        foreach (var panel in _livePanels) panel.Visibility = _active ? Visibility.Visible : Visibility.Collapsed;
        if (_speedPanel is not null) _speedPanel.Visibility = _active && _current == "mlp" ? Visibility.Visible : Visibility.Collapsed;
        if (!_active) { DrawSpeed(null); _speedStatus.Text = "Waiting for OCR"; }
        if (_drivingPanel is not null) _drivingPanel.Visibility = !_active && _current == "mlp" ? Visibility.Visible : Visibility.Collapsed;
        if (_ocrPanel is not null) _ocrPanel.Visibility = !_active && _current == "mlp" ? Visibility.Visible : Visibility.Collapsed;
        if (_startButton is not null) { _startButton.IsEnabled = !_active; _startButton.Visibility = _active ? Visibility.Collapsed : Visibility.Visible; }
        if (_stopButton is not null) { _stopButton.IsEnabled = _active; _stopButton.Visibility = _active ? Visibility.Visible : Visibility.Collapsed; }
        if (_resumeButton is not null) { _resumeButton.IsEnabled = _active; _resumeButton.Visibility = _active ? Visibility.Visible : Visibility.Collapsed; }
    }
    private static string KeyName(int key) => key switch { 32 => "Space", 37 => "←", 38 => "↑", 39 => "→", 40 => "↓", 16 => "Shift", 17 => "Ctrl", 27 => "Esc", >= 65 and <= 90 => ((char)key).ToString(), >= 48 and <= 57 => ((char)key).ToString(), _ => "VK " + key };
    private void AddKeyTile(int key)
    {
        if (_keyTiles.ContainsKey(key)) return;
        var tile = new Border { CornerRadius = new CornerRadius(8), Padding = new Thickness(10,6,10,6), Background = new SolidColorBrush(global::Windows.UI.Color.FromArgb(30,25,150,145)), Child = Ui.Text(KeyName(key),14,true) };
        _keyTiles[key] = tile; _keyboard.Children.Add(tile);
    }

    private void DrawSpeed(double? speed)
    {
        _speedDial.Children.Clear();
        var foreground = new SolidColorBrush(Colors.Gray);
        var red = new SolidColorBrush(Colors.Red);
        var teal = new SolidColorBrush(Colors.Teal);
        double maximum = Math.Max(160, Math.Ceiling(Math.Max(speed ?? 0, _liveLimit ?? 0) / 40) * 40);
        double Angle(double value) => (-135 + 270 * Math.Clamp(value / maximum, 0, 1)) * Math.PI / 180;
        void LineAt(double angle, double inner, double outer, Brush brush, double width)
        {
            _speedDial.Children.Add(new Line { X1 = 120 + Math.Sin(angle)*inner, Y1 = 120 - Math.Cos(angle)*inner,
                X2 = 120 + Math.Sin(angle)*outer, Y2 = 120 - Math.Cos(angle)*outer, Stroke = brush, StrokeThickness = width });
        }
        void Place(UIElement element, double x, double y)
        {
            Canvas.SetLeft(element, x); Canvas.SetTop(element, y); _speedDial.Children.Add(element);
        }
        Place(new Ellipse { Width = 232, Height = 232, Stroke = foreground, StrokeThickness = 1 }, 4, 4);
        for (int i = 0; i <= 40; i++)
            LineAt(Angle(maximum*i/40), i%5 == 0 ? 91 : 98, 105, foreground, i%5 == 0 ? 2 : 1);
        for (int i = 0; i <= 4; i++)
        {
            double a = Angle(maximum*i/4);
            var label = Ui.Text((maximum*i/4).ToString("F0"), 11);
            label.Width = 36; label.TextAlignment = TextAlignment.Center;
            Place(label, 102 + Math.Sin(a)*76, 112 - Math.Cos(a)*76);
        }
        if (_liveLimit is double limit) LineAt(Angle(limit), 91, 109, red, 5);
        if (speed is double value) LineAt(Angle(value), 0, 83, _liveLimit is double l && value > l ? red : teal, 4);
        Place(new Ellipse { Width = 9, Height = 9, Fill = foreground }, 115.5, 115.5);
        var reading = Ui.Text(speed is double s ? s.ToString("F0") : "—", 26, true);
        reading.Width = 100; reading.TextAlignment = TextAlignment.Center;
        Place(reading, 70, 145);
        var unit = Ui.Text("km/h", 11); unit.Width = 60; unit.TextAlignment = TextAlignment.Center;
        Place(unit, 90, 177);
        if (_liveLimit is double signLimit)
        {
            Place(new Ellipse { Width = 52, Height = 52, Fill = new SolidColorBrush(Colors.White), Stroke = red, StrokeThickness = 5 }, 94, 187);
            var sign = Ui.Text(signLimit.ToString("F0"), 20, true);
            sign.Foreground = new SolidColorBrush(Colors.Black); sign.Width = 52; sign.TextAlignment = TextAlignment.Center;
            Place(sign, 94, 199);
        }
        else
        {
            var off = Ui.Text("Limiter off", 11); off.Width = 100; off.TextAlignment = TextAlignment.Center;
            Place(off, 70, 205);
        }
    }

    private static void ShowMs(JsonObject message, string field, TextBlock output)
    {
        if (message[field] is { } value)
            output.Text = Ui.Number(value).ToString("F1", CultureInfo.InvariantCulture) + " ms";
    }

    private void DrawMouse()
    {
        _mouseChart.Children.Clear();
        double width = _mouseChart.ActualWidth;
        if (width <= 0) return;
        double mid = _mouseChart.Height / 2;
        _mouseChart.Children.Add(new Line {
            X1 = 0, X2 = width, Y1 = mid, Y2 = mid, StrokeThickness = 1,
            Stroke = new SolidColorBrush(global::Windows.UI.Color.FromArgb(110, 125, 125, 125))
        });
        if (_mouseHistory.Count == 0) return;
        foreach (bool xAxis in new[] { true, false })
        {
            var poly = new Polyline {
                StrokeThickness = 2,
                Stroke = new SolidColorBrush(xAxis
                    ? global::Windows.UI.Color.FromArgb(255, 75, 135, 230)
                    : global::Windows.UI.Color.FromArgb(255, 240, 150, 65))
            };
            for (int i = 0; i < _mouseHistory.Count; i++)
            {
                double x = i * (width - 1) / Math.Max(1, _mouseHistory.Count - 1);
                double y = mid - Math.Clamp(xAxis ? _mouseHistory[i].dx : _mouseHistory[i].dy, -1, 1) * 55;
                poly.Points.Add(new Point(x, y));
            }
            _mouseChart.Children.Add(poly);
        }
    }
}