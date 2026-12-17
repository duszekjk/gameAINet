using Path = System.IO.Path;
using System.Globalization;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Microsoft.UI;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Controls.Primitives;
using Microsoft.UI.Xaml.Media;
using Microsoft.UI.Xaml.Shapes;
using Windows.Foundation;

namespace GameAINet.Native;

public sealed class TrainingPage : UserControl
{
    private sealed record Setting(string Name, string Label, string Default, string[]? Choices = null);
    private sealed record Flag(string Name, string Label, bool Default = false);
    private static readonly string[] EncoderOptions = {
        "mobilenet", "mobilenet_large", "resnet18", "resnet34", "resnet50",
        "resnet101", "efficientnet", "efficientnet_b2", "efficientnet_b3", "efficientnet_b4"
    };
    private static readonly string[] DetectorOptions = {
        "yolo26roadft", "yolo26road", "yolopv2", "pidnet", "bdd11n", "bdd11s",
        "carla11s", "yolo11n", "yolo11s", "yolov8n", "yolov8s", "yolo26n", "custom"
    };
    private static readonly Dictionary<string, Setting[]> Settings = new()
    {
        ["advanced"] = new[] {
            new Setting("epochs","Epochs", "20"),
            new Setting("batch","Batch size","2"),
            new Setting("lr","Learning rate", "0.0001"),
            new Setting("sequence","Gradient accumulation frames","8"),
            new Setting("backbone","Image encoder", "mobilenet", EncoderOptions),
            new Setting("init-mode","Initialize weights", "imagenet", new[] {"random","imagenet","core","full"}),
            new Setting("init-checkpoint","Initialization checkpoint (optional)", ""),
            new Setting("fusion-width","Fusion layers", "4096", new[] {"1024","2048","3072","4096"}),
            new Setting("action-width","Action GRU", "1024", new[] {"256","512","768","1024"}),
            new Setting("summary-width","Long-context summary", "1024", new[] {"256","512","768","1024"}),
            new Setting("keys","Included keyboard VK codes (empty = all)", ""),
            new Setting("horizontal-flip","Horizontal flip probability (0–1)", "0"),
            new Setting("flip-left","Left key (Windows VK)", "37"),
            new Setting("flip-right","Right key (Windows VK)", "39"),
            new Setting("mouse","Mouse signal", "auto", new[] {"auto","cursor","raw"}),
            new Setting("loss","Loss function", "mse", new[] {"mse","mae","composite"}),
            new Setting("action-loss-scale","Keyboard loss multiplier", "100"),
            new Setting("mouse-loss-scale","Mouse loss multiplier", "500"),
            new Setting("state-clip","Recurrent state input clip", "1"),
            new Setting("future-diversity-weight","Future diversity loss weight", "0.5"),
            new Setting("future-diversity-threshold","Future diversity MAE threshold", "0.2"),
            new Setting("future-diversity-pixels","Sampled pixels per image", "128"),
            new Setting("current-frame-dropout","Current-frame dropout", "0.005"),
            new Setting("control-history-dropout","Control history dropout", "0.005"),
            new Setting("brightness","Brightness jitter", "0.2"),
            new Setting("contrast","Contrast jitter", "0.2"),
            new Setting("saturation","Saturation jitter", "0.2"),
            new Setting("sharpness","Sharpness jitter", "0.25"),
            new Setting("hue","Hue jitter", "0.02"),
            new Setting("training-cache-gib","Training RAM cache (GiB)", "16"),
            new Setting("validation-cache-gib","Validation RAM cache (GiB)", "4"),
            new Setting("prefetch-steps","Prefetch steps", "8"),
            new Setting("prefetch-workers","Prefetch workers", "4"),
            new Setting("profile-steps","Profile steps", "8"),
            new Setting("video-streams","Video-only streams", "1"),
            new Setting("tbptt-frames","TBPTT frames", "4"),
            new Setting("video-fps","Imported video FPS", "5"),
            new Setting("video-aspect-width","Imported video crop ratio width", "4"),
            new Setting("video-aspect-height","Imported video crop ratio height", "3"),
            new Setting("epochsignal-url","EpochSignal URL", ""),
            new Setting("epochsignal-project","EpochSignal project", "gameainet"),
            new Setting("epochsignal-version","EpochSignal version", "")
        },
        ["simple"] = new[] {
            new Setting("epochs","Epochs", "20"),
            new Setting("backbone","Image encoder","mobilenet", EncoderOptions),
            new Setting("batch","Batch size", "32"),
            new Setting("lr","Learning rate", "0.001"),
            new Setting("keys","Keyboard VK codes (empty = all observed)", ""),
            new Setting("balance-top","Balance to mean of most common N keys", "4"),
            new Setting("horizontal-flip","Horizontal flip probability (0–1)", "0"),
            new Setting("flip-left","Left key (Windows VK)", "37"),
            new Setting("flip-right","Right key (Windows VK)", "39"),
            new Setting("init-checkpoint","Initialize from checkpoint (optional)", "")
        },
        ["mlp"] = new[] {
            new Setting("epochs","Epochs", "20"),
            new Setting("detector","Frozen detector","yolo26roadft", DetectorOptions),
            new Setting("weights","Custom YOLO weights (when detector = custom)", ""),
            new Setting("confidence","Detector confidence","0.25"),
            new Setting("workers","Preprocessing workers","8"),
            new Setting("detect-batch","Detection batch","32"),
            new Setting("keys","Accelerate, brake, left, right, handbrake (Windows VK)", "38,40,37,39,32"),
            new Setting("horizontal-flip","Horizontal flip probability (0–1)", "0"),
            new Setting("flip-left","Left key (Windows VK)", "37"),
            new Setting("flip-right","Right key (Windows VK)", "39"),
            new Setting("hidden","Dense hidden layers", "256,128"),
            new Setting("dropout","Dropout", "0.1", new[] {"0","0.1","0.2","0.3","0.5"}),
            new Setting("batch","Batch size", "128"),
            new Setting("lr","Learning rate", "0.001"),
            new Setting("init-checkpoint","Initialize from compatible checkpoint (optional)", "")
        }
    };
    private static readonly Dictionary<string, Flag[]> Flags = new()
    {
        ["advanced"] = new[] {
            new Flag("pretrained","ImageNet encoder weights", true),
            new Flag("future-frames","Predict four future RGB frames"),
            new Flag("color-augmentation","Color and sharpness augmentation"),
            new Flag("no-disk-image-cache","Disable disk image cache")
        },
        ["simple"] = new[] {
            new Flag("pretrained","ImageNet weights", true),
            new Flag("freeze","Freeze image encoder"),
            new Flag("balance","Balance training frames", true),
            new Flag("single-action","Only one simultaneous key"),
            new Flag("force-key","No empty-key class")
        },
        ["mlp"] = new[] {
            new Flag("single-action","Only one simultaneous key"),
            new Flag("force-key","No empty-key class"),
            new Flag("force","Rebuild preprocessing cache")
        }
    };

    private readonly MainWindow _shell;
    private readonly TextBlock _dataset = Ui.PathText("No project");
    private string? _datasetOverride;
    private string? _outputOverride;
    private string? _datasetProjectRoot;
    private readonly TextBlock _output = Ui.PathText("No project");
    private readonly TextBlock _status = Ui.Text("Ready", 15, true);
    private readonly TextBlock _phase = Ui.Text("Ready to start");
    private readonly TextBlock _approachTitle = Ui.Text("Advanced vision", 22, true);
    private Button? _prepareButton;
    private Button? _rebuildButton;
    private Button? _startButton;
    private Button? _stopButton;
    private bool _running;
    private readonly HashSet<string> _previewPaths = new();
    private readonly WorkspaceFlow _detectionPreviews = new();
    private readonly TextBlock _accuracy = Ui.Text("Validation accuracy: —");
    private readonly TextBlock _elapsed = Ui.Text("Elapsed: —");
    private readonly TextBlock _latest = Ui.Text("No completed epochs");
    private readonly TextBlock _progress = Ui.Text("0%");
    private readonly ComboBox _runMode = Ui.Choice(new[] {
        "Start new training", "Resume from latest checkpoint" });
    private readonly WorkspaceMosaic _config = new() { Tag = -2 };
    private WorkspaceMosaic? _workspace;
    private int _configInsertion;
    private readonly List<UIElement> _dynamicPanels = new();
    private readonly List<FrameworkElement> _configurationPanels = new();
    private readonly List<FrameworkElement> _dashboardPanels = new();
    private FrameworkElement? _presetsPanel;
    private FrameworkElement? _statusPanel;
    private readonly WorkspaceFlow _keyTiles = new() { Gap = 4 };
    private readonly TextBlock _keySummary = Ui.Text("Load recorded keys", 12);
    private readonly Canvas _distribution = new() { HorizontalAlignment=HorizontalAlignment.Stretch, VerticalAlignment=VerticalAlignment.Stretch };
    private int _keyLoadVersion;
    private bool _changingKeyTiles;
    private readonly List<(string name, double count)> _distributionValues = new();
    private readonly List<(string code, ToggleButton button)> _keyButtons = new();
    private readonly StackPanel _flagArea = Ui.Stack(4);
    private readonly WorkspaceFlow _preview = new() { Gap = 12 };
    private readonly TextBlock _cache = Ui.Text("Preprocessing cache: not inspected");
    private readonly TextBlock _epochSummary = Ui.Text("No epoch completed");
    private readonly TextBlock _workerInfo = Ui.Text("");
    private readonly TextBox _logs = new() {
        IsReadOnly = true, AcceptsReturn = true, TextWrapping = TextWrapping.NoWrap,
        MinHeight = 0, VerticalAlignment=VerticalAlignment.Stretch,
        FontFamily = new FontFamily("Consolas")
    };
    private readonly Canvas _chart = new() { MinHeight = 120, HorizontalAlignment = HorizontalAlignment.Stretch, VerticalAlignment = VerticalAlignment.Stretch };
    private readonly Dictionary<string, FrameworkElement> _editors = new();
    private readonly Dictionary<string, CheckBox> _switches = new();
    private readonly Dictionary<string, Dictionary<string, string>> _remembered = new();
    private readonly Dictionary<string, Dictionary<string, bool>> _rememberedFlags = new();
    private readonly List<(int epoch, double train, double val)> _points = new();
    private string _current = "mlp";
    private bool _formBuilt;
    private bool _restoring;
    private string? _settingsRoot;
    private void Persist()
    {
        if (_restoring || !_formBuilt || _settingsRoot is null) return;
        StoreForm();
        try {
            string file = Path.Combine(_settingsRoot, "windows-training-settings.json");
            File.WriteAllText(file + ".tmp", JsonSerializer.Serialize(new { values = _remembered, flags = _rememberedFlags }));
            File.Move(file + ".tmp", file, true);
        } catch (Exception ex) { _shell.Report("Cannot save training settings: " + ex.Message); }
    }
    private void RestoreProject(string? root)
    {
        Persist();
        _settingsRoot = root;
        _remembered.Clear();
        _rememberedFlags.Clear();
        _restoring = true;
        try {
            if (root is not null) {
                string file = Path.Combine(root, "windows-training-settings.json");
                if (File.Exists(file)) {
                    var data = JsonNode.Parse(File.ReadAllText(file));
                    foreach (var pair in data?["values"]?.Deserialize<Dictionary<string, Dictionary<string,string>>>() ?? new())
                        _remembered[pair.Key] = pair.Value;
                    foreach (var pair in data?["flags"]?.Deserialize<Dictionary<string, Dictionary<string,bool>>>() ?? new())
                        _rememberedFlags[pair.Key] = pair.Value;
                }
            }
        } catch (Exception ex) { _shell.Report("Cannot restore training settings: " + ex.Message); }
        _formBuilt = false;
        try { ChangeApproach(_current); }
        finally { _restoring = false; }
    }

    public TrainingPage(MainWindow shell)
    {
        _shell = shell;
        _runMode.SelectionChanged += (_,_) => { foreach (var item in _keyButtons) item.button.IsEnabled = _current != "mlp" && _runMode.SelectedIndex != 1; UpdateActions(); };
        _distribution.SizeChanged += (_,_) => DispatcherQueue.TryEnqueue(DrawDistribution);
        var body = new WorkspaceMosaic();
        _workspace = body;
        body.Margin = new Thickness(18);
        var heading = Ui.Heading("Dataset preprocessing", "Generate YOLO, road and speed features for Google Colab", "\uE9D9");
        if (heading is FrameworkElement headingElement) headingElement.Tag = "student-always";
        body.Children.Add(heading);
        var approachPanel = _shell.CreateTrainingApproachPanel(null);
        if (approachPanel is FrameworkElement approachElement) approachElement.Tag = -1;
        body.Children.Add(approachPanel);
        body.Children.Add(_shell.CreateCapturePanel());
        
        var compute = Ui.Text("Compute device not checked");
        var computeControls = Ui.Row(Ui.Button("Check compute device", async (_, _) => {
            try {
                var info = await _shell.SendAsync("compute_info");
                compute.Text = Ui.Value(info["device"]) + " · " + Ui.Value(info["gpu"], "") +
                    " · PyTorch " + Ui.Value(info["torch"]) + " · CUDA " + Ui.Value(info["cuda"], "not available");
            } catch (Exception ex) { compute.Text = ex.Message; }
        }), compute);

        var controls = Ui.Stack(10);
        _prepareButton = Ui.Action("Preprocess", "\uE9F5", async (_, _) => await StartAsync("prepare"));
        _startButton = Ui.Action("Train", "\uE768", async (_, _) => await StartAsync("train"));
        _rebuildButton = Ui.Action("Rebuild cache", "\uE72C", async (_, _) => await StartAsync("prepare", true));
        _stopButton = Ui.Action("Stop", "\uE71A", async (_, _) => await StopAsync());
        body.Children.Add(_startButton);
        body.Children.Add(_prepareButton);
        body.Children.Add(_rebuildButton);
        body.Children.Add(_stopButton);
        controls.Children.Add(_status);
        controls.Children.Add(_phase);
        if (Environment.GetEnvironmentVariable("GAMEAINET_TRAIN_NO_PROGRESS") != "1") controls.Children.Add(_progress);
        controls.Children.Add(Ui.Row(_accuracy, _elapsed));
        controls.Children.Add(_cache);
        controls.Children.Add(_workerInfo);
        controls.Children.Add(_epochSummary);
        _statusPanel = (FrameworkElement)Ui.Sized(Ui.Section("Training status", controls), 2);
        body.Children.Add(_statusPanel);

        var datasetPanel = Ui.Section("Dataset and feature output",
            Ui.Field("Recording dataset", _dataset),
            Ui.Row(Ui.Button("Browse dataset…", async (_, _) => {
                if (_running || _shell.ActiveProject is null) return;
                var folder = await _shell.PickFolderAsync();
                if (folder is null || _running) return;
                _datasetOverride = folder;
                RefreshProject();
            }), Ui.Button("Use project recordings", (_, _) => {
                if (_running) return;
                _datasetOverride = null;
                RefreshProject();
            })),
            Ui.Field("Preprocessed feature output", _output),
            Ui.Row(Ui.Button("Browse output…", async (_, _) => {
                if (_running || _shell.ActiveProject is null) return;
                var folder = await _shell.PickFolderAsync();
                if (folder is null || _running) return;
                _outputOverride = folder;
                RefreshProject();
            }), Ui.Button("Use project output", (_, _) => {
                if (_running) return;
                _outputOverride = null;
                RefreshProject();
            })));
        if (datasetPanel is FrameworkElement datasetElement) datasetElement.Tag = "student-preprocess";
        body.Children.Add(datasetPanel);

        var preset = Ui.Row(
            Preset("Arrow keys", "38,40,37,39,32"),
            Preset("WASD", "87,83,65,68,32"),
            Preset("IJKL", "73,75,74,76,32")
        );
        _keyPresets = preset;
        _presetsPanel = Ui.Card(new StackPanel {
            Spacing = 8, Children = {
                Ui.Text("Windows keyboard presets · accelerate, brake, left, right, handbrake"),
                preset,
                Ui.Text("Windows VK codes and macOS CGKeyCodes are different. Do not copy keycode lists between platforms.")
            }
        });
        _presetsPanel.Tag = 1; body.Children.Add(_presetsPanel);
        body.Children.Add(Ui.Sized(Ui.Section("Select keyboard keys to include",
            Ui.Row(Ui.Button("Select all", (_,_) => SetAllKeys(true)), Ui.Button("Deselect all", (_,_) => SetAllKeys(false)), Ui.Button("Refresh", async (_,_) => await LoadKeyTilesAsync())),
            _keyTiles, _keySummary), 2));
        _configInsertion = body.Children.Count;
        body.Children.Add(Ui.FillPanel("Dataset input distribution", _distribution, 4, Ui.Text("Recorded key-down events · excludes frame frequency estimates", 12)));
        body.Children.Add(Ui.Section("Additional options", _flagArea));

        foreach (var panel in body.Children.OfType<FrameworkElement>()) if (panel.Tag is not int tag || tag != -1) { if (panel != _statusPanel && panel != _stopButton) _configurationPanels.Add(panel); }
        int dashboardStart = body.Children.Count;
        var chartHost = new Grid { RowSpacing=4 };
        chartHost.RowDefinitions.Add(new RowDefinition { Height=GridLength.Auto });
        chartHost.RowDefinitions.Add(new RowDefinition { Height=new GridLength(1,GridUnitType.Star) });
        chartHost.Children.Add(_latest);
        _chart.SizeChanged += (_, _) => DispatcherQueue.TryEnqueue(() => { if (_points.Count > 0) DrawChart(); });
        Grid.SetRow(_chart,1); chartHost.Children.Add(_chart);
        if (Environment.GetEnvironmentVariable("GAMEAINET_TRAIN_NO_CHART") != "1") body.Children.Add(Ui.FillPanel("Training and validation loss", chartHost,4));
        body.Children.Add(Ui.Sized(Ui.Section("Prediction preview", _preview), 4));
        var detectionPanel = Ui.Section("YOLO and road-detection examples", Ui.Text("Green: retained bounding boxes. Cyan: sampled road boundaries. Select an image to enlarge."), _detectionPreviews);
        if (detectionPanel is FrameworkElement detectionElement) detectionElement.Tag = "student-result";
        body.Children.Add(detectionPanel);
        var logsPanel = Ui.FillPanel("Preprocessing process output", _logs, 4,
            Ui.Button("Copy all logs", (_, _) => {
                var transfer = new global::Windows.ApplicationModel.DataTransfer.DataPackage();
                transfer.SetText(_logs.Text);
                global::Windows.ApplicationModel.DataTransfer.Clipboard.SetContent(transfer);
            }));
        if (logsPanel is FrameworkElement logsElement) logsElement.Tag = "student-result";
        body.Children.Add(logsPanel);

        foreach (var panel in body.Children.Skip(dashboardStart).OfType<FrameworkElement>()) _dashboardPanels.Add(panel);
        Content = new ScrollViewer {
            Content = body, HorizontalScrollBarVisibility = ScrollBarVisibility.Disabled
        };
        UpdateActions();
        App.Log("Training page shell constructed");
    }
    private readonly UIElement _keyPresets;
    private readonly Dictionary<string, ToggleButton> _presetButtons = new();
    private ToggleButton Preset(string label, string keys)
    {
        var button = new ToggleButton { Content = label };
        _presetButtons[keys] = button;
        button.Click += (_, _) => { SetKeys(keys); UpdatePresetSelection(); };
        return button;
    }
    private void UpdatePresetSelection()
    {
        string? keys = _editors.TryGetValue("keys", out var editor) && editor is TextBox box ? box.Text.Replace(" ", "") : null;
        foreach (var pair in _presetButtons) pair.Value.IsChecked = pair.Key == keys;
    }

    public void RefreshProject()
    {
        var project = _shell.ActiveProject;
        if (!_restoring && (project?.Root != _settingsRoot || !_formBuilt)) RestoreProject(project?.Root);
        if (_datasetProjectRoot != project?.Root) {
            _datasetOverride = null;
            _outputOverride = null;
            _datasetProjectRoot = project?.Root;
        }
        _dataset.Text = _datasetOverride ?? project?.Recordings ?? "Create or open a project first";
        _output.Text = _outputOverride ?? project?.Output(_current) ?? "No project";
        if (!_running && project is not null) LoadHistory(_outputOverride ?? project.Output(_current));
        UpdateActions();
        _ = LoadKeyTilesAsync();
    }

    private void SetAllKeys(bool selected)
    {
        _changingKeyTiles = true;
        foreach (var item in _keyButtons) if (item.button.IsEnabled) item.button.IsChecked = selected;
        _changingKeyTiles = false;
        ApplyKeyTiles();
    }

    private void ApplyKeyTiles()
    {
        if (_changingKeyTiles || _current == "mlp") return;
        var selected = _keyButtons.Where(x => x.button.IsChecked == true).Select(x => x.code).ToArray();
        _keySummary.Text = selected.Length + " of " + _keyButtons.Count + " keys selected";
        if (selected.Length > 0) SetKeys(string.Join(",", selected));
        else _keySummary.Text += " · select at least one key before training";
        UpdateActions();
    }

    private async Task LoadKeyTilesAsync()
    {
        int version = ++_keyLoadVersion;
        if (_shell.ActiveProject is not { } project) return;
        try {
            var result = await _shell.SendAsync("dataset_keys", new { dataset = _datasetOverride ?? project.Recordings });
            if (version != _keyLoadVersion || result["keys"] is not JsonArray keys) return;
            _keyTiles.Children.Clear(); _keyButtons.Clear(); _distributionValues.Clear();
            var existing = _editors.TryGetValue("keys", out var editor) && editor is TextBox entry ? entry.Text.Split(',').Select(x => x.Trim()).ToHashSet() : new HashSet<string>();
            var rows = keys.OfType<JsonObject>().ToArray();
            foreach (var key in rows) {
                string code = Ui.Value(key["code"]); int vk = Ui.Integer(key["code"]);
                string name = vk switch { 32 => "Space", 37 => "Left", 38 => "Up", 39 => "Right", 40 => "Down", >= 48 and <= 57 or >= 65 and <= 90 => ((char)vk).ToString(), _ => "VK " + code };
                var tile = new ToggleButton { Content = Ui.Stack(1), Width = 66, IsChecked = existing.Count == 0 || existing.Contains("") || existing.Contains(code), IsEnabled = _current != "mlp" && _runMode.SelectedIndex != 1 };
                var content = (StackPanel)tile.Content; content.Children.Add(Ui.Text(name, 12, true)); content.Children.Add(Ui.Text(Ui.Value(key["count"]), 10));
                tile.Click += (_,_) => ApplyKeyTiles(); _keyButtons.Add((code,tile)); _keyTiles.Children.Add(tile);
                _distributionValues.Add((name, Ui.Number(key["count"])));
            }
            DrawDistribution();
            UpdateActions();
            _keySummary.Text = _keyButtons.Count(x => x.button.IsChecked == true) + " of " + _keyButtons.Count + " keys selected";
        } catch (Exception ex) { _keySummary.Text = ex.Message; }
    }

    private void DrawDistribution() => WorkspaceCharts.Bars(_distribution,_distributionValues.Select(x=>(x.name,(double)x.count)).ToList(),"Key","Key-down events");

    private async Task SelectKeysAsync()
    {
        if (_shell.ActiveProject is not { } project) { _shell.Report("Select a project first"); return; }
        if (_current == "mlp") { _shell.Report("MLP requires ordered accelerate, brake, left, right and handbrake keys. Use the presets or edit the ordered list."); return; }
        try {
            var result = await _shell.SendAsync("dataset_keys", new { dataset = _datasetOverride ?? project.Recordings });
            if (result["keys"] is not JsonArray keys || keys.Count == 0) { _shell.Report("No recorded keyboard events found"); return; }
            var existing = _editors.TryGetValue("keys", out var editor) && editor is TextBox entry ? entry.Text.Split(',').Select(x => x.Trim()).ToHashSet() : new HashSet<string>();
            var choices = new List<(string code, CheckBox box)>();
            var panel = Ui.Stack(6);
            panel.Children.Add(Ui.Text("Key-down event counts across " + Ui.Value(result["sessions"]) + " sessions (not frame frequencies)."));
            foreach (var key in keys.OfType<JsonObject>()) {
                string code = Ui.Value(key["code"]);
                int vk = Ui.Integer(key["code"]);
                string name = vk switch { 32 => "Space", 37 => "Left", 38 => "Up", 39 => "Right", 40 => "Down", 13 => "Enter", 27 => "Escape", >= 48 and <= 57 or >= 65 and <= 90 => ((char)vk).ToString(), _ => "VK " + code };
                var box = new CheckBox { Content = name + " · " + Ui.Value(key["count"]) + " presses", IsChecked = existing.Count == 0 || existing.Contains("") || existing.Contains(code) };
                choices.Add((code,box)); panel.Children.Add(box);
            }
            var dialog = new ContentDialog { Title = "Training keyboard selection", Content = new ScrollViewer { Content = panel, MaxHeight = 420 }, PrimaryButtonText = "Apply", CloseButtonText = "Cancel", XamlRoot = XamlRoot };
            if (await dialog.ShowAsync() == ContentDialogResult.Primary) {
                var selected = choices.Where(x => x.box.IsChecked == true).Select(x => x.code).ToArray();
                if (selected.Length == 0) { _shell.Report("Select at least one key"); return; }
                SetKeys(string.Join(",", selected));
            }
        } catch (Exception ex) { _shell.Report(ex.Message, InfoBarSeverity.Error); }
    }

    private void SetKeys(string keys)
    {
        if (_editors.TryGetValue("keys", out var editor) && editor is TextBox text)
            text.Text = keys;
    }

    public void ChangeApproach(string approach)
    {
        if (!Settings.ContainsKey(approach)) return;
        if (_formBuilt && _current == approach) return;
        App.Log("Training form build: " + approach);
        if (_formBuilt) Persist();
        _formBuilt = false;
        _current = approach;
        _cache.Text = "Preprocessing cache: not inspected";
        _approachTitle.Text = approach switch { "mlp" => "YOLO detections → MLP", "simple" => "Single-frame vision", _ => "Advanced vision + controls" };
        UpdateActions();
        _output.Text = _outputOverride ?? _shell.ActiveProject?.Output(approach) ?? "No project";
        foreach (var panel in _dynamicPanels) { _workspace?.Children.Remove(panel); if (panel is FrameworkElement element) _configurationPanels.Remove(element); }
        _dynamicPanels.Clear();
        _config.Children.Clear();
        _flagArea.Children.Clear();
        _editors.Clear();
        _switches.Clear();
        _keyPresets.Visibility = approach == "mlp" ? Visibility.Visible : Visibility.Collapsed;

        if (!_remembered.TryGetValue(approach, out var saved))
            saved = new Dictionary<string, string>();
        if (!_rememberedFlags.TryGetValue(approach, out var flagValues))
            flagValues = new Dictionary<string, bool>();

        var groups = new Dictionary<string, StackPanel>();
        string Group(string name) => name switch {
            "detector" or "weights" or "confidence" or "workers" or "detect-batch" => "Detection and preprocessing",
            "epochs" or "batch" or "video-streams" => "Epochs and batches",
            "lr" => "Optimizer and Python",
            "sequence" or "profile-steps" => "Profiling and gradients",
            "dropout" => "Dropout",
            "keys" or "mouse" or "balance-top" => "Input controls",
            "backbone" or "init-mode" or "init-checkpoint" or "fusion-width" or "action-width" or "summary-width" or "hidden" => "Architecture",
            "current-frame-dropout" or "control-history-dropout" => "Structured input dropout",
            "horizontal-flip" or "flip-left" or "flip-right" => "Horizontal flip",
            "brightness" or "contrast" or "saturation" or "sharpness" or "hue" => "Image augmentation",
            "training-cache-gib" or "validation-cache-gib" => "Image cache",
            "prefetch-steps" or "prefetch-workers" => "Prefetch",
            "loss" or "action-loss-scale" or "mouse-loss-scale" => "Loss function",
            "state-clip" => "Recurrent state",
            "future-diversity-weight" or "future-diversity-threshold" or "future-diversity-pixels" => "Future frame prediction",
            "tbptt-frames" => "Recurrent backpropagation",
            "video-fps" or "video-aspect-width" or "video-aspect-height" => "Video training",
            _ => "Experiment tracking"
        };
        foreach (var setting in Settings[approach])
        {
            string value = saved.GetValueOrDefault(setting.Name, setting.Default);
            FrameworkElement input;
            if (setting.Choices is not null)
            {
                var combo = Ui.Choice(setting.Choices);
                combo.SelectedIndex = Math.Max(0, Array.IndexOf(setting.Choices, value));
                input = combo;
            }
            else input = Ui.Entry(value);
            _editors[setting.Name] = input;
            if (input is ComboBox choice) choice.SelectionChanged += (_,_) => Persist();
            if (input is TextBox entry) entry.TextChanged += (_,_) => { Persist(); if (setting.Name == "keys") UpdatePresetSelection(); };
            string group = Group(setting.Name);
            if (!groups.TryGetValue(group, out var panel)) {
                panel = Ui.Stack(3);
                groups[group] = panel;
                var tile = Ui.Sized(Ui.Section(group, panel), group is "Image augmentation" or "Detection and preprocessing" ? 2 : 1);
                if (tile is FrameworkElement studentElement && (group == "Detection and preprocessing" || group == "Input controls")) studentElement.Tag = "student-preprocess";
                if (_workspace is not null && Environment.GetEnvironmentVariable("GAMEAINET_TRAIN_NO_CONFIG") != "1") {
                    _workspace.Children.Insert(Math.Min(_configInsertion + _dynamicPanels.Count, _workspace.Children.Count), tile);
                    _dynamicPanels.Add(tile);
                    if (tile is FrameworkElement element) _configurationPanels.Add(element);
                }
            }
            var cell = group == "Architecture" ? Ui.Field(setting.Label,input) : Ui.InlineField(setting.Label, input);
            panel.Children.Add(cell);
        }
        foreach (var flag in Flags[approach])
        {
            var checkbox = new CheckBox {
                Content = flag.Label, IsChecked = flagValues.GetValueOrDefault(flag.Name, flag.Default)
            };
            _flagArea.Children.Add(checkbox);
            _switches[flag.Name] = checkbox;
            checkbox.Checked += (_,_) => Persist();
            checkbox.Unchecked += (_,_) => Persist();
        }
        if(groups.TryGetValue("Image augmentation",out var augmentation))
        {
            double Read(string key) => _editors.TryGetValue(key,out var control) && control is TextBox box && double.TryParse(box.Text,NumberStyles.Float,CultureInfo.InvariantCulture,out double value) && double.IsFinite(value) ? Math.Clamp(value,0,key=="hue"?.05:.5) : 0;
            AugmentationVisuals.Training(augmentation,()=>_dataset.Text,()=>new[]{Read("brightness"),Read("contrast"),Read("saturation"),Read("sharpness"),Read("hue")},_editors.Where(x=>new[]{"brightness","contrast","saturation","sharpness","hue"}.Contains(x.Key)).Select(x=>x.Value).OfType<TextBox>().ToArray());
        }
        _formBuilt = true;
        UpdatePresetSelection();
        _ = LoadKeyTilesAsync();
        UpdateActions();
        App.Log("Training form built: " + approach);
    }

    private void LoadHistory(string output)
    {
        _points.Clear();
        try {
            var file = new[] { Path.Combine(output, _current, "metrics.csv"), Path.Combine(output, "metrics.csv") }.FirstOrDefault(File.Exists);
            if (file is not null) {
                var lines = File.ReadAllLines(file);
                if (lines.Length > 0) {
                    var headers = lines[0].Split(',');
                    int e = Array.IndexOf(headers, "epoch"), t = Array.IndexOf(headers, "train_loss"), v = Array.IndexOf(headers, "val_loss");
                    if (e >= 0 && t >= 0 && v >= 0) foreach (var line in lines.Skip(1)) {
                        var cols = line.Split(',');
                        if (cols.Length <= Math.Max(e, Math.Max(t,v))) continue;
                        if (int.TryParse(cols[e], out int epoch) && double.TryParse(cols[t], NumberStyles.Float, CultureInfo.InvariantCulture, out double train) && double.TryParse(cols[v], NumberStyles.Float, CultureInfo.InvariantCulture, out double val)) _points.Add((epoch,train,val));
                    }
                }
            }
            if (_points.Count > 0) { var last = _points[^1]; _latest.Text = $"Epoch {last.epoch} · Train {last.train:G5} · Validation {last.val:G5}"; }
            else _latest.Text = "No completed epochs";
            DrawChart();
        } catch (Exception ex) { App.Log("Training history: " + ex.Message); }
    }

    private void StoreForm()
    {
        _remembered[_current] = _editors.ToDictionary(
            x => x.Key,
            x => x.Value is ComboBox combo ? Ui.Chosen(combo) :
                 x.Value is TextBox text ? text.Text : "");
        _rememberedFlags[_current] = _switches.ToDictionary(x => x.Key, x => x.Value.IsChecked == true);
    }

    private async Task StartAsync(string operation, bool rebuild = false)
    {
        if (_running) return;
        if (!_formBuilt) ChangeApproach(_shell.Approach);
        if (_shell.ActiveProject is not { } project)
        {
            _shell.Report("Select or create a project first", InfoBarSeverity.Warning);
            return;
        }
        if (_current == "advanced" && operation == "prepare")
        {
            _shell.Report("The advanced model preprocesses automatically during training");
            return;
        }
        if (operation == "train" && _current != "mlp" && _runMode.SelectedIndex != 1 && _keyButtons.Count > 0 && !_keyButtons.Any(x => x.button.IsChecked == true)) { _shell.Report("Select at least one keyboard key", InfoBarSeverity.Warning); return; }
        if (!Directory.Exists(_datasetOverride ?? project.Recordings)) {
            _shell.Report("Select an existing recording dataset folder", InfoBarSeverity.Warning);
            return;
        }
        StoreForm();
        string output = _outputOverride ?? project.Output(_current);
        string checkpoint = Path.Combine(output, _current == "advanced" ? "" : _current, "latest.pt");
        bool resume = _runMode.SelectedIndex == 1;
        if (resume && operation == "train" && !File.Exists(checkpoint))
        {
            _shell.Report("Resume requires an existing checkpoint at: " + checkpoint, InfoBarSeverity.Warning);
            return;
        }
        if (!resume && operation == "train" && File.Exists(checkpoint))
        {
            var dialog = new ContentDialog {
                Title = "Existing checkpoint",
                Content = "Starting a new run may replace existing best/latest checkpoints. Resume instead if you need the current optimizer and model state.",
                PrimaryButtonText = "Start new run", CloseButtonText = "Cancel",
                XamlRoot = XamlRoot
            };
            if (await dialog.ShowAsync() != ContentDialogResult.Primary) return;
        }

        var values = new Dictionary<string, string>(_remembered[_current]);
        // An existing checkpoint controls its own vocabulary.
        if (resume && operation == "train")
        {
            values.Remove("init-checkpoint");
            if (_current == "advanced") values.Remove("init-mode");
            values.Remove("keys");
        }
        var activeFlags = _rememberedFlags[_current].Where(kv => kv.Value)
            .Select(kv => kv.Key).ToList();
        if (operation == "prepare")
        {
            // Preprocessing is not training: send only options supported by the prepare operation.
            var allowed = _current == "mlp"
                ? new HashSet<string> { "detector", "weights", "confidence", "workers", "detect-batch", "keys" }
                : new HashSet<string> { "keys" };
            foreach (var key in values.Keys.Where(key => !allowed.Contains(key)).ToArray())
                values.Remove(key);
            activeFlags.Clear();
        }
        if (resume && operation == "train") activeFlags.Add("resume");
        if (operation != "train") activeFlags.Remove("resume");
        if (_current == "advanced" && resume) activeFlags.Remove("pretrained");
        if (_current == "mlp") {
            activeFlags.Remove("force");
            if (operation == "prepare" && rebuild) activeFlags.Add("force");
        }
        try
        {
            _running = true; UpdateActions();
            _previewPaths.Clear(); _detectionPreviews.Children.Clear(); _preview.Children.Clear();
            _logs.Text = ""; _accuracy.Text = "Validation accuracy: —"; _elapsed.Text = "Elapsed: —"; _epochSummary.Text = "No epoch completed";
            _status.Text = "Launching";
            _phase.Text = operation == "prepare" ? "Initializing preprocessing…" : "Initializing training…";
            _progress.Text = "Waiting for progress";
            _points.Clear();
            DrawChart();
            await _shell.SendAsync("train_start", new {
                approach = _current, operation, dataset = _datasetOverride ?? project.Recordings, output,
                options = values, flags = activeFlags
            });
            _latest.Text = operation == "prepare" ? "Preprocessing requested" : "Training requested";
        }
        catch (Exception ex) { _running = false; UpdateActions(); _status.Text = "Failed to launch"; _phase.Text = ex.Message; _shell.Report(ex.Message, InfoBarSeverity.Error); }
    }

    private void UpdateActions()
    {
        foreach (var panel in _configurationPanels)
            panel.Visibility = !_running && (Equals(panel.Tag, "student-always") || Equals(panel.Tag, "student-preprocess"))
                ? Visibility.Visible : Visibility.Collapsed;
        foreach (var panel in _dashboardPanels)
            panel.Visibility = Equals(panel.Tag, "student-result") && (_running || _logs.Text.Length > 0)
                ? Visibility.Visible : Visibility.Collapsed;
        if (_statusPanel is not null) _statusPanel.Visibility = _running || _logs.Text.Length > 0 ? Visibility.Visible : Visibility.Collapsed;
        if (_presetsPanel is not null) _presetsPanel.Visibility = !_running && _current == "mlp" ? Visibility.Visible : Visibility.Collapsed;
        if (_startButton is not null) { _startButton.IsEnabled = false; _startButton.Visibility = Visibility.Collapsed; }
        if (_prepareButton is not null) { _prepareButton.IsEnabled = !_running && _current != "advanced"; _prepareButton.Visibility = _current != "advanced" && !_running ? Visibility.Visible : Visibility.Collapsed; }
        if (_rebuildButton is not null) { _rebuildButton.IsEnabled = !_running && _current != "advanced"; _rebuildButton.Visibility = _rebuildButton.IsEnabled ? Visibility.Visible : Visibility.Collapsed; }
        if (_stopButton is not null) { _stopButton.IsEnabled = _running; _stopButton.Visibility = _running ? Visibility.Visible : Visibility.Collapsed; }
    }

    private async Task StopAsync()
    {
        try { await _shell.SendAsync("train_stop"); }
        catch (Exception ex) { _shell.Report(ex.Message, InfoBarSeverity.Error); }
    }

    public void Receive(JsonObject message)
    {
        if (message["status"] is { } text) _status.Text = text.ToString();
        if (Ui.Value(message["stage"], "") is "exited" or "error") { _running = false; UpdateActions(); _phase.Text = _status.Text; }
        if (message["pid"] is not null) _workerInfo.Text = "Worker PID: " + Ui.Value(message["pid"]);
        if (message["line"] is { } line)
        {
            _logs.Text += line + Environment.NewLine;
            if (_logs.Text.Length > 30000) _logs.Text = _logs.Text[^25000..];
        }
        string kind = Ui.Value(message["kind"], "");
        if (message["data"] is not JsonObject data) return;
        if (kind == "prepared") {
            _cache.Text = $"Cache ready: {Ui.Value(data["frames"])} frames · {Ui.Value(data["features"])} features";
            _progress.Text = "100%"; _phase.Text = "Preprocessing completed";
        }
        else if (kind == "info" || kind == "done") {
            _phase.Text = Ui.Value(data["message"], _phase.Text);
        }
        else if (kind == "progress")
        {
            if (data["completed"] is not null && data["total"] is not null) {
                double completed = Ui.Number(data["completed"]), total = Ui.Number(data["total"]);
                _status.Text = "Preprocessing";
                _elapsed.Text = $"Elapsed: {Ui.Number(data["elapsed"]):F1} s";
                _phase.Text = $"{completed:0} / {total:0} frames · {Ui.Number(data["fps"]):F1} FPS";
                _progress.Text = total > 0 ? $"{100 * completed / total:F1}%" : "Preparing";
                return;
            }
            _status.Text = "Training";
            _phase.Text = "Epoch " + Ui.Value(data["epoch"]) + " · " +
                          Ui.Value(data["phase"]) + " · " + Ui.Value(data["percent"], "0") + "%";
            _progress.Text = Math.Clamp(Ui.Number(data["percent"]), 0, 100).ToString("F1") + "%";
        }
        else if (kind == "epoch")
        {
            if (data["accuracy"] is not null) _accuracy.Text = $"Validation accuracy: {100 * Ui.Number(data["accuracy"]):F1}%";
            int epoch = Ui.Integer(data["epoch"]);
            double train = Ui.Number(data["train_loss"], double.NaN);
            double validation = Ui.Number(data["val_loss"], double.NaN);
            if (epoch > 0 && double.IsFinite(train) && double.IsFinite(validation))
            {
                _points.RemoveAll(p => p.epoch == epoch);
                _points.Add((epoch, train, validation));
                _points.Sort((a, b) => a.epoch.CompareTo(b.epoch));
                DrawChart();
                _latest.Text = "Epoch " + epoch + " · Train " + train.ToString("G5", CultureInfo.InvariantCulture) +
                               " · Validation " + validation.ToString("G5", CultureInfo.InvariantCulture);
            }
            _phase.Text = "Epoch " + epoch + " completed";
            _epochSummary.Text = $"Epoch {epoch} / {Ui.Value(data["total"])}";
        }
        else if (kind is "preview" or "prediction_preview") {
            string path = Ui.Value(data["path"], "");
            if (path.Length > 0) AddImagePreview(path, kind == "preview");
            else SetPreview(data);
        }
    }

    private void AddImagePreview(string path, bool detection)
    {
        if (!File.Exists(path) || !_previewPaths.Add(path)) return;
        try {
            var image = new Image { Width = 180, Height = 110, Stretch = Stretch.Uniform, Source = new Microsoft.UI.Xaml.Media.Imaging.BitmapImage(new Uri(Path.GetFullPath(path))) };
            var button = new Button { Content = image, Padding = new Thickness(0) };
            button.Click += async (_, _) => {
                var full = new Image { Source = new Microsoft.UI.Xaml.Media.Imaging.BitmapImage(new Uri(Path.GetFullPath(path))), Stretch = Stretch.Uniform, MaxHeight = 650 };
                var dialog = new ContentDialog { Title = "Prediction preview", Content = full, CloseButtonText = "Close", XamlRoot = XamlRoot };
                await dialog.ShowAsync();
            };
            if (detection) _detectionPreviews.Children.Add(button);
            else { _preview.Children.Clear(); _preview.Children.Add(button); }
        } catch (Exception ex) { App.Log("Preview: " + ex.Message); }
    }

    private void SetPreview(JsonObject obj)
    {
        _preview.Children.Clear();
        foreach (string key in new[] { "input", "predicted", "difference" })
        {
            string file = Ui.Value(obj[key], "");
            if (file.Length == 0 || !File.Exists(file)) continue;
            try
            {
                var image = new Image {
                    Width = 170, Height = 135, Stretch = Stretch.Uniform,
                    Source = new Microsoft.UI.Xaml.Media.Imaging.BitmapImage(new Uri(Path.GetFullPath(file)))
                };
                _preview.Children.Add(new StackPanel {
                    Spacing = 6, Children = { Ui.Text(key, 13, true), image }
                });
            }
            catch (Exception) { }
        }
    }

    private void DrawChart() => WorkspaceCharts.Loss(_chart,_points);
}
