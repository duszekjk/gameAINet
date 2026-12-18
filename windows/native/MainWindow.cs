using System.Text.Json.Nodes;
using Microsoft.UI;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Media;
using Windows.Graphics;
using Windows.Storage.Pickers;

namespace GameAINet.Native;

public sealed record GameWindow(long Hwnd, string Title)
{
    public override string ToString() => Title + "  [" + Hwnd + "]";
}

public sealed class MainWindow : Window
{
    private readonly PythonBridge? _bridge;
    private readonly ProjectManager _projects = new();
    private readonly StackPanel _navigation = new() { Spacing = 4, Width = 174, Padding = new Thickness(10) };
    private readonly ComboBox _projectChoice = new() { MinWidth = 210, MaxWidth = 380 };
    private readonly ComboBox _windowChoice = new() { MinWidth = 230, MaxWidth = 400 };
    private readonly ComboBox _approachChoice = Ui.Choice(new[] {
        "Vision + controls (advanced)", "Vision + controls (simple)", "YOLO boxes → MLP" });
    private readonly TextBlock _notice = Ui.Text("");
    private readonly StackPanel _noticePanel = Ui.Stack(4);
    private readonly ContentControl _page = new();
    private readonly Dictionary<string, Button> _navButtons = new();
    private readonly Image _workspaceBackground = new() { Stretch = Stretch.UniformToFill, Opacity = 1, IsHitTestVisible = false };
    private string? _backgroundFile;
    private bool _backgroundIsDefault;
    private int _backgroundVersion;

    private string? _backgroundRoot;
    private bool _backgroundLoading;
    internal async Task RefreshBackgroundAsync()
    {
        var root = ActiveProject?.Recordings;
        if (_backgroundRoot != root) {
            _backgroundRoot = root;
            ++_backgroundVersion;
            _backgroundFile = null;
            _backgroundIsDefault = false;
            _workspaceBackground.Source = null;
            _backgroundLoading = false;
        }
        if ((_backgroundFile is not null && !_backgroundIsDefault) || _backgroundLoading) return;
        int version = _backgroundVersion;
        _backgroundLoading = true;
        try {
            var file = root is not null && Directory.Exists(root)
                ? await Task.Run(() => Directory.EnumerateFiles(root, "frames.csv", SearchOption.AllDirectories)
                .OrderBy(x => x, StringComparer.OrdinalIgnoreCase)
                .SelectMany(csv => {
                    var session = System.IO.Path.GetDirectoryName(csv)!;
                    var frames = System.IO.Path.Combine(session, "frames");
                    return Directory.EnumerateFiles(Directory.Exists(frames) ? frames : session)
                        .Where(f => new[] { ".jpg", ".jpeg", ".png" }.Contains(System.IO.Path.GetExtension(f), StringComparer.OrdinalIgnoreCase))
                        .OrderBy(f => f, StringComparer.OrdinalIgnoreCase).Take(1);
                }).FirstOrDefault())
                : null;
            if (version != _backgroundVersion) return;
            if (file is null) {
                if (_backgroundIsDefault) return; // Check again on subsequent refreshes for newly recorded frames.
                file = System.IO.Path.Combine(AppContext.BaseDirectory, "default-gameplay.jpg");
                if (!File.Exists(file)) return;
            }

            var storageFile = await global::Windows.Storage.StorageFile.GetFileFromPathAsync(file);
            using var stream = await storageFile.OpenAsync(global::Windows.Storage.FileAccessMode.Read);
            var decoder = await global::Windows.Graphics.Imaging.BitmapDecoder.CreateAsync(stream);
            uint width = Math.Min(1280u, decoder.PixelWidth);
            uint height = Math.Max(1u, (uint)Math.Round((double)decoder.PixelHeight * width / decoder.PixelWidth));
            var transform = new global::Windows.Graphics.Imaging.BitmapTransform { ScaledWidth = width, ScaledHeight = height };
            var pixels = await decoder.GetPixelDataAsync(global::Windows.Graphics.Imaging.BitmapPixelFormat.Bgra8, global::Windows.Graphics.Imaging.BitmapAlphaMode.Premultiplied, transform, global::Windows.Graphics.Imaging.ExifOrientationMode.IgnoreExifOrientation, global::Windows.Graphics.Imaging.ColorManagementMode.ColorManageToSRgb);
            var bytes = pixels.DetachPixelData();
            for (int i = 0; i + 3 < bytes.Length; i += 4) {
                double gray = .0722 * bytes[i] + .7152 * bytes[i+1] + .2126 * bytes[i+2];
                for (int c = 0; c < 3; c++)
                    bytes[i+c] = (byte)Math.Clamp(Math.Round(gray + 1.3 * (bytes[i+c] - gray)), 0, bytes[i+3]);
            }
            var bitmap = new Microsoft.UI.Xaml.Media.Imaging.WriteableBitmap((int)width, (int)height);
            using (var destination = System.Runtime.InteropServices.WindowsRuntime.WindowsRuntimeBufferExtensions.AsStream(bitmap.PixelBuffer))
                destination.Write(bytes, 0, bytes.Length);
            bitmap.Invalidate();
            if (version != _backgroundVersion) return;
            _workspaceBackground.Source = bitmap;
            _backgroundFile = file;
            _backgroundIsDefault = string.Equals(file, System.IO.Path.Combine(AppContext.BaseDirectory, "default-gameplay.jpg"), StringComparison.OrdinalIgnoreCase);
        } catch (Exception ex) { App.Log("Workspace background: " + ex.Message); }
        finally { if (version == _backgroundVersion) _backgroundLoading = false; }
    }

    private void SelectNavigation(string tag)
    {
        DispatcherQueue.TryEnqueue(()=> { if(_page.Content is DependencyObject current) Ui.ApplyAccent(current,tag); });
        foreach (var pair in _navButtons) {
            pair.Value.FontWeight = pair.Key == tag ? Microsoft.UI.Text.FontWeights.SemiBold : Microsoft.UI.Text.FontWeights.Normal;
            pair.Value.Background = new SolidColorBrush(global::Windows.UI.Color.FromArgb(pair.Key == tag ? (byte)230 : (byte)0, 230, 120, 35));
        }
    }
    private readonly RecordingPage _recording;
    private readonly TrainingPage _training;
    private readonly PlayPage _play;
    private readonly AnalysisPage _analysis;
    private string? _initializationError;
    private bool _refreshingProjects;
    private bool _restoringApproach;
    private int _windowRefreshVersion;
    private string _selectedPage = "recording";
    private bool _refreshingWindows;
    private string? _preferredWindowTitle;
    private string? WindowPreferencePath => ActiveProject is { } p ? Path.Combine(p.Root, "windows-capture-target.json") : null;

    private void LoadWindowPreference()
    {
        _preferredWindowTitle = null;
        try { if (WindowPreferencePath is { } path && File.Exists(path)) _preferredWindowTitle = System.Text.Json.JsonSerializer.Deserialize<string>(File.ReadAllText(path)); }
        catch (Exception ex) { App.Log("Window preference read: " + ex.Message); }
    }

    private void SaveWindowPreference()
    {
        if (_refreshingWindows || SelectedWindow is not { } selected || WindowPreferencePath is not { } path) return;
        _preferredWindowTitle = selected.Title;
        try { File.WriteAllText(path, System.Text.Json.JsonSerializer.Serialize(selected.Title)); }
        catch (Exception ex) { App.Log("Window preference write: " + ex.Message); }
    }

    public GameProject? ActiveProject => _projects.Active;
    private readonly List<GameWindow> _windows = new();
    public GameWindow? SelectedWindow => _windowChoice.SelectedIndex >= 0 && _windowChoice.SelectedIndex < _windows.Count ? _windows[_windowChoice.SelectedIndex] : null;
    public string Approach => _approachChoice.SelectedIndex switch {
        1 => "simple", 2 => "mlp", _ => "advanced"
    };

    public MainWindow()
    {
        App.KnowledgePickerWindow = this;

        Title = "GameAINet";
        try
        {
            if (Environment.GetEnvironmentVariable("GAMEAINET_NO_BACKEND") == "1") throw new InvalidOperationException("Backend disabled for diagnostic");
            _bridge = new PythonBridge();
            _bridge.EventReceived += message =>
                DispatcherQueue.TryEnqueue(() => Receive(message));
        }
        catch (Exception ex) { _initializationError = ex.Message; }

        _recording = new RecordingPage(this);
        _training = new TrainingPage(this);
        _play = new PlayPage(this);
        _analysis = new AnalysisPage(this);

        BuildShell();
        AppWindow.Resize(new SizeInt32(1240, 850));
        Closed += (_, _) => { _bridge?.Dispose(); };

        if (Environment.GetEnvironmentVariable("GAMEAINET_NO_REFRESH") == "1") return;
        RefreshProjects();
        if (_initializationError is not null)
            Report("Python bridge unavailable: " + _initializationError, InfoBarSeverity.Error);

    }

    internal UIElement CreateApproachPanel() => CreateTrainingApproachPanel(null);

    internal UIElement CreateTrainingApproachPanel(ComboBox? runMode)
    {
        var choice = Ui.Choice(new[] { "Advanced Vision", "Single-frame Vision", "YOLO + MLP" });
        choice.SelectedIndex = _approachChoice.SelectedIndex;
        choice.SelectionChanged += (_,_) => { if (choice.SelectedIndex >= 0 && _approachChoice.SelectedIndex != choice.SelectedIndex) _approachChoice.SelectedIndex = choice.SelectedIndex; };
        _approachChoice.SelectionChanged += (_,_) => choice.SelectedIndex = _approachChoice.SelectedIndex;
        return Ui.Sized(runMode is null ? Ui.Section("Training approach", Ui.InlineField("Approach", choice)) : Ui.Section("Training approach", Ui.InlineField("Approach", choice), runMode), 1);
    }

    internal UIElement CreateWindowSelector()
    {
        var choice = Ui.Choice(Array.Empty<string>(), -1);
        choice.PlaceholderText = "Choose a source";
        bool syncing = false;
        void Sync() { syncing = true; choice.Items.Clear(); foreach (var item in _windowChoice.Items) choice.Items.Add(item.ToString()); choice.SelectedIndex = _windowChoice.SelectedIndex; syncing = false; }
        choice.Loaded += (_,_) => Sync();
        _windowChoice.SelectionChanged += (_,_) => Sync();
        choice.SelectionChanged += (_,_) => { if (!syncing && choice.SelectedIndex >= 0) _windowChoice.SelectedIndex = choice.SelectedIndex; };
        var row = new Grid { ColumnSpacing = 3 };
        row.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        row.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        var refresh = Ui.Button("↻", async (_,_) => { await RefreshWindowsAsync(); Sync(); });
        refresh.Padding = new Thickness(4,0,4,0); refresh.MinHeight = 20; refresh.Height = 20;
        row.Children.Add(choice); Grid.SetColumn(refresh,1); row.Children.Add(refresh); return row;
    }

    internal UIElement CreateCapturePanel()
    {
        return Ui.Sized(Ui.Section("Capture source", Ui.InlineField("Area", Ui.Text("Selected window", 12)), Ui.InlineField("Window", CreateWindowSelector())), 1);
    }

    private void BuildShell()
    {
        var root = new Grid { Background = new SolidColorBrush(Colors.White) };
        void ApplyBackgroundTheme() => root.Background = new SolidColorBrush(root.ActualTheme == ElementTheme.Dark ? Colors.Black : Colors.White);
        root.Loaded += (_,_) => ApplyBackgroundTheme();
        root.ActualThemeChanged += (_,_) => ApplyBackgroundTheme();
        root.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });
        root.RowDefinitions.Add(new RowDefinition { Height = new GridLength(1, GridUnitType.Star) });
        _noticePanel.Margin = new Thickness(12, 8, 12, 4);
        _noticePanel.Visibility = Visibility.Collapsed;
        _noticePanel.Children.Add(_notice);
        _noticePanel.Children.Add(Ui.Button("Dismiss", (_, _) => _noticePanel.Visibility = Visibility.Collapsed));
        root.Children.Add(_noticePanel);

        _navigation.Children.Add(Ui.Text("GameAINet", 20, true));
        _navigation.Children.Add(Ui.Text("Workspace", 12, true));
        var search = new TextBox { PlaceholderText = "Search current view", Width = 240, HorizontalAlignment = HorizontalAlignment.Right };
        void AddPage(string caption, string tag, string glyph) {
            var button = Ui.Button(caption, (_, _) => {
                if (ActiveProject is null && tag != "education") { ShowWelcome(); return; }
                App.Log("Navigate: " + tag);
                try {
                if (tag == "training") { _training.RefreshProject(); _training.ChangeApproach(Approach); }
                if (tag != "recording" && tag != "training" && tag != "play") _analysis.ChangeSection(tag);
                _page.Content = tag switch {
                    "recording" => _recording, "training" => _training, "play" => _play, _ => _analysis
                };
                if (tag == "play") { _play.RefreshProject(); _play.ChangeApproach(Approach); }
                _selectedPage = tag;
                search.Text = "";
                SelectNavigation(tag);
                App.Log("Navigation completed: " + tag);
                } catch (Exception ex) { App.Log(ex.ToString()); Report(ex.Message, InfoBarSeverity.Error); }
            });
            button.Content = new StackPanel { Orientation = Orientation.Horizontal, Spacing = 9, Children = { new FontIcon { Glyph = glyph, FontSize = 16, Foreground = new SolidColorBrush(Ui.Accent(tag)) }, Ui.Text(caption, 13) } };
            button.HorizontalContentAlignment = HorizontalAlignment.Left;
            button.HorizontalAlignment = HorizontalAlignment.Stretch;
            _navButtons[tag] = button;
            _navigation.Children.Add(button);
        }
        AddPage("Recording", "recording", "\uE7C8");
        AddPage("Training", "training", "\uE9D9");
        AddPage("Play", "play", "\uE768");
        _navigation.Children.Add(Ui.Text("Analysis", 12, true));
        AddPage("Benchmark", "benchmark", "\uE9D2");
        AddPage("Experiments", "experiments", "\uE9F5");
        AddPage("Architecture", "architecture", "\uE8A9");
        AddPage("AI Knowledge Base", "education", "\uE82D");

        var mainPanel = new Grid();
        mainPanel.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });
        mainPanel.RowDefinitions.Add(new RowDefinition { Height = new GridLength(1, GridUnitType.Star) });
        var toolbar = Ui.Stack(4);
        toolbar.Margin = new Thickness(18, 8, 18, 0);
        toolbar.Children.Add(search);
        search.TextChanged += (_,_) => { void FilterTree(DependencyObject node) { if (node is WorkspaceMosaic mosaic) { mosaic.Filter(search.Text); return; } for (int i=0;i<VisualTreeHelper.GetChildrenCount(node);i++) FilterTree(VisualTreeHelper.GetChild(node,i)); } if (_page.Content is DependencyObject current) FilterTree(current); };

        var projects = Ui.Row(
            Ui.Text("Project", 15, true), _projectChoice,
            Ui.Button("New…", async (_, _) => await NewProjectAsync()),
            Ui.Button("Open…", async (_, _) => await OpenProjectAsync()),
            Ui.Button("Rename…", async (_, _) => await RenameProjectAsync()),
            Ui.Button("Remove from list", (_, _) => RemoveProject())
        );
        _projectChoice.SelectionChanged += (_, _) => {
            if (!_refreshingProjects && _projectChoice.SelectedIndex >= 0 && _projectChoice.SelectedIndex < _projects.Projects.Count)
            {
                _projects.Select(_projects.Projects[_projectChoice.SelectedIndex]);
                UpdateProject();
            }
        };


        var model = Ui.Row(
            Ui.Field("Training approach", _approachChoice),
            Ui.Field("Selected game window", _windowChoice),
            Ui.Button("Refresh windows", async (_, _) => await RefreshWindowsAsync()));
        _approachChoice.MinWidth = 260;
        _approachChoice.SelectionChanged += (_, _) => {
            if (_restoringApproach) return;
            if (ActiveProject is { } p) { try { File.WriteAllText(System.IO.Path.Combine(p.Root, "windows-approach.txt"), Approach); } catch (Exception ex) { App.Log(ex.Message); } }
            if (_selectedPage == "training") _training.ChangeApproach(Approach);
            if (_selectedPage == "play") _play.ChangeApproach(Approach);
        };
        _windowChoice.SelectionChanged += (_, _) => SaveWindowPreference();
        var settings = new WorkspaceMosaic { Margin = new Thickness(18) };
        settings.Children.Add(Ui.Section("Project", projects));
        settings.Children.Add(Ui.Section("Capture and model", model));
        var settingsView = new ScrollViewer { Content = settings };
        var settingsButton = Ui.Button("Workspace settings", (_, _) => { _selectedPage = "settings"; _page.Content = settingsView; SelectNavigation("settings"); });
        _navButtons["settings"] = settingsButton;
        _navigation.Children.Add(settingsButton);
        toolbar.Visibility = Visibility.Visible;
        Grid.SetRow(toolbar, 0);
        mainPanel.Children.Add(toolbar);

        _page.HorizontalContentAlignment = HorizontalAlignment.Stretch;
        _page.VerticalContentAlignment = VerticalAlignment.Stretch;
        Grid.SetRow(_page, 1);
        mainPanel.Children.Add(_page);
        var testPage = Environment.GetEnvironmentVariable("GAMEAINET_TEST_PAGE");
        _page.Content = testPage switch {
            "shell" => new TextBlock { Text = "Shell diagnostic", FontSize = 24 },
            "training" => _training,
            "play" => _play,
            "analysis" => _analysis,
            _ => _recording
        };
        var workspace = new Grid();
        workspace.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        workspace.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        var sidebar = Ui.Card(_navigation);
        sidebar.Margin = new Thickness(10,10,0,10);
        workspace.Children.Add(sidebar);
        Grid.SetColumn(mainPanel, 1);
        workspace.Children.Add(mainPanel);
        Grid.SetRow(workspace, 1);
        Grid.SetRow(_workspaceBackground, 1);
        root.Children.Insert(0, _workspaceBackground);
        root.Children.Add(workspace);
        Content = root;
    }

    private static NavigationViewItem Nav(string caption, Symbol symbol, string tag) =>
        new() { Content = caption, Icon = new SymbolIcon(symbol), Tag = tag };

    public async Task<JsonObject> SendAsync(string command, object? arguments = null)
    {
        if (_bridge is null)
            throw new InvalidOperationException(_initializationError ?? "Python is not available");
        return await _bridge.RequestAsync(command, arguments);
    }

    private void Receive(JsonObject message)
    {
        switch (Ui.Value(message["topic"]))
        {
            case "shortcut":
                if (_selectedPage == "play") _play.Receive(new JsonObject { ["stage"] = "request_start" });
                else if (_selectedPage == "recording") _recording.Receive(new JsonObject { ["stage"] = "request_start" });
                break;
            case "recording": _recording.Receive(message); break;
            case "training": _training.Receive(message); break;
            case "play": _play.Receive(message); break;
            case "analysis": _analysis.Receive(message); break;
            case "utility": _recording.Receive(message); break;
            case "bridge": Report(Ui.Value(message["status"]), InfoBarSeverity.Warning); break;
        }
    }

    public void Report(string message, InfoBarSeverity severity = InfoBarSeverity.Informational)
    {
        App.Log(severity + ": " + message);
        _notice.Text = severity + ": " + message;
        _noticePanel.Visibility = Visibility.Visible;
    }

    public async Task<string?> PickFolderAsync()
    {
        var picker = new FolderPicker { SuggestedStartLocation = PickerLocationId.DocumentsLibrary };
        picker.FileTypeFilter.Add("*");
        WinRT.Interop.InitializeWithWindow.Initialize(picker, WinRT.Interop.WindowNative.GetWindowHandle(this));
        var selected = await picker.PickSingleFolderAsync();
        return selected?.Path;
    }

    public async Task<string?> PickCheckpointAsync()
    {
        var picker = new FileOpenPicker { SuggestedStartLocation = PickerLocationId.DocumentsLibrary };
        picker.FileTypeFilter.Add(".pt");
        WinRT.Interop.InitializeWithWindow.Initialize(picker, WinRT.Interop.WindowNative.GetWindowHandle(this));
        return (await picker.PickSingleFileAsync())?.Path;
    }

    private async Task RefreshWindowsAsync()
    {
        int version = ++_windowRefreshVersion;
        try
        {
            var response = await SendAsync("list_windows");
            if (version != _windowRefreshVersion) return;
            long? selected = SelectedWindow?.Hwnd;
            _refreshingWindows = true;
            _windowChoice.Items.Clear();
            _windows.Clear();
            if (response["windows"] is JsonArray windows)
                foreach (var window in windows.OfType<JsonObject>())
                {
                    var candidate = new GameWindow((long)Ui.Number(window["hwnd"]), Ui.Value(window["title"]));
                    if (candidate.Title.StartsWith("GameAINet", StringComparison.OrdinalIgnoreCase) || candidate.Hwnd == WinRT.Interop.WindowNative.GetWindowHandle(this).ToInt64()) continue;
                    _windows.Add(candidate);
                    _windowChoice.Items.Add(candidate.ToString());
                }
            int index = selected is not null ? _windows.FindIndex(w => w.Hwnd == selected && w.Title == _preferredWindowTitle) : -1;
            if (index < 0 && _preferredWindowTitle is not null) {
                var matches = _windows.Select((w, i) => (w, i)).Where(x => string.Equals(x.w.Title, _preferredWindowTitle, StringComparison.OrdinalIgnoreCase)).ToList();
                if (matches.Count == 1) index = matches[0].i;
            }
            _windowChoice.SelectedIndex = index;
        }
        catch (Exception ex) { Report(ex.Message, InfoBarSeverity.Error); }
        finally { _refreshingWindows = false; }
    }

    private void RefreshProjects()
    {
        string? active = _projects.Active?.Root;
        _refreshingProjects = true;
        _projectChoice.Items.Clear();
        foreach (var project in _projects.Projects) _projectChoice.Items.Add(project.Name);
        _projectChoice.SelectedIndex = _projects.Projects.FindIndex(p => p.Root == active);
        _refreshingProjects = false;
        UpdateProject();
    }

    private void UpdateProject()
    {
        _ = RefreshBackgroundAsync();
        LoadWindowPreference();
        _restoringApproach = true;
        try {
            string? path = ActiveProject is { } p ? System.IO.Path.Combine(p.Root, "windows-approach.txt") : null;
            string mode = path is not null && File.Exists(path) ? File.ReadAllText(path).Trim() : "advanced";
            _approachChoice.SelectedIndex = mode switch { "simple" => 1, "mlp" => 2, _ => 0 };
        } catch (Exception ex) { App.Log(ex.Message); } finally { _restoringApproach = false; }
        _refreshingWindows = true;
        try { _windowChoice.SelectedIndex = -1; } finally { _refreshingWindows = false; }
        if (_bridge is not null) _ = RefreshWindowsAsync();
        if (ActiveProject is null) { ShowWelcome(); }
        else {
            try {
                _recording.RefreshProject();
                if (_selectedPage == "training") { _training.RefreshProject(); _training.ChangeApproach(Approach); _page.Content = _training; }
                else if (_selectedPage == "play") { _play.RefreshProject(); _play.ChangeApproach(Approach); _page.Content = _play; }
                else if (_selectedPage == "recording") _page.Content = _recording;
                else if (_selectedPage != "settings") { _analysis.ChangeSection(_selectedPage); _page.Content = _analysis; }
                SelectNavigation(_selectedPage);
            } catch (Exception ex) { App.Log(ex.ToString()); Report(ex.Message, InfoBarSeverity.Error); }
        }
        Title = "GameAINet — " + (ActiveProject?.Name ?? "No project");
    }

    private void ShowWelcome()
    {
        var panel = Ui.Stack(16);
        panel.Margin = new Thickness(32);
        panel.Children.Add(Ui.Text("Welcome to GameAINet", 28, true));
        panel.Children.Add(Ui.Text("Create or open a project before recording gameplay, training models or playing with AI."));
        panel.Children.Add(Ui.Button("Create new project", async (_, _) => await NewProjectAsync()));
        panel.Children.Add(Ui.Button("Open existing project", async (_, _) => await OpenProjectAsync()));
        panel.Children.Add(Ui.Button("AI Knowledge Base", (_,_) => { _analysis.ChangeSection("education"); _page.Content = _analysis; _selectedPage = "education"; SelectNavigation("education"); }));
        _page.Content = panel;
    }

    private async Task NewProjectAsync()
    {
        var parentBox = Ui.Entry(Environment.GetFolderPath(Environment.SpecialFolder.MyDocuments));
        var nameBox = Ui.Entry("", "Project name");
        var form = Ui.Stack(10);
        form.Children.Add(Ui.Field("Project name", nameBox));
        form.Children.Add(Ui.Field("Parent folder (created if missing)", parentBox));
        form.Children.Add(Ui.Button("Browse parent folder…", async (_,_) => { var folder = await PickFolderAsync(); if (folder is not null) parentBox.Text = folder; }));
        var dialog = new ContentDialog {
            Title = "New GameAINet project", Content = form,
            PrimaryButtonText = "Create", CloseButtonText = "Cancel",
            XamlRoot = (Content as FrameworkElement)?.XamlRoot
        };
        if (await dialog.ShowAsync() != ContentDialogResult.Primary) return;
        try { string parent = System.IO.Path.GetFullPath(parentBox.Text.Trim()); Directory.CreateDirectory(parent); _projects.Create(parent, nameBox.Text); RefreshProjects(); }
        catch (Exception ex) { Report(ex.Message, InfoBarSeverity.Error); }
    }

    private async Task OpenProjectAsync()
    {
        string? folder = await PickFolderAsync();
        if (folder is null) return;
        try { _projects.Open(folder); RefreshProjects(); }
        catch (Exception ex) { Report(ex.Message, InfoBarSeverity.Error); }
    }

    private async Task RenameProjectAsync()
    {
        if (ActiveProject is not { } project) return;
        var name = Ui.Entry(project.Name);
        var dialog = new ContentDialog {
            Title = "Rename project", Content = name,
            PrimaryButtonText = "Save", CloseButtonText = "Cancel",
            XamlRoot = (Content as FrameworkElement)?.XamlRoot
        };
        if (await dialog.ShowAsync() != ContentDialogResult.Primary) return;
        try { _projects.Rename(project, name.Text); RefreshProjects(); }
        catch (Exception ex) { Report(ex.Message, InfoBarSeverity.Error); }
    }

    private void RemoveProject()
    {
        if (ActiveProject is not { } project) return;
        _projects.RemoveFromRecent(project);
        RefreshProjects();
    }
}