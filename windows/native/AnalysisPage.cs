using Path = System.IO.Path;
using System.Globalization;
using System.Text;
using System.Text.Json.Nodes;
using Microsoft.UI;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Media;
using Microsoft.UI.Xaml.Media.Imaging;
using Microsoft.UI.Xaml.Shapes;
using Windows.Foundation;

namespace GameAINet.Native;

public sealed class AnalysisPage : UserControl
{
    private readonly MainWindow _shell;
    private readonly WorkspaceMosaic _content = new();
    private string _section = "benchmark";
    private readonly TextBlock _benchmarkStatus = Ui.Text("Ready to benchmark pretrained detectors");
    private readonly TextBox _benchmarkCount = Ui.Entry("200");
    private readonly TextBox _benchmarkConfidence = Ui.Entry("0.25");
    private readonly WorkspaceMosaic _benchmarkOutput = new();
    private readonly TextBlock _benchmarkProgress = Ui.Text("0 / 0");
    private readonly TextBlock _analysisLog = Ui.Text("");
    private DateTimeOffset _lastReport;
    private bool _analysisRunning;
    private Button? _benchmarkStart, _benchmarkStop;
    private readonly TextBlock _architectureStatus = Ui.Text("Generate model graphs with torchview + Graphviz");
    private readonly StackPanel _architectureOutput = Ui.Stack(10);

    public AnalysisPage(MainWindow shell)
    {
        _shell = shell;
        _content.Margin = new Thickness(18);
        Content = new ScrollViewer {
            Content = _content,
            HorizontalScrollBarVisibility = ScrollBarVisibility.Disabled
        };
        ChangeSection("benchmark");
    }

    public void RefreshProject()
    {
        if (_section == "experiments") ShowExperiments();
        if (_section == "benchmark") ShowBenchmarkReport();
        if (_section == "architecture") ShowArchitecture();
    }

    public void ChangeSection(string section)
    {
        if (section is not ("benchmark" or "experiments" or "architecture" or "education"))
            return;
        _section = section;
        _content.Children.Clear();
        switch (section)
        {
            case "benchmark":
                _content.Children.Add(Ui.Text("Benchmark", 28, true));
                _content.Children.Add(Ui.Text("Evaluate frozen driving detectors on sampled recording frames."));
                var controls = Ui.Stack();
                controls.Children.Add(Ui.Row(
                    Ui.Field("Sampled frames", _benchmarkCount),
                    Ui.Field("Detection confidence", _benchmarkConfidence)));
                _benchmarkStart = Ui.Button("Start detector benchmark", async (_, _) => await BenchmarkAsync());
                _benchmarkStop = Ui.Button("Stop", async (_, _) => await StopAnalysisAsync());
                controls.Children.Add(Ui.Row(_benchmarkStart, _benchmarkStop));
                controls.Children.Add(_benchmarkProgress);
                SetAnalysisState(_analysisRunning);
                controls.Children.Add(_benchmarkStatus);
                _content.Children.Add(Ui.Card(controls));
                _content.Children.Add(Ui.Section("Detector comparison", _benchmarkOutput));
                _content.Children.Add(Ui.Section("Worker diagnostics", _analysisLog));
                ShowBenchmarkReport();
                break;
            case "experiments":
                _content.Children.Add(Ui.Text("Experiments", 28, true));
                _content.Children.Add(Ui.Text("Compare separately stored training/validation histories. Different objectives are not directly comparable."));
                ShowExperiments();
                break;
            case "architecture":
                _content.Children.Add(Ui.Text("Network architecture", 28, true));
                _content.Children.Add(Ui.Text("Trace the installed PyTorch architecture and baseline; the graphs are derived from executed operations."));
                _content.Children.Add(Ui.Row(
                    Ui.Button("Generate / refresh", async (_, _) => await ArchitectureAsync()),
                    _architectureStatus));
                _content.Children.Add(Ui.Section("Graph output", _architectureOutput));
                ShowArchitecture();
                break;
            case "education":
                _content.Children.Add(Ui.Text("AI Knowledge Base", 28, true));
                _content.Children.Add(Ui.Text("Concepts and educational notes from the shared repository."));
                ShowEducation();
                break;
        }
    }

    private void SetAnalysisState(bool running) {
        _analysisRunning = running;
        if (_benchmarkStart is not null) _benchmarkStart.IsEnabled = !running;
        if (_benchmarkStop is not null) _benchmarkStop.IsEnabled = running;
    }
    private async Task BenchmarkAsync()
    {
        if (_analysisRunning) return;
        if (_shell.ActiveProject is not { } project)
        {
            _shell.Report("Select a project to benchmark", InfoBarSeverity.Warning);
            return;
        }
        if (!int.TryParse(_benchmarkCount.Text, out int count) || count < 1 ||
            !double.TryParse(_benchmarkConfidence.Text, NumberStyles.Float,
                CultureInfo.InvariantCulture, out double confidence) ||
            confidence <= 0 || confidence > 1)
        {
            _shell.Report("Choose a positive frame count and confidence in (0, 1]", InfoBarSeverity.Warning);
            return;
        }
        try
        {
            SetAnalysisState(true); _analysisLog.Text = ""; _benchmarkStatus.Text = "Launching benchmark";
            await _shell.SendAsync("analysis_start", new {
                kind = "benchmark", dataset = project.Recordings,
                output = Path.Combine(project.Checkpoints, "benchmark"),
                count, confidence
            });
            _benchmarkStatus.Text = "Benchmark running";
        }
        catch (Exception ex) { SetAnalysisState(false); _shell.Report(ex.Message, InfoBarSeverity.Error); }
    }

    private async Task ArchitectureAsync()
    {
        try
        {
            await _shell.SendAsync("analysis_start", new {
                kind = "architecture",
                output = Path.Combine(Path.GetTempPath(), "GameAINetArchitecture")
            });
            _architectureStatus.Text = "Generating architecture diagrams...";
        }
        catch (Exception ex) { _shell.Report(ex.Message, InfoBarSeverity.Error); }
    }

    private async Task StopAnalysisAsync()
    {
        try { await _shell.SendAsync("analysis_stop"); }
        catch (Exception ex) { _shell.Report(ex.Message, InfoBarSeverity.Error); }
    }

    public void Receive(JsonObject message)
    {
        if (message["status"] is { } status)
        {
            _benchmarkStatus.Text = status.ToString();
            _architectureStatus.Text = status.ToString();
        }
        if (message["line"] is { } line) { _analysisLog.Text += line.ToString() + Environment.NewLine; if (_analysisLog.Text.Length > 8000) _analysisLog.Text = _analysisLog.Text[^8000..]; }
        string stage = Ui.Value(message["stage"], "");
        if (stage is "exited" or "error") SetAnalysisState(false);
        if (message["data"] is JsonObject d && Ui.Value(message["kind"], "") == "frame") _benchmarkProgress.Text = $"{Ui.Value(d["index"])} / {Ui.Value(d["total"])}";
        if ((Ui.Value(message["kind"], "") == "frame" && (DateTimeOffset.UtcNow - _lastReport).TotalSeconds > 1) || stage == "exited")
        {
            _lastReport = DateTimeOffset.UtcNow;
            if (_section == "benchmark") ShowBenchmarkReport();
            else if (_section == "architecture") ShowArchitecture();
        }
    }

    private void ShowBenchmarkReport()
    {
        _benchmarkOutput.Children.Clear();
        string? path = _shell.ActiveProject is { } project
            ? Path.Combine(project.Checkpoints, "benchmark") : null;
        if (path is null || !Directory.Exists(path))
        {
            _benchmarkOutput.Children.Add(Ui.Text("No benchmark results yet"));
            return;
        }
        var report = Directory.EnumerateFiles(path, "report.json", SearchOption.AllDirectories)
            .Select(name => new FileInfo(name)).OrderByDescending(f => f.LastWriteTimeUtc)
            .FirstOrDefault();
        if (report is null)
        {
            _benchmarkOutput.Children.Add(Ui.Text("No benchmark report yet"));
            return;
        }
        try
        {
            if (JsonNode.Parse(File.ReadAllText(report.FullName)) is not JsonObject data) return;
            _benchmarkOutput.Children.Add(Ui.Text("Sample " + Ui.Value(data["index"]) + " of " +
                                                  Ui.Value(data["total"])));
            if (data["stats"] is JsonObject stats)
                foreach (var model in stats.OrderBy(x => Ui.Number(x.Value?["mean_ms"], double.MaxValue)))
                {
                    if (model.Value is not JsonObject metrics) continue;
                    var panel = Ui.Stack(6);
                    panel.Children.Add(Ui.Text(model.Key,17,true));
                    panel.Children.Add(Ui.Text($"Mean: {Ui.Number(metrics["mean_ms"]):F1} ms · P95: {Ui.Number(metrics["p95_ms"]):F1} ms"));
                    panel.Children.Add(Ui.Text($"FPS: {Ui.Number(metrics["fps"]):F1}"));
                    string folder = Ui.Value(data["folder"], "");
                    foreach (string suffix in new[] { ".jpg", "_raw.jpg" }) {
                        string file = Path.Combine(folder, model.Key + suffix);
                        if (!File.Exists(file)) continue;
                        var image = new Image { Height = 180, Stretch = Stretch.Uniform, Source = new BitmapImage(new Uri(Path.GetFullPath(file))) };
                        var button = new Button { Content = image, Padding = new Thickness(0) };
                        button.Click += async (_,_) => await ShowImageAsync(file, model.Key + suffix);
                        panel.Children.Add(button);
                    }
                    var card = Ui.Card(panel); card.Tag = 1; _benchmarkOutput.Children.Add(card);
                }
            if (data["errors"] is JsonObject failures && failures.Count > 0)
                _benchmarkOutput.Children.Add(Ui.Text("Detector failures: " + failures.ToJsonString()));
        }
        catch (IOException ex) { _benchmarkOutput.Children.Add(Ui.Text(ex.Message)); }
        catch (System.Text.Json.JsonException) { _benchmarkOutput.Children.Add(Ui.Text("Invalid benchmark report")); }
    }

    private async Task ShowImageAsync(string path, string title) {
        var image = new Image { Source = new BitmapImage(new Uri(Path.GetFullPath(path))), Stretch = Stretch.Uniform, MaxHeight = 720 };
        var scroll = new ScrollViewer { Content = image, ZoomMode = ZoomMode.Enabled, MinZoomFactor = 1, MaxZoomFactor = 8, HorizontalScrollBarVisibility = ScrollBarVisibility.Auto };
        await new ContentDialog { Title = title, Content = scroll, CloseButtonText = "Close", XamlRoot = XamlRoot }.ShowAsync();
    }

    private void ShowExperiments()
    {
        // Preserve the overview header created in ChangeSection.
        while (_content.Children.Count > 2) _content.Children.RemoveAt(2);
        if (_shell.ActiveProject is not { } project)
        {
            _content.Children.Add(Ui.Text("Select a project to view training history"));
            return;
        }
        foreach (var mode in new[] { "advanced", "simple", "mlp" })
        {
            string csv = project.Checkpoint(mode, "metrics.csv");
            if (mode == "advanced" && !File.Exists(csv))
                csv = Path.Combine(project.Checkpoints, "metrics.csv");
            var metrics = ReadMetrics(csv);
            var card = Ui.Stack(10);
            card.Children.Add(Ui.Text(mode switch {
                "simple" => "Simple vision classifier",
                "mlp" => "YOLO boxes → MLP",
                _ => "Advanced recurrent vision"
            }, 17, true));
            if (metrics.Count == 0) card.Children.Add(Ui.Text("No saved training history"));
            else
            {
                var last = metrics[^1];
                var best = metrics.Min(x => x.val);
                card.Children.Add(Ui.Text(
                    "Epoch " + last.epoch + "  ·  Train " + last.train.ToString("G5") +
                    "  ·  Validation " + last.val.ToString("G5") +
                    "  ·  Best validation " + best.ToString("G5")));
                var chart = new Canvas { Height = 190, MinWidth = 350 };
                chart.SizeChanged += (_, _) => DispatcherQueue.TryEnqueue(() => Plot(chart, metrics));
                card.Children.Add(chart);
            }
            _content.Children.Add(Ui.Card(card));
        }
    }

    private static List<(int epoch, double train, double val)> ReadMetrics(string path)
    {
        var result = new List<(int, double, double)>();
        if (!File.Exists(path)) return result;
        try
        {
            using var reader = File.OpenText(path);
            string[] fields = (reader.ReadLine() ?? "").Split(',');
            int epochIndex = Array.IndexOf(fields, "epoch");
            int trainIndex = Array.IndexOf(fields, "train_loss");
            int valIndex = Array.IndexOf(fields, "val_loss");
            if (epochIndex < 0 || trainIndex < 0 || valIndex < 0) return result;
            while (reader.ReadLine() is { } line)
            {
                var parts = line.Split(',');
                int index = Math.Max(epochIndex, Math.Max(trainIndex, valIndex));
                if (parts.Length <= index ||
                    !int.TryParse(parts[epochIndex], out var epoch) ||
                    !double.TryParse(parts[trainIndex], NumberStyles.Float,
                        CultureInfo.InvariantCulture, out var train) ||
                    !double.TryParse(parts[valIndex], NumberStyles.Float,
                        CultureInfo.InvariantCulture, out var validation) ||
                    !double.IsFinite(train) || !double.IsFinite(validation))
                    continue;
                result.Add((epoch, train, validation));
            }
        }
        catch (IOException) { }
        return result;
    }

    private static void Plot(Canvas canvas, List<(int epoch, double train, double val)> points)
    {
        canvas.Children.Clear();
        if (points.Count == 0) return;
        double width = Math.Max(350, canvas.ActualWidth);
        double h = canvas.Height;
        double max = Math.Max(1e-8, points.Max(p => Math.Max(p.train, p.val)) * 1.1);
        int start = points[0].epoch;
        int end = points[^1].epoch;
        foreach (bool training in new[] { true, false })
        {
            var poly = new Polyline {
                StrokeThickness = 2,
                Stroke = new SolidColorBrush(training
                    ? global::Windows.UI.Color.FromArgb(255, 75, 135, 230)
                    : global::Windows.UI.Color.FromArgb(255, 240, 150, 65))
            };
            foreach (var p in points)
                poly.Points.Add(new Point(
                    15 + (width - 30) * (p.epoch - start) / Math.Max(1, end - start),
                    h - 15 - (h - 30) * (training ? p.train : p.val) / max));
            canvas.Children.Add(poly);
        }
    }

    private void ShowArchitecture()
    {
        _architectureOutput.Children.Clear();
        string path = Path.Combine(Path.GetTempPath(), "GameAINetArchitecture");
        foreach (string model in new[] { "gameainet", "alexnet" })
        {
            string svg = Path.Combine(path, model + ".svg");
            if (!File.Exists(svg)) continue;
            try
            {
                var web = new WebView2 { Height = 650, MinWidth = 450, Source = new Uri(svg) };
                _architectureOutput.Children.Add(Ui.Text(model, 18, true));
                _architectureOutput.Children.Add(web);
            }
            catch (Exception ex) { _architectureOutput.Children.Add(Ui.Text(ex.Message)); }
        }
        if (_architectureOutput.Children.Count == 0)
            _architectureOutput.Children.Add(Ui.Text("Generate architecture diagrams to display the actual network."));
    }

    private void ShowEducation()
    {
        string path = Path.Combine(AppContext.BaseDirectory, "EDUCATION_CONTENT.md");
        // Resolve via the same repository root as the Python worker.
        for (var dir = new DirectoryInfo(AppContext.BaseDirectory); dir is not null; dir = dir.Parent)
        {
            string candidate = Path.Combine(dir.FullName, "EDUCATION_CONTENT.md");
            if (File.Exists(candidate)) { path = candidate; break; }
        }
        if (!File.Exists(path))
        {
            _content.Children.Add(Ui.Text("Educational content was not found"));
            return;
        }
        string[] lines = File.ReadAllLines(path);
        string title = "Introduction";
        var paragraphs = new List<string>();
        void Flush()
        {
            if (paragraphs.Count == 0) return;
            var paragraph = new TextBlock {
                Text = string.Join(Environment.NewLine, paragraphs),
                TextWrapping = TextWrapping.Wrap, IsTextSelectionEnabled = true,
                Visibility = Visibility.Collapsed
            };
            var toggle = Ui.Button(title, (_, _) => {
                paragraph.Visibility = paragraph.Visibility == Visibility.Visible
                    ? Visibility.Collapsed : Visibility.Visible;
            });
            toggle.HorizontalAlignment = HorizontalAlignment.Stretch;
            _content.Children.Add(Ui.Card(new StackPanel { Spacing = 8, Children = { toggle, paragraph } }));
            paragraphs.Clear();
        }
        foreach (var line in lines)
        {
            if (line.StartsWith("## "))
            {
                Flush();
                title = line[3..];
            }
            else paragraphs.Add(line);
        }
        Flush();
    }
}