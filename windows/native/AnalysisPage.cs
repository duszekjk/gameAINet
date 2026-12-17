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
    private WorkspaceMosaic _content = new();
    private readonly Dictionary<string,WorkspaceMosaic> _sections = new();
    private string _section = "benchmark";
    private readonly TextBlock _benchmarkStatus = Ui.Text("Ready to benchmark pretrained detectors");
    private readonly TextBox _benchmarkDataset = Ui.Entry("");
    private readonly TextBox _benchmarkCount = Ui.Entry("200");
    private readonly TextBox _benchmarkConfidence = Ui.Entry("0.25");
    private readonly List<UIElement> _benchmarkTiles = new();
    private readonly TextBlock _benchmarkProgress = Ui.Text("0 / 0");
    private readonly TextBlock _analysisLog = Ui.Text("");
    private DateTimeOffset _lastReport;
    private bool _analysisRunning;
    private Button? _benchmarkStart, _benchmarkStop;
    private readonly TextBlock _architectureStatus = Ui.Text("Generate model graphs with torchview + Graphviz");
    private readonly TextBlock _architectureLog = Ui.Text("");
    private Button? _architectureGenerate;
    private string ArchitectureFolder => Path.Combine(_shell.ActiveProject?.Checkpoints ?? Path.Combine(Path.GetTempPath(),"GameAINetArchitecture"),"architecture");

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
        if (_section == "benchmark") { if (string.IsNullOrWhiteSpace(_benchmarkDataset.Text)) _benchmarkDataset.Text = _shell.ActiveProject?.Recordings ?? ""; ShowBenchmarkReport(); }
        if (_section == "architecture") ShowArchitecture();
    }

    public void ChangeSection(string section)
    {
        if (section is not ("benchmark" or "experiments" or "architecture" or "education"))
            return;
        _section = section;
        if (_sections.TryGetValue(section,out var existing)) { _content=existing; ((ScrollViewer)Content).Content=_content; RefreshProject(); return; }
        _content=new WorkspaceMosaic { Margin=new Thickness(18) };
        _sections[section]=_content;
        ((ScrollViewer)Content).Content=_content;
        switch (section)
        {
            case "benchmark":
                _content.Children.Add(Ui.Heading("Benchmark", "Evaluate frozen driving detectors on sampled recording frames.", "\uE9D9"));
                var controls = Ui.Stack();
                controls.Children.Add(Ui.Row(
                    Ui.Field("Dataset folder", _benchmarkDataset),
                     Ui.Field("Sampled frames", _benchmarkCount),
                    Ui.Field("Detection confidence", _benchmarkConfidence)));
                _benchmarkStart = Ui.Button("Start detector benchmark", async (_, _) => await BenchmarkAsync());
                _benchmarkStop = Ui.Button("Stop", async (_, _) => await StopAnalysisAsync());
                controls.Children.Add(Ui.Row(_benchmarkStart, _benchmarkStop));
                controls.Children.Add(_benchmarkProgress);
                SetAnalysisState(_analysisRunning);
                controls.Children.Add(_benchmarkStatus);
                _content.Children.Add(Ui.Sized(Ui.Section("Benchmark configuration",controls),1));
                _content.Children.Add(Ui.FillPanel("Worker diagnostics", new ScrollViewer { Content=_analysisLog },2));
                ShowBenchmarkReport();
                break;
            case "experiments":
                _content.Children.Add(Ui.Heading("Experiments", "Compare separately stored training/validation histories. Different objectives are not directly comparable.", "\uE9D2"));
                ShowExperiments();
                break;
            case "architecture":
                _content.Children.Add(Ui.Heading("Network architecture", "Trace the installed PyTorch architecture and baseline; the graphs are derived from executed operations.", "\uE943"));
                _architectureGenerate=Ui.Button("Generate / refresh", async (_, _) => await ArchitectureAsync());
                _content.Children.Add(Ui.Sized(Ui.Card(Ui.Row(_architectureGenerate,_architectureStatus)),8));
                ShowArchitecture();
                break;
            case "education":
                _content.Children.Add(Ui.Heading("AI Knowledge Base", "Concepts and educational notes from the shared repository.", "\uE82D"));
                ShowEducation();
                break;
        }
    }

    private void SetAnalysisState(bool running) {
        _analysisRunning = running;
        if (_benchmarkStart is not null) _benchmarkStart.IsEnabled = !running;
        if (_benchmarkStop is not null) _benchmarkStop.IsEnabled = running;
        if (_architectureGenerate is not null) _architectureGenerate.IsEnabled = !running;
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
            string dataset=string.IsNullOrWhiteSpace(_benchmarkDataset.Text)?project.Recordings:_benchmarkDataset.Text.Trim();
            if(!Directory.Exists(dataset))throw new DirectoryNotFoundException("Dataset folder not found: "+dataset);
            SetAnalysisState(true); _analysisLog.Text = ""; _benchmarkStatus.Text = "Scanning dataset"; _benchmarkProgress.Text="Discovering images…";
            await _shell.SendAsync("analysis_start", new {
                kind = "benchmark", dataset,
                output = Path.Combine(project.Checkpoints, "benchmark"),
                count, confidence
            });

        }
        catch (Exception ex) { SetAnalysisState(false); _shell.Report(ex.Message, InfoBarSeverity.Error); }
    }

    private async Task ArchitectureAsync()
    {
        try
        {
            if(_analysisRunning)return;
            SetAnalysisState(true); _architectureLog.Text="";
            _architectureStatus.Text = "Generating architecture diagrams...";
            await _shell.SendAsync("analysis_start", new {
                kind = "architecture", output = ArchitectureFolder,
                checkpoints = _shell.ActiveProject?.Checkpoints ?? ""
            });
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
        if (message["line"] is { } architectureLine) { _architectureLog.Text += architectureLine.ToString()+Environment.NewLine; if(_architectureLog.Text.Length>12000)_architectureLog.Text=_architectureLog.Text[^12000..]; }
        if (message["line"] is { } line) { _analysisLog.Text += line.ToString() + Environment.NewLine; if (_analysisLog.Text.Length > 8000) _analysisLog.Text = _analysisLog.Text[^8000..]; }
        string stage = Ui.Value(message["stage"], "");
        if (stage is "exited" or "error") SetAnalysisState(false);
        if(message["data"] is JsonObject d) {
            string kind=Ui.Value(message["kind"],"");
            if(kind=="benchmark_ready") { _benchmarkProgress.Text=$"0 / {Ui.Value(d["total"])}"; _benchmarkStatus.Text=Ui.Value(d["message"]); }
            if(kind=="frame") _benchmarkProgress.Text=$"{Ui.Value(d["index"])} / {Ui.Value(d["total"])}";
            if(kind is "info" or "error") _benchmarkStatus.Text=Ui.Value(d["message"]);
        }
        if(_section=="architecture" && Ui.Value(message["kind"],"")=="architecture_ready") ShowArchitecture();
        if ((Ui.Value(message["kind"], "") == "frame" && (DateTimeOffset.UtcNow - _lastReport).TotalSeconds > 1) || stage == "exited")
        {
            _lastReport = DateTimeOffset.UtcNow;
            if (_section == "benchmark") ShowBenchmarkReport();
            else if (_section == "architecture") ShowArchitecture();
        }
    }

    private void ShowBenchmarkReport()
    {
        if (_section != "benchmark") return;
        foreach(var tile in _benchmarkTiles) _content.Children.Remove(tile);
        _benchmarkTiles.Clear();
        void Add(UIElement tile) { _benchmarkTiles.Add(tile); _content.Children.Add(tile); }
        string? path = _shell.ActiveProject is { } project
            ? Path.Combine(project.Checkpoints, "benchmark") : null;
        if (path is null || !Directory.Exists(path)) return;
        try
        {
            var report = Directory.EnumerateFiles(path, "report.json", SearchOption.AllDirectories)
                .Select(name => new FileInfo(name)).OrderByDescending(f => f.LastWriteTimeUtc).FirstOrDefault();
            if(report is null || JsonNode.Parse(File.ReadAllText(report.FullName)) is not JsonObject data) return;
            string sample = $"Sample {Ui.Value(data["index"])} / {Ui.Value(data["total"])}";
            if (data["stats"] is JsonObject stats)
                foreach (var model in stats.OrderBy(x => Ui.Number(x.Value?["mean_ms"], double.MaxValue)))
                {
                    if (model.Value is not JsonObject metrics) continue;
                    string folder = Ui.Value(data["folder"], "");
                    foreach (string suffix in new[] { ".jpg", "_raw.jpg" })
                    {
                        string file = Path.Combine(folder, model.Key + suffix);
                        if (!File.Exists(file)) continue;
                        string title = model.Key + (suffix == "_raw.jpg" ? " · Raw detection" : " · Processed detection");
                        var image = new Image { Stretch = Stretch.Uniform, HorizontalAlignment=HorizontalAlignment.Stretch, VerticalAlignment=VerticalAlignment.Stretch, Source = new BitmapImage(new Uri(Path.GetFullPath(file))) };
                        var button = new Button { Content = image, Padding = new Thickness(0), BorderThickness=new Thickness(0), Background=new SolidColorBrush(Microsoft.UI.Colors.Transparent), HorizontalAlignment=HorizontalAlignment.Stretch, VerticalAlignment=VerticalAlignment.Stretch, HorizontalContentAlignment=HorizontalAlignment.Stretch, VerticalContentAlignment=VerticalAlignment.Stretch };
                        button.Click += async (_,_) => await ShowImageAsync(file, title);
                        Add(Ui.FillPanel(title, button, 2, Ui.Text($"{sample} · Mean {Ui.Number(metrics["mean_ms"]):F1} ms · P95 {Ui.Number(metrics["p95_ms"]):F1} ms · {Ui.Number(metrics["fps"]):F1} FPS",11)));
                    }
                }
            if (data["errors"] is JsonObject failures && failures.Count > 0)
                Add(Ui.Sized(Ui.Card(Ui.Text("Detector failures: " + failures.ToJsonString())),2));
        }
        catch (IOException ex) { _benchmarkStatus.Text=ex.Message; }
        catch (System.Text.Json.JsonException) { _benchmarkStatus.Text="Waiting for benchmark report"; }
    }

    private async Task ShowImageAsync(string path, string title) {
        var image = new Image { Source = new BitmapImage(new Uri(Path.GetFullPath(path))), Stretch = Stretch.Uniform, MaxHeight = 720 };
        var scroll = new ScrollViewer { Content = image, ZoomMode = ZoomMode.Enabled, MinZoomFactor = 1, MaxZoomFactor = 8, HorizontalScrollBarVisibility = ScrollBarVisibility.Auto };
        await new ContentDialog { Title = title, Content = scroll, CloseButtonText = "Close", XamlRoot = XamlRoot }.ShowAsync();
    }

    private void ShowExperiments()
    {
        // Preserve the overview header created in ChangeSection.
        while (_content.Children.Count > 1) _content.Children.RemoveAt(1);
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
            var card = Ui.Stack(4);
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
                var chart = new Canvas { MinHeight = 120, VerticalAlignment = VerticalAlignment.Stretch };
                chart.SizeChanged += (_, _) => DispatcherQueue.TryEnqueue(() => Plot(chart, metrics));
                _content.Children.Add(Ui.FillPanel(mode,chart,4,card));
                continue;
            }
            _content.Children.Add(Ui.Sized(Ui.Card(card),2));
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

    private static void Plot(Canvas canvas, List<(int epoch, double train, double val)> points) => WorkspaceCharts.Loss(canvas,points);

    private readonly List<Window> _graphWindows = new();
    private void OpenGraph(string svg, string title)
    {
        var window = new Window { Title=title };
        var web = new WebView2 { Source=new Uri(Path.GetFullPath(svg)) };
        var grid=new Grid();
        grid.RowDefinitions.Add(new RowDefinition { Height=GridLength.Auto });
        grid.RowDefinitions.Add(new RowDefinition { Height=new GridLength(1,GridUnitType.Star) });
        var toolbar=new StackPanel { Orientation=Orientation.Horizontal, Spacing=4, HorizontalAlignment=HorizontalAlignment.Right };
        double zoom=1;
        toolbar.Children.Add(Ui.Button("−",(_,_)=>{zoom=Math.Max(.25,zoom/1.25);if(web.CoreWebView2!=null)web.ZoomFactor=zoom;}));
        toolbar.Children.Add(Ui.Button("+",(_,_)=>{zoom=Math.Min(8,zoom*1.25);if(web.CoreWebView2!=null)web.ZoomFactor=zoom;}));
        toolbar.Children.Add(Ui.Button("Fit",(_,_)=>{zoom=1;if(web.CoreWebView2!=null)web.ZoomFactor=1;}));
        toolbar.Children.Add(Ui.Button("Share / save SVG",async (_,_)=>await SaveGraphAsync(svg,window)));
        toolbar.Children.Add(Ui.Button("Close",(_,_)=>window.Close()));
        grid.Children.Add(toolbar);Grid.SetRow(web,1);grid.Children.Add(web);
        window.Content=grid;
        _graphWindows.Add(window);
        window.Closed+=(_,_)=>{web.Close();_graphWindows.Remove(window);};
        window.AppWindow.SetPresenter(Microsoft.UI.Windowing.AppWindowPresenterKind.FullScreen);
        window.Activate();
    }

    private async Task SaveGraphAsync(string svg, Window? owner=null)
    {
        try {
            var picker=new global::Windows.Storage.Pickers.FileSavePicker();
            WinRT.Interop.InitializeWithWindow.Initialize(picker,WinRT.Interop.WindowNative.GetWindowHandle(owner??_shell));
            picker.SuggestedFileName=Path.GetFileNameWithoutExtension(svg);
            picker.FileTypeChoices.Add("SVG vector image",new List<string>{".svg"});
            var target=await picker.PickSaveFileAsync();
            if(target!=null) {
                var source=await global::Windows.Storage.StorageFile.GetFileFromPathAsync(Path.GetFullPath(svg));
                if(!string.Equals(source.Path,target.Path,StringComparison.OrdinalIgnoreCase))await source.CopyAndReplaceAsync(target);
            }
        } catch(Exception ex) { _shell.Report(ex.Message,InfoBarSeverity.Error); }
    }

    private void ShowArchitecture()
    {
        while(_content.Children.Count>2) _content.Children.RemoveAt(2);
        foreach (string model in new[] { "advanced", "simple", "mlp", "alexnet" })
        {
            string svg=Path.Combine(ArchitectureFolder,model+".svg");
            if(!File.Exists(svg))continue;
            try {
                var web=new WebView2 { Source=new Uri(Path.GetFullPath(svg)), HorizontalAlignment=HorizontalAlignment.Stretch, VerticalAlignment=VerticalAlignment.Stretch };
                string title=model switch { "advanced"=>"Advanced Vision", "simple"=>"Simple Vision", "mlp"=>"YOLO + MLP", _=>"AlexNet" };
                _content.Children.Add(Ui.FillPanel(title,web,4,Ui.Row(Ui.Button("Full screen",(_,_)=>OpenGraph(svg,title)),Ui.Button("Share / save SVG",async (_,_)=>await SaveGraphAsync(svg)))));
            } catch(Exception ex) { _architectureStatus.Text=ex.Message; }
        }
        if(!string.IsNullOrWhiteSpace(_architectureLog.Text))
            _content.Children.Add(Ui.FillPanel("Architecture diagnostics",new ScrollViewer { Content=new TextBlock { Text=_architectureLog.Text, TextWrapping=TextWrapping.Wrap } },2));
    }

    private void ShowEducation()
    {
        _content.Children.Add(new KnowledgeLibrary());
    }
}
