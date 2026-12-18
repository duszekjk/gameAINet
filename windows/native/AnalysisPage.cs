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
                _content.Children.Add(Ui.Sized(Ui.Card(Ui.Row(_architectureGenerate,_architectureStatus)),2));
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
            if(kind=="frame") _benchmarkProgress.Text=$"{Ui.Value(d["completed"] ?? d["index"])} / {Ui.Value(d["total"])}";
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
            string sample = $"Sample {Ui.Value(data["completed"] ?? data["index"])} / {Ui.Value(data["total"])}";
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

    private const string GraphHtml = """
<!doctype html><html><head><meta charset="utf-8">
    <style>
    body{margin:0;background:#000;font:14px -apple-system,system-ui;color:#17233a}
    .layout{display:grid;grid-template-rows:1fr;height:100vh;gap:0;padding:2px;box-sizing:border-box}
    .pane{position:relative;background:white;border:1px solid #000;border-radius:10px;overflow:hidden}
    .toolbar{position:absolute;top:8px;left:8px;z-index:10;background:#ffffffb8;backdrop-filter:blur(20px);padding:3px;border-radius:14px;box-shadow:0 1px 5px #0002}
    button{margin-left:5px;cursor:pointer;border:1px solid #8884;border-radius:20px;padding:3px 9px;background:#fff9;color:#17233a;font:inherit}
    .viewport{position:absolute;inset:0;overflow:auto}
    .canvas{transform-origin:top left;display:block;width:max-content;padding:0;margin:auto}
    .canvas img{display:block;max-width:none;width:auto;height:auto;pointer-events:none;user-select:none;-webkit-user-drag:none}.viewport{cursor:grab;user-select:none;-webkit-user-select:none;touch-action:none}.viewport:active{cursor:grabbing}
    </style></head><body><div class="layout">
    <section class="pane"><div class="toolbar"><button onclick="zoom(0,1.25)">+</button><button onclick="zoom(0,.8)">−</button><button onclick="fit()">Fit</button></div><div class="viewport" id="v0"><div class="canvas" id="c0"><img src="GRAPH.svg"></div></div></section>
    </div><script>
    const scales=[1];
    const viewport=document.getElementById('v0');
    const canvas=document.getElementById('c0');
    const img=canvas.querySelector('img');
    let fitting=true;
    function apply(scale){
      scales[0]=scale;
      img.style.width=(img.naturalWidth*scale)+'px';
      img.style.height=(img.naturalHeight*scale)+'px';
      canvas.style.marginTop=Math.max(0,(viewport.clientHeight-img.naturalHeight*scale)/2)+'px';
    }
    function fit(){
      fitting=true;
      if(!img.naturalWidth || !img.naturalHeight)return;
      apply(Math.min((Math.max(1,viewport.clientWidth-24))/img.naturalWidth,
                     (Math.max(1,viewport.clientHeight-24))/img.naturalHeight,1));
      viewport.scrollLeft=0;viewport.scrollTop=0;
    }
    function zoom(i,m){fitting=false;apply(Math.max(.0001,Math.min(8,scales[0]*m)));}
    img.addEventListener('load',fit);
    if(img.complete)fit();
    new ResizeObserver(()=>{if(fitting)fit()}).observe(viewport);
    document.querySelectorAll('.viewport').forEach((el,i)=>{
      el.addEventListener('wheel',e=>{e.preventDefault();const before=scales[0], rect=el.getBoundingClientRect(), x=e.clientX-rect.left,y=e.clientY-rect.top;const left=el.scrollLeft,top=el.scrollTop;zoom(i,Math.exp(-e.deltaY*.005));const ratio=scales[0]/before;el.scrollLeft=(left+x)*ratio-x;el.scrollTop=(top+y)*ratio-y;},{passive:false});
      let drag=false,x=0,y=0,left=0,top=0;
      el.addEventListener('pointerdown',e=>{if(e.button!==0)return;e.preventDefault();window.getSelection()?.removeAllRanges();drag=true;x=e.clientX;y=e.clientY;left=el.scrollLeft;top=el.scrollTop;el.setPointerCapture(e.pointerId)});
      el.addEventListener('pointermove',e=>{if(drag){e.preventDefault();el.scrollLeft=left-(e.clientX-x);el.scrollTop=top-(e.clientY-y)}});
      el.addEventListener('selectstart',e=>e.preventDefault());
      el.addEventListener('dragstart',e=>e.preventDefault());
      el.addEventListener('lostpointercapture',()=>drag=false);
      el.addEventListener('pointerup',()=>drag=false);
      el.addEventListener('pointercancel',()=>drag=false);
    });
    </script></body></html>
""";
    private WebView2 GraphViewer(string svg)
    {
        string html=Path.ChangeExtension(svg,".html");
        File.WriteAllText(html,GraphHtml.Replace("GRAPH.svg",Path.GetFileName(svg)));
        return new WebView2 { Source=new Uri(Path.GetFullPath(html)), HorizontalAlignment=HorizontalAlignment.Stretch, VerticalAlignment=VerticalAlignment.Stretch };
    }
    private readonly List<Window> _graphWindows = new();
    private void OpenGraph(string svg, string title)
    {
        var window=new Window { Title=title };
        var web=GraphViewer(svg);
        var grid=new Grid();
        grid.Children.Add(web);
        var toolbar=new StackPanel { Orientation=Orientation.Horizontal, Spacing=4, HorizontalAlignment=HorizontalAlignment.Right, VerticalAlignment=VerticalAlignment.Top, Margin=new Thickness(8) };
        toolbar.Children.Add(Ui.Button("Share",async (_,_)=>await SaveGraphAsync(svg,window)));
        toolbar.Children.Add(Ui.Button("Close",(_,_)=>window.Close()));
        grid.Children.Add(toolbar);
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
        foreach (string model in new[] { "mlp", "simple", "advanced", "alexnet" })
        {
            string svg=Path.Combine(ArchitectureFolder,model+".svg");
            if(!File.Exists(svg))continue;
            try {
                var web=GraphViewer(svg);
                string title=model switch { "advanced"=>"Advanced Vision", "simple"=>"Simple Vision", "mlp"=>"MLP", _=>"AlexNet · torchvision" };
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
