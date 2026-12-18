using Path = System.IO.Path;
using System.Text.Json;
using System.Text.Json.Nodes;
using Microsoft.UI;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Input;
using Microsoft.UI.Xaml.Media;
using Microsoft.UI.Xaml.Media.Imaging;
using Microsoft.UI.Xaml.Shapes;
using Windows.Foundation;
using Windows.Graphics;

namespace GameAINet.Native;

/// <summary>
/// Native Windows replacement for the Python/Tk speedometer-region selector.
/// The saved JSON is the exact format used by training/speed_ocr.py on both OSes.
/// </summary>
public sealed class SpeedometerWizard : Window
{
    private sealed record Session(string Folder, string Image, int Width, int Height, JsonObject? Region, string[] Images);
    private readonly MainWindow _shell;
    private readonly List<Session> _sessions = new();
    private readonly TextBlock _title = Ui.Text("Loading sessions...", 18, true);
    private readonly TextBlock _status = Ui.Text("");
    private readonly Canvas _canvas = new() { Width = 850, Height = 478 };
    private readonly Image _screenshot = new() { Width = 850, Height = 478, Stretch = Stretch.Fill };
    private readonly Rectangle _selection = new() {
        Stroke = new SolidColorBrush(global::Windows.UI.Color.FromArgb(255, 40, 140, 250)),
        StrokeThickness = 2,
        Fill = new SolidColorBrush(global::Windows.UI.Color.FromArgb(40, 40, 140, 250))
    };
    private readonly ComboBox _unit = Ui.Choice(new[] { "km/h", "mph" });
    private readonly CheckBox _filterColor = new() { Content = "Filter text color" };
    private readonly TextBox _colorHex = Ui.Entry("#FFFFFF");
    private readonly Border _colorSwatch = new() { Width = 32, Height = 26, CornerRadius = new CornerRadius(4), Background = new SolidColorBrush(Colors.White) };
    private bool _loaded, _closed;
    private void SetColor(string hex)
    {
        if (hex.Length != 7 || hex[0] != '#' || !uint.TryParse(hex.AsSpan(1), System.Globalization.NumberStyles.HexNumber, null, out uint rgb)) return;
        _colorHex.Text = hex.ToUpperInvariant();
        _colorSwatch.Background = new SolidColorBrush(global::Windows.UI.Color.FromArgb(255,(byte)(rgb>>16),(byte)(rgb>>8),(byte)rgb));
    }
    private readonly Slider _tolerance = new() {
        Minimum = 0, Maximum = 255, StepFrequency = 1, Value = 60
    };
    private readonly TextBlock _toleranceValue = Ui.Text("60");
    private readonly TextBlock _ocrResult = Ui.Text("Test OCR to inspect the selected digits");
    private readonly Image _cropPreview = new() { Width = 310, Height = 150, Stretch = Stretch.Uniform };
    private int _cropVersion;
    private readonly Image _ocrInput = new() { Width = 310, Height = 150, Stretch = Stretch.Uniform };
    private int _index;
    private int _frameIndex;
    private string CurrentImage => _sessions[_index].Images[_frameIndex];
    private readonly TextBlock _frameLabel = Ui.Text("");
    private readonly CheckBox _issuesOnly = new() { Content = "Unconfigured or problematic sessions only" };
    private bool Problem(Session session) { try { return JsonNode.Parse(File.ReadAllText(Path.Combine(session.Folder,"speed_quality.json")))?["needs_correction"]?.GetValue<bool>() == true; } catch { return false; } }
    private void MoveFrame(int delta) { if (_sessions.Count == 0) return; _frameIndex = Math.Clamp(_frameIndex + delta, 0, _sessions[_index].Images.Length-1); DisplaySession(false); }
    private double[]? _box;
    private Point? _anchor;
    private bool _colorPickMode;

    public SpeedometerWizard(MainWindow shell)
    {
        _shell = shell;
        Title = "GameAINet — Speedometer OCR";
        App.Log("Speedometer wizard constructing");
        _canvas.Children.Add(_screenshot);
        _canvas.Children.Add(_selection);
        _canvas.PointerPressed += CanvasPressed;
        _canvas.PointerMoved += CanvasMoved;
        _canvas.PointerReleased += CanvasReleased;
        _tolerance.ValueChanged += (_, _) =>
            _toleranceValue.Text = Math.Round(_tolerance.Value).ToString();

        var body = Ui.Stack(10);
        body.Margin = new Thickness(18);
        body.Children.Add(Ui.Text("Speedometer OCR", 28, true));
        body.Children.Add(Ui.Text("Drag a rectangle around the speed digits. Coordinates are normalized and saved per session."));
        body.Children.Add(_title);

        var navigation = Ui.Row(
            Ui.Button("Previous", (_, _) => Move(-1)),
            Ui.Button("Save & next", (_, _) => SaveAndNext()),
            Ui.Button("Skip session", (_, _) => Skip()),
            Ui.Button("Apply to all remaining", (_, _) => ApplyRemaining()),
            Ui.Button("Close", (_, _) => Close())
        );
        body.Children.Add(navigation);
        body.Children.Add(_issuesOnly);
        body.Children.Add(Ui.Row(Ui.Button("Previous frame", (_,_) => MoveFrame(-1)), _frameLabel, Ui.Button("Next frame", (_,_) => MoveFrame(1)), Ui.Button("Random frame", (_,_) => { if (_sessions.Count > 0) { _frameIndex = Random.Shared.Next(_sessions[_index].Images.Length); DisplaySession(false); } })));
        var imagePanel = Ui.Stack(8);
        imagePanel.Children.Add(_canvas);
        body.Children.Add(Ui.Card(imagePanel));

        var config = Ui.Stack(8);
        config.Children.Add(Ui.Row(Ui.Field("Units", _unit),
            Ui.Button("Pick color from screenshot", (_, _) => {
                _colorPickMode = true;
                _status.Text = "Click a pixel containing the speed text";
            }), _filterColor));
        config.Children.Add(Ui.Row(Ui.Field("Color tolerance", _tolerance), _toleranceValue));
        config.Children.Add(Ui.Row(Ui.Field("Text color (#RRGGBB)", _colorHex), _colorSwatch));
        _colorHex.LostFocus += (_,_) => SetColor(_colorHex.Text.Trim());
        config.Children.Add(Ui.Button("Test OCR on current sample", async (_, _) => await TestOcrAsync()));
        config.Children.Add(Ui.Row(Ui.Field("Selected region", _cropPreview), Ui.Field("OCR input (after preprocessing)", _ocrInput)));
        config.Children.Add(_ocrResult);
        config.Children.Add(_status);
        body.Children.Add(Ui.Section("Recognition settings", config));
        Content = new ScrollViewer {
            Content = body, HorizontalScrollBarVisibility = ScrollBarVisibility.Auto
        };
        Closed += (_,_) => _closed = true;
        body.Loaded += async (_,_) => { if (_loaded) return; _loaded = true; try { AppWindow.Resize(new SizeInt32(1785,1350)); } catch (Exception ex) { App.Log(ex.ToString()); } await LoadAsync(); };
        App.Log("Speedometer wizard content ready");
    }

    private async Task LoadAsync()
    {
        try
        {
            if (_shell.ActiveProject is not { } project)
                throw new InvalidOperationException("Choose a project first");
            var response = await _shell.SendAsync("speed_sessions", new { dataset = project.Recordings });
            if (_closed) return;
            if (response["sessions"] is JsonArray sessions)
                foreach (var item in sessions.OfType<JsonObject>())
                {
                    _sessions.Add(new Session(
                        Ui.Value(item["folder"], ""),
                        Ui.Value(item["image"], ""),
                        Ui.Integer(item["width"], 960),
                        Ui.Integer(item["height"], 540),
                        item["region"] as JsonObject,
                        (item["images"] as JsonArray)?.Select(x => Ui.Value(x)).ToArray() ?? new[] { Ui.Value(item["image"]) }
                    ));
                }
            if (_sessions.Count == 0)
                _status.Text = "No recorded sessions with screenshots were found.";
            else DisplaySession(loadSaved: true);
        }
        catch (Exception ex) { _status.Text = ex.Message; }
    }

    private void DisplaySession(bool loadSaved)
    {
        if (_sessions.Count == 0) return;
        var session = _sessions[_index];
        if (loadSaved) _frameIndex = session.Images.Length / 2;
        _frameLabel.Text = $"Frame {_frameIndex+1} / {session.Images.Length}";
        _title.Text = "Session " + (_index + 1) + " / " + _sessions.Count + " · " +
                      Path.GetFileName(session.Folder) + (Problem(session) ? " · Needs correction" : "");
        _title.Foreground = new SolidColorBrush(Problem(session) ? Colors.Red : Colors.Gray);
        try { _screenshot.Source = new BitmapImage(new Uri(Path.GetFullPath(CurrentImage))); } catch (Exception ex) { _status.Text = ex.Message; App.Log(ex.ToString()); return; }
        _canvas.Width = 850;
        _canvas.Height = Math.Clamp(850.0 * session.Height / Math.Max(1, session.Width), 150, 750);
        _screenshot.Width = _canvas.Width;
        _screenshot.Height = _canvas.Height;
        _ocrResult.Text = "—";
        _ocrInput.Source = null;
        _status.Text = "Drag a box on the screenshot, or keep the settings from the previous session.";
        if (loadSaved && session.Region is { } saved)
        {
            _box = ReadBox(saved);
            _unit.SelectedItem = Ui.Value(saved["unit"], "km/h");
            _filterColor.IsChecked = saved["color"] is not null;
            _tolerance.Value = Ui.Number(saved["tolerance"], 60);
            string hex = Ui.Value(saved["color"], "#FFFFFF");
            SetColor(hex);
        }
        DrawBox();
    }

    private static double[]? ReadBox(JsonObject region)
    {
        if (region["box"] is not JsonArray coords || coords.Count != 4) return null;
        return coords.Select(c => Ui.Number(c)).ToArray();
    }

    private void DrawBox()
    {
        if (_box is not { Length: 4 })
        {
            _selection.Visibility = Visibility.Collapsed;
            _cropVersion++; _cropPreview.Source = null;
            return;
        }
        _selection.Visibility = Visibility.Visible;
        Canvas.SetLeft(_selection, _box[0] * _canvas.Width);
        Canvas.SetTop(_selection, _box[1] * _canvas.Height);
        _selection.Width = _box[2] * _canvas.Width;
        _selection.Height = _box[3] * _canvas.Height;
        _ = RefreshCropAsync();
    }

    private async Task RefreshCropAsync()
    {
        int version = ++_cropVersion;
        if (_sessions.Count == 0 || _box is not { Length: 4 } box || box[2] < .003 || box[3] < .003) { _cropPreview.Source = null; return; }
        var coords = box.ToArray();
        var file = CurrentImage;
        try {
            await Task.Delay(80);
            if (_closed || version != _cropVersion) return;
            var storage = await global::Windows.Storage.StorageFile.GetFileFromPathAsync(Path.GetFullPath(file));
            using var stream = await storage.OpenAsync(global::Windows.Storage.FileAccessMode.Read);
            var decoder = await global::Windows.Graphics.Imaging.BitmapDecoder.CreateAsync(stream);
            uint width = decoder.PixelWidth, height = decoder.PixelHeight;
            uint x = (uint)Math.Clamp(Math.Floor(coords[0]*width),0,width-1);
            uint y = (uint)Math.Clamp(Math.Floor(coords[1]*height),0,height-1);
            uint right = (uint)Math.Clamp(Math.Ceiling((coords[0]+coords[2])*width),x+1,width);
            uint bottom = (uint)Math.Clamp(Math.Ceiling((coords[1]+coords[3])*height),y+1,height);
            var transform = new global::Windows.Graphics.Imaging.BitmapTransform { Bounds = new global::Windows.Graphics.Imaging.BitmapBounds { X=x,Y=y,Width=right-x,Height=bottom-y } };
            using var bitmap = await decoder.GetSoftwareBitmapAsync(global::Windows.Graphics.Imaging.BitmapPixelFormat.Bgra8,global::Windows.Graphics.Imaging.BitmapAlphaMode.Premultiplied,transform,global::Windows.Graphics.Imaging.ExifOrientationMode.IgnoreExifOrientation,global::Windows.Graphics.Imaging.ColorManagementMode.DoNotColorManage);
            if (_closed || version != _cropVersion) return;
            var source = new SoftwareBitmapSource();
            await source.SetBitmapAsync(bitmap);
            if (!_closed && version == _cropVersion) _cropPreview.Source = source;
        } catch (Exception ex) { if (!_closed && version == _cropVersion) { _cropPreview.Source = null; App.Log("Speedometer crop: " + ex); } }
    }

    private void CanvasPressed(object sender, PointerRoutedEventArgs e)
    {
        var p = e.GetCurrentPoint(_canvas).Position;
        if (_colorPickMode)
        {
            _ = PickColorAsync(p);
            _colorPickMode = false;
            return;
        }
        _anchor = p;
        _canvas.CapturePointer(e.Pointer);
        e.Handled = true;
    }

    private void CanvasMoved(object sender, PointerRoutedEventArgs e)
    {
        if (_anchor is not { } a) return;
        var b = e.GetCurrentPoint(_canvas).Position;
        SetBox(a, b);
    }

    private void CanvasReleased(object sender, PointerRoutedEventArgs e)
    {
        if (_anchor is not { } a) return;
        SetBox(a, e.GetCurrentPoint(_canvas).Position);
        _anchor = null;
        _canvas.ReleasePointerCapture(e.Pointer);
        if (_box is { Length: 4 } && (_box[2] < .003 || _box[3] < .003))
        {
            _box = null;
            DrawBox();
            _status.Text = "The selected region is too small";
        }
    }

    private void SetBox(Point a, Point b)
    {
        double x1 = Math.Clamp(a.X / _canvas.Width, 0, 1);
        double y1 = Math.Clamp(a.Y / _canvas.Height, 0, 1);
        double x2 = Math.Clamp(b.X / _canvas.Width, 0, 1);
        double y2 = Math.Clamp(b.Y / _canvas.Height, 0, 1);
        _box = new[] { Math.Min(x1, x2), Math.Min(y1, y2), Math.Abs(x2 - x1), Math.Abs(y2 - y1) };
        DrawBox();
    }

    private string ColorHex()
    {
        return _colorHex.Text.Trim().ToUpperInvariant();
    }

    private JsonObject? Region()
    {
        if (_sessions.Count == 0 || _box is not { Length: 4 } ||
            _box[2] < .003 || _box[3] < .003) return null;
        if (_filterColor.IsChecked == true && (ColorHex().Length != 7 || !ColorHex().StartsWith("#") || !uint.TryParse(ColorHex().AsSpan(1), System.Globalization.NumberStyles.HexNumber, null, out _))) { _status.Text = "Enter a valid #RRGGBB color"; return null; }
        return new JsonObject {
            ["box"] = new JsonArray(_box.Select(x => JsonValue.Create(x)).ToArray()),
            ["unit"] = Ui.Chosen(_unit),
            ["color"] = _filterColor.IsChecked == true ? JsonValue.Create(ColorHex()) : null,
            ["tolerance"] = (int)Math.Round(_tolerance.Value),
            ["version"] = 2
        };
    }

    private bool Save(int index)
    {
        var region = Region();
        if (region is null)
        {
            _status.Text = "Select a valid speedometer rectangle first";
            return false;
        }
        string output = Path.Combine(_sessions[index].Folder, "speed_region.json");
        try
        {
            File.WriteAllText(output, region.ToJsonString(new JsonSerializerOptions {
                WriteIndented = true
            }) + Environment.NewLine);
            File.Delete(Path.Combine(_sessions[index].Folder, "speed_quality.json"));
            return true;
        }
        catch (IOException ex) { _status.Text = ex.Message; return false; }
    }

    private void SaveAndNext()
    {
        if (!Save(_index)) return;
        if (_index == _sessions.Count - 1) Close();
        else { Move(1); }
    }

    private void Skip()
    {
        if (_sessions.Count == 0) return;
        try
        {
            File.Delete(Path.Combine(_sessions[_index].Folder, "speed_region.json"));
            if (_index == _sessions.Count - 1) Close();
            else { _index++; _box = null; DisplaySession(loadSaved: true); }
        }
        catch (IOException ex) { _status.Text = ex.Message; }
    }

    private void ApplyRemaining()
    {
        if (_sessions.Count == 0 || !Save(_index)) return;
        int remaining = _sessions.Count - _index - 1;
        for (int i = _index + 1; i < _sessions.Count; i++)
            if (!File.Exists(Path.Combine(_sessions[i].Folder,"speed_region.json")) && !Save(i)) return;
        _status.Text = "Applied to " + (remaining + 1) + " sessions.";
        Close();
    }

    private void Move(int delta)
    {
        int next = _index + delta;
        while (_issuesOnly.IsChecked == true && next >= 0 && next < _sessions.Count && File.Exists(Path.Combine(_sessions[next].Folder,"speed_region.json")) && !Problem(_sessions[next])) next += delta;
        if (next < 0 || next >= _sessions.Count) return;
        _index = next;
        DisplaySession(loadSaved: true);
    }

    private async Task PickColorAsync(Point point)
    {
        if (_sessions.Count == 0) return;
        try
        {
            var response = await _shell.SendAsync("speed_pick_color", new {
                image = CurrentImage,
                x = Math.Clamp(point.X / _canvas.Width, 0, .99999),
                y = Math.Clamp(point.Y / _canvas.Height, 0, .99999)
            });
            string hex = Ui.Value(response["color"], "#FFFFFF");
            if (_closed) return;
            SetColor(hex);
            _filterColor.IsChecked = true;
            _status.Text = "Picked color: " + hex;
        }
        catch (Exception ex) { _status.Text = ex.Message; }
    }

    private async Task TestOcrAsync()
    {
        if (_sessions.Count == 0 || Region() is not { } region) return;
        try
        {
            _ocrResult.Text = "Running OCR...";
            var response = await _shell.SendAsync("speed_test", new {
                image = CurrentImage, region
            });
            _ocrResult.Text = response["speed_kmh"] is { } value
                ? Ui.Number(value).ToString("F1") + " km/h" : "No valid speed detected";
            var preview = Ui.Value(response["input"], "");
            if (File.Exists(preview))
                _ocrInput.Source = new BitmapImage(new Uri(Path.GetFullPath(preview)));
        }
        catch (Exception ex) { _ocrResult.Text = "OCR error: " + ex.Message; }
    }
}