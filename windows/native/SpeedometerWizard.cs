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
    private sealed record Session(string Folder, string Image, int Width, int Height, JsonObject? Region);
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
    private readonly ColorPicker _color = new() {
        Color = global::Windows.UI.Color.FromArgb(255, 255, 255, 255),
        IsAlphaEnabled = false, IsAlphaSliderVisible = false,
        IsAlphaTextInputVisible = false
    };
    private readonly Slider _tolerance = new() {
        Minimum = 0, Maximum = 255, StepFrequency = 1, Value = 60
    };
    private readonly TextBlock _toleranceValue = Ui.Text("60");
    private readonly TextBlock _ocrResult = Ui.Text("Test OCR to inspect the selected digits");
    private readonly Image _ocrInput = new() { Width = 310, Height = 150, Stretch = Stretch.Uniform };
    private int _index;
    private double[]? _box;
    private Point? _anchor;
    private bool _colorPickMode;

    public SpeedometerWizard(MainWindow shell)
    {
        _shell = shell;
        Title = "GameAINet — Speedometer OCR";
        AppWindow.Resize(new SizeInt32(1190, 900));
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
        var expander = new Expander { Header = "Text color picker", Content = _color };
        config.Children.Add(expander);
        config.Children.Add(Ui.Button("Test OCR on current sample", async (_, _) => await TestOcrAsync()));
        config.Children.Add(Ui.Row(_ocrInput, _ocrResult));
        config.Children.Add(_status);
        body.Children.Add(Ui.Section("Recognition settings", config));
        Content = new ScrollViewer {
            Content = body, HorizontalScrollBarVisibility = ScrollBarVisibility.Auto
        };
        _ = LoadAsync();
    }

    private async Task LoadAsync()
    {
        try
        {
            if (_shell.ActiveProject is not { } project)
                throw new InvalidOperationException("Choose a project first");
            var response = await _shell.SendAsync("speed_sessions", new { dataset = project.Recordings });
            if (response["sessions"] is JsonArray sessions)
                foreach (var item in sessions.OfType<JsonObject>())
                {
                    _sessions.Add(new Session(
                        Ui.Value(item["folder"], ""),
                        Ui.Value(item["image"], ""),
                        Ui.Integer(item["width"], 960),
                        Ui.Integer(item["height"], 540),
                        item["region"] as JsonObject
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
        _title.Text = "Session " + (_index + 1) + " / " + _sessions.Count + " · " +
                      Path.GetFileName(session.Folder);
        _screenshot.Source = new BitmapImage(new Uri(Path.GetFullPath(session.Image)));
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
            if (hex.Length == 7)
            {
                try
                {
                    _color.Color = global::Windows.UI.Color.FromArgb(255,
                        Convert.ToByte(hex.Substring(1, 2), 16),
                        Convert.ToByte(hex.Substring(3, 2), 16),
                        Convert.ToByte(hex.Substring(5, 2), 16));
                }
                catch (FormatException) { }
            }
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
            return;
        }
        _selection.Visibility = Visibility.Visible;
        Canvas.SetLeft(_selection, _box[0] * _canvas.Width);
        Canvas.SetTop(_selection, _box[1] * _canvas.Height);
        _selection.Width = _box[2] * _canvas.Width;
        _selection.Height = _box[3] * _canvas.Height;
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
        var c = _color.Color;
        return "#" + c.R.ToString("X2") + c.G.ToString("X2") + c.B.ToString("X2");
    }

    private JsonObject? Region()
    {
        if (_box is not { Length: 4 } ||
            _box[2] < .003 || _box[3] < .003) return null;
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
            return true;
        }
        catch (IOException ex) { _status.Text = ex.Message; return false; }
    }

    private void SaveAndNext()
    {
        if (!Save(_index)) return;
        if (_index == _sessions.Count - 1) Close();
        else { _index++; DisplaySession(loadSaved: true); }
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
            if (!Save(i)) return;
        _status.Text = "Applied to " + (remaining + 1) + " sessions.";
        Close();
    }

    private void Move(int delta)
    {
        int next = _index + delta;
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
                image = _sessions[_index].Image,
                x = Math.Clamp(point.X / _canvas.Width, 0, .99999),
                y = Math.Clamp(point.Y / _canvas.Height, 0, .99999)
            });
            string hex = Ui.Value(response["color"], "#FFFFFF");
            _color.Color = global::Windows.UI.Color.FromArgb(255,
                Convert.ToByte(hex.Substring(1, 2), 16),
                Convert.ToByte(hex.Substring(3, 2), 16),
                Convert.ToByte(hex.Substring(5, 2), 16));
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
                image = _sessions[_index].Image, region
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