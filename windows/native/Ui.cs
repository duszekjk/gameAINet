using Microsoft.UI;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Media;

namespace GameAINet.Native;

internal static class Ui
{
    public static TextBlock Text(string text, int size = 12, bool bold = false)
        => new() {
            Text = text,
            FontSize = size,
            FontWeight = bold ? Microsoft.UI.Text.FontWeights.SemiBold : Microsoft.UI.Text.FontWeights.Normal,
            TextWrapping = TextWrapping.Wrap
        };

    public static TextBlock PathText(string text = "") => FitText(text, 14, 8);

    public static TextBlock FitText(string text, int maximum = 14, int minimum = 8, bool bold = false)
    {
        var label = Text(text, maximum, bold);
        label.TextWrapping = TextWrapping.NoWrap;
        label.TextTrimming = TextTrimming.CharacterEllipsis;
        bool updating = false;
        void Fit()
        {
            if (updating || label.ActualWidth <= 0) return;
            updating = true;
            try {
                var probe = new TextBlock { Text = label.Text, FontFamily = label.FontFamily, FontWeight = label.FontWeight, TextWrapping = TextWrapping.NoWrap };
                double lo = minimum, hi = maximum;
                for (int i=0;i<8;i++) {
                    double mid = (lo+hi)/2;
                    probe.FontSize = mid;
                    probe.Measure(new global::Windows.Foundation.Size(double.PositiveInfinity,double.PositiveInfinity));
                    if (probe.DesiredSize.Width <= label.ActualWidth) lo=mid; else hi=mid;
                }
                label.FontSize = Math.Round(lo*4)/4;
                ToolTipService.SetToolTip(label,label.Text);
            } finally { updating = false; }
        }
        label.Loaded += (_,_) => Fit();
        label.SizeChanged += (_,_) => Fit();
        label.RegisterPropertyChangedCallback(TextBlock.TextProperty, (_,_) => Fit());
        return label;
    }

    public static void FitEditor(Control editor, Func<string> value, double reservedWidth = 12)
    {
        bool updating = false;
        void Fit()
        {
            if (updating || editor.ActualWidth <= reservedWidth) return;
            updating = true;
            try {
                string text = value();
                var probe = new TextBlock { Text = text, FontFamily = editor.FontFamily };
                double lo=8, hi=12;
                for (int i=0;i<8;i++) {
                    double mid=(lo+hi)/2; probe.FontSize=mid;
                    probe.Measure(new global::Windows.Foundation.Size(double.PositiveInfinity,double.PositiveInfinity));
                    if (probe.DesiredSize.Width <= editor.ActualWidth-reservedWidth) lo=mid; else hi=mid;
                }
                editor.FontSize=Math.Round(lo*4)/4;
                ToolTipService.SetToolTip(editor,text);
            } finally { updating=false; }
        }
        editor.Loaded += (_,_) => Fit();
        editor.SizeChanged += (_,_) => Fit();
        if (editor is ComboBox combo) combo.SelectionChanged += (_,_) => Fit();
        if (editor is TextBox entry) entry.TextChanged += (_,_) => Fit();
    }

    public static StackPanel Stack(double spacing = 12)
        => new() { Orientation = Orientation.Vertical, Spacing = spacing };

    public static Border Card(UIElement content)
    {
        var card = new Border {
            Child = content, CornerRadius = new CornerRadius(18),
            Padding = new Thickness(6), Margin = new Thickness(0),
            BorderBrush = new SolidColorBrush(global::Windows.UI.Color.FromArgb(210, 255, 255, 255)),
            BorderThickness = new Thickness(1),
            Background = Glass(false)
        };
        void ApplyTheme() { bool dark = card.ActualTheme == ElementTheme.Dark; card.Background = Glass(dark); card.BorderBrush = new SolidColorBrush(global::Windows.UI.Color.FromArgb(dark ? (byte)65 : (byte)210, 255,255,255)); }
        card.Loaded += (_,_) => ApplyTheme();
        card.ActualThemeChanged += (_,_) => ApplyTheme();
        return card;
    }

    // Transparent fallback is intentional: Acrylic may become opaque in virtual machines.
    private static Brush Glass(bool dark) => new AcrylicBrush {
        TintColor = dark ? Colors.Black : Colors.White,
        TintOpacity = 0.18,
        TintLuminosityOpacity = 0.65,
        FallbackColor = dark ? global::Windows.UI.Color.FromArgb(190, 25, 30, 38) : global::Windows.UI.Color.FromArgb(190, 255, 255, 255)
    };

    private static string SectionGlyph(string heading)
    {
        if (heading.Contains("capture", StringComparison.OrdinalIgnoreCase) || heading.Contains("screen", StringComparison.OrdinalIgnoreCase)) return "\uE722";
        if (heading.Contains("keyboard", StringComparison.OrdinalIgnoreCase) || heading.Contains("controls", StringComparison.OrdinalIgnoreCase)) return "\uE765";
        if (heading.Contains("loss", StringComparison.OrdinalIgnoreCase) || heading.Contains("distribution", StringComparison.OrdinalIgnoreCase)) return "\uE9D2";
        if (heading.Contains("preview", StringComparison.OrdinalIgnoreCase)) return "\uEB9F";
        if (heading.Contains("dataset", StringComparison.OrdinalIgnoreCase) || heading.Contains("project", StringComparison.OrdinalIgnoreCase)) return "\uE8B7";
        if (heading.Contains("speed", StringComparison.OrdinalIgnoreCase) || heading.Contains("driving", StringComparison.OrdinalIgnoreCase)) return "\uEC4A";
        return "\uE713";
    }

    public static UIElement Section(string heading, params UIElement[] elements)
    {
        var stack = Stack(2);
        var headingRow = new Grid { ColumnSpacing = 3 };
        headingRow.ColumnDefinitions.Add(new ColumnDefinition { Width=GridLength.Auto });
        headingRow.ColumnDefinitions.Add(new ColumnDefinition { Width=new GridLength(1,GridUnitType.Star) });
        headingRow.ColumnDefinitions.Add(new ColumnDefinition { Width=GridLength.Auto });
        headingRow.Children.Add(new FontIcon { Glyph = SectionGlyph(heading), FontSize = 12, Foreground = new SolidColorBrush(global::Windows.UI.Color.FromArgb(255, 35, 112, 205)) });
        var headingText = FitText(heading, 12, 9, true); headingText.Opacity = .76; Grid.SetColumn(headingText,1); headingRow.Children.Add(headingText);
        stack.Children.Add(headingRow);
        foreach (var element in elements) stack.Children.Add(element);
        var card = Card(stack);
        card.Tag = heading switch {
            "Elapsed" or "Size" or "Keys" or "Mouse moves" or "Clicks" or "Scroll events" or "Actual FPS" => 0,
            "Capture source" or "Screenshots" or "Recorded controls" or "Recording folder" or "Timestamped events" or "Optional detection during recording" or "Latest session" or "Speedometer OCR and dataset tools" or "Dataset and checkpoints" or "Additional options" or "Dataset keyboard vocabulary" or "Project and model" or "Inference and keyboard prediction" or "Human corrections" or "Driving assistance · YOLO + MLP" or "Keyboard and mouse actions" => 1,
            "Model configuration" or "Preprocessing and training" or "Live playback telemetry" => 2,
            "Recorded dataset" => 4,
            "Live recording preview" or "Prediction preview" or "Session length distribution (frames)" or "Diagnostics" or "Scheduled actions" => 2,
            "Training and validation loss" or "YOLO detection examples" => 4,
            "Frames per minute" or "Input events per minute" or "Executed mouse movements · normalized dx / dy" => 4,
            _ => 2
        };
        if (heading is "Capture source" or "Screenshots" or "Timestamped events" or "Optional detection during recording" or "Additional options" or "Human corrections" or "Driving assistance · YOLO + MLP") {
            var chevron = Text("▾", 13);
            Grid.SetColumn(chevron,2); headingRow.Children.Add(chevron);
            stack.Children.RemoveAt(0);
            var header = new Button { Content = headingRow, Background = new SolidColorBrush(Colors.Transparent), HorizontalAlignment = HorizontalAlignment.Stretch, HorizontalContentAlignment = HorizontalAlignment.Stretch, Padding = new Thickness(0), MinHeight = 16 };
            var inner = Stack(1);
            while (stack.Children.Count > 0) { var child = stack.Children[0]; stack.Children.RemoveAt(0); inner.Children.Add(child); }
            stack.Children.Add(header); stack.Children.Add(inner);
            header.Click += (_, _) => { bool expanded = inner.Visibility == Visibility.Visible; inner.Visibility = expanded ? Visibility.Collapsed : Visibility.Visible; chevron.Text = expanded ? "▸" : "▾"; card.Tag = 1; card.InvalidateMeasure(); if (card.Parent is WorkspaceMosaic mosaic) mosaic.InvalidateMeasure(); };
        }
        if (card.Tag is int span && span >= 0) { card.Child = null; card.Child = new ScrollViewer { Content = stack, VerticalScrollBarVisibility = ScrollBarVisibility.Auto, HorizontalScrollBarVisibility = ScrollBarVisibility.Disabled, ZoomMode = ZoomMode.Disabled }; }
        return card;
    }

    public static UIElement FillPanel(string heading, UIElement content, int size, params UIElement[] top)
    {
        var grid=new Grid { RowSpacing=4 };
        grid.RowDefinitions.Add(new RowDefinition { Height=GridLength.Auto });
        var header=Stack(3); header.Children.Add(Text(heading,12,true));
        foreach(var item in top) header.Children.Add(item);
        grid.Children.Add(header);
        grid.RowDefinitions.Add(new RowDefinition { Height=new GridLength(1,GridUnitType.Star) });
        var host=new Border { Child=content, VerticalAlignment=VerticalAlignment.Stretch, HorizontalAlignment=HorizontalAlignment.Stretch };
        Grid.SetRow(host,1);grid.Children.Add(host);
        var card=Card(grid);card.Tag=size;return card;
    }

    public static UIElement Sized(UIElement element, int size)
    {
        if (size < 0 || size > 4) size = 2;
        if (element is FrameworkElement f) f.Tag = size;
        if (element is Border b && b.Child is StackPanel stack) { b.Child = null; b.Child = new ScrollViewer { Content = stack, VerticalScrollBarVisibility = ScrollBarVisibility.Auto, HorizontalScrollBarVisibility = ScrollBarVisibility.Disabled }; }
        return element;
    }

    public static Button Action(string title, string glyph, RoutedEventHandler action)
    {
        var button = Button(title, action);
        var stack = Stack(6);
        stack.HorizontalAlignment = HorizontalAlignment.Center;
        stack.Children.Add(new FontIcon { Glyph = glyph, FontSize = 25, HorizontalAlignment = HorizontalAlignment.Center });
        var caption = Text(title, 12, true);
        caption.TextAlignment = TextAlignment.Center;
        stack.Children.Add(caption);
        button.Content = stack;
        button.Tag = 0;
        button.HorizontalAlignment = HorizontalAlignment.Stretch;
        button.VerticalAlignment = VerticalAlignment.Stretch;
        button.HorizontalContentAlignment = HorizontalAlignment.Center;
        button.VerticalContentAlignment = VerticalAlignment.Center;
        button.Background = Glass(false);
        button.BorderBrush = new SolidColorBrush(global::Windows.UI.Color.FromArgb(180,255,255,255));
        button.BorderThickness = new Thickness(1);
        button.Foreground = new SolidColorBrush(title.StartsWith("Stop") ? global::Windows.UI.Color.FromArgb(255,185,38,48) : global::Windows.UI.Color.FromArgb(255,35,112,205));
        button.CornerRadius = new CornerRadius(8);
        void Theme() { button.Background = Glass(button.ActualTheme == ElementTheme.Dark); }
        button.Loaded += (_,_) => Theme();
        button.ActualThemeChanged += (_,_) => Theme();
        return button;
    }

    public static UIElement ImagePreview(Image image, string title)
    {
        var button = new Button { Content = image, Padding = new Thickness(0), HorizontalAlignment = HorizontalAlignment.Stretch, HorizontalContentAlignment = HorizontalAlignment.Stretch, Background = new SolidColorBrush(Colors.Transparent) };
        button.Click += async (_,_) => {
            if (image.Source is null || button.XamlRoot is null) return;
            var preview = new Image { Source = image.Source, Stretch = Stretch.Uniform };
            var scroll = new ScrollViewer { Content = preview, ZoomMode = ZoomMode.Enabled, MinZoomFactor = 1, MaxZoomFactor = 8, HorizontalScrollBarVisibility = ScrollBarVisibility.Auto, VerticalScrollBarVisibility = ScrollBarVisibility.Auto, Width = Math.Max(240,button.XamlRoot.Size.Width - 120), Height = Math.Max(180,button.XamlRoot.Size.Height - 180) };
            var fit = Button("Fit", (_,_) => scroll.ChangeView(0,0,1));
            var plus = Button("+", (_,_) => scroll.ChangeView(null,null,Math.Min(8,scroll.ZoomFactor*1.25f)));
            var minus = Button("−", (_,_) => scroll.ChangeView(null,null,Math.Max(1,scroll.ZoomFactor/1.25f)));
            var panel = Stack(4); panel.Children.Add(Row(minus,plus,fit)); panel.Children.Add(scroll);
            await new ContentDialog { Title = title, Content = panel, CloseButtonText = "Close", XamlRoot = button.XamlRoot }.ShowAsync();
        };
        return button;
    }

    public static UIElement Metric(string heading, TextBlock value)
    {
        value.FontSize = 23;
        value.FontWeight = Microsoft.UI.Text.FontWeights.SemiBold;
        var tile = Card(Stack(4));
        var content = (StackPanel)tile.Child;
        content.Children.Add(Text(heading, 12));
        content.Children.Add(value);
        tile.Tag = 1;
        return tile;
    }

    public static UIElement Row(params UIElement[] elements)
    {
        var panel = new WorkspaceFlow { Gap = 4 };
        foreach (var element in elements) panel.Children.Add(element);
        return panel;
    }

    public static global::Windows.UI.Color Accent(string page) => page switch {
        "recording" => global::Windows.UI.Color.FromArgb(255,224,57,125),
        "training" => global::Windows.UI.Color.FromArgb(255,35,112,205),
        "play" => global::Windows.UI.Color.FromArgb(255,0,145,150),
        "benchmark" => global::Windows.UI.Color.FromArgb(255,137,80,205),
        "experiments" => global::Windows.UI.Color.FromArgb(255,92,91,204),
        "architecture" => global::Windows.UI.Color.FromArgb(255,0,145,165),
        "education" => global::Windows.UI.Color.FromArgb(255,0,137,125),
        _ => global::Windows.UI.Color.FromArgb(255,35,112,205)
    };
    public static void ApplyAccent(DependencyObject root,string page)
    {
        var brush=new SolidColorBrush(Accent(page));
        void Visit(DependencyObject node) {
            if(node is FontIcon icon) icon.Foreground=brush;
            if(node is Button button && button.Tag is int tag && tag==0 && button.Content is StackPanel) {
                button.Foreground=brush;
                button.Resources["ButtonForegroundPointerOver"]=brush;
                button.Resources["ButtonForegroundPressed"]=brush;
            }
            for(int i=0;i<VisualTreeHelper.GetChildrenCount(node);i++)Visit(VisualTreeHelper.GetChild(node,i));
        }
        Visit(root);
    }

    public static UIElement Heading(string title, string subtitle, string glyph, string? shortcut = null)
    {
        var row = new StackPanel { Orientation = Orientation.Horizontal, Spacing = 12 };
        row.Children.Add(new FontIcon { Glyph = glyph, FontSize = 28, VerticalAlignment = VerticalAlignment.Center });
        var labels = Stack(2); labels.Children.Add(Text(title, 26, true)); labels.Children.Add(Text(subtitle, 13)); row.Children.Add(labels);
        var header = new Grid { ColumnSpacing=12 };
        header.ColumnDefinitions.Add(new ColumnDefinition { Width=new GridLength(1,GridUnitType.Star) });
        header.ColumnDefinitions.Add(new ColumnDefinition { Width=GridLength.Auto });
        header.Children.Add(row);
        if(shortcut is not null) {
            var key = new Border { CornerRadius=new CornerRadius(8), Padding=new Thickness(14,5,14,5), Background=new SolidColorBrush(global::Windows.UI.Color.FromArgb(235,230,240,250)), Child=new TextBlock { Text="F8", FontSize=28, FontWeight=Microsoft.UI.Text.FontWeights.Bold, Foreground=new SolidColorBrush(global::Windows.UI.Color.FromArgb(255,20,45,75)), HorizontalAlignment=HorizontalAlignment.Center } };
            var hint=Stack(2);hint.Children.Add(key);hint.Children.Add(Text(shortcut,11));Grid.SetColumn(hint,1);header.Children.Add(hint);
        }
        var card = Card(header); card.Tag = -1; return card;
    }

    private static readonly Dictionary<string,string> HelpTopics = new(StringComparer.OrdinalIgnoreCase) {
        ["Learning rate"]="learning-rate", ["Epochs"]="epochs", ["Batch size"]="batch-size", ["Dropout"]="dropout", ["Capture source"]="capture-source", ["Recorded controls"]="recorded-controls", ["Image augmentation"]="augmentation", ["Target model quality"]="quality", ["Recurrent backpropagation"]="tbptt", ["Prefetch"]="prefetch", ["Image cache"]="cache", ["Loss function"]="loss", ["Training approach"]="advanced", ["Speedometer OCR"]="ocr", ["Driving assistance"]="driving-assistance", ["Detection confidence"]="confidence", ["Resolution"]="resolution", ["FPS"]="fps", ["Keyboard settings"]="keyboard-classes", ["Dataset input distribution"]="distribution", ["Gradient accumulation"]="gradient-accumulation", ["Weight initialization"]="initialization", ["Recurrent state"]="gru", ["Accuracy"]="accuracy", ["Precision"]="precision", ["Recall"]="recall", ["F1"]="f1"
    };
    private static UIElement HelpLabel(string label, TextBlock text)
    {
        if (!HelpTopics.TryGetValue(label,out var id)) return text;
        var row = new StackPanel { Orientation=Orientation.Horizontal, Spacing=3, VerticalAlignment=VerticalAlignment.Center };
        row.Children.Add(text);
        var info = Button("ⓘ", async (sender,_) => { if(sender is FrameworkElement element && element.XamlRoot is { } root) await new KnowledgeLibrary().OpenTopic(id,root); });
        info.Padding=new Thickness(2,0,2,0);info.MinHeight=14;info.Height=14;info.FontSize=10;ToolTipService.SetToolTip(info,"Learn about "+label);row.Children.Add(info);return row;
    }

    public static UIElement InlineField(string label, UIElement editor)
    {
        if (label.Length > 20) return Field(label,editor);
        var grid = new Grid { ColumnSpacing = 3 };
        grid.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        grid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        var title = FitText(label, 12, 9); title.VerticalAlignment = VerticalAlignment.Center;
        title.TextTrimming = TextTrimming.CharacterEllipsis;
        grid.Children.Add(HelpLabel(label,title));
        if (editor is FrameworkElement field) Grid.SetColumn(field, 1);
        else { var host = new Border { Child = editor }; Grid.SetColumn(host, 1); grid.Children.Add(host); return grid; }
        grid.Children.Add(editor);
        if (editor is FrameworkElement element) { element.HorizontalAlignment = HorizontalAlignment.Stretch; element.MinWidth = 0; element.MaxWidth = 160; }
        return grid;
    }

    public static UIElement Field(string label, UIElement editor)
    {
        var panel = Stack(1);
        panel.Children.Add(HelpLabel(label,Text(label, 12)));
        if(editor is FrameworkElement field){field.HorizontalAlignment=HorizontalAlignment.Stretch;field.MinWidth=0;}
        panel.Children.Add(editor);
        return panel;
    }

    public static ComboBox Choice(string[] choices, int selected = 0)
    {
        var combo = new ComboBox { MinWidth = 0, MinHeight = 20, Height = 20, FontSize = 12, CornerRadius = new CornerRadius(6), Padding = new Thickness(5,0,5,0), HorizontalAlignment = HorizontalAlignment.Stretch };
        foreach (var text in choices) combo.Items.Add(text);
        combo.SelectedIndex = selected;
        FitEditor(combo, () => combo.SelectedItem?.ToString() ?? combo.PlaceholderText ?? "", 34);
        return combo;
    }

    public static string Chosen(ComboBox combo) => combo.SelectedItem?.ToString() ?? "";

    public static TextBox Entry(string value = "", string placeholder = "")
        { var entry = new TextBox { Text = value, PlaceholderText = placeholder, MinWidth = 0, MinHeight = 20, Height = 20, FontSize = 12, CornerRadius = new CornerRadius(6), Padding = new Thickness(5,1,5,1) }; FitEditor(entry, () => string.IsNullOrEmpty(entry.Text) ? entry.PlaceholderText : entry.Text); return entry; }

    public static Button Button(string label, RoutedEventHandler action)
    {
        var result = new Button { Content = label, Padding = new Thickness(4, 1, 4, 1), CornerRadius = new CornerRadius(9), Background = new SolidColorBrush(Colors.Transparent) };
        if (label.StartsWith("Start", StringComparison.OrdinalIgnoreCase) || label.StartsWith("Preprocess", StringComparison.OrdinalIgnoreCase)) {
            result.Background = new SolidColorBrush(global::Windows.UI.Color.FromArgb(255, 30, 112, 205));
            result.Foreground = new SolidColorBrush(Colors.White);
        } else if (label.StartsWith("Stop", StringComparison.OrdinalIgnoreCase)) {
            result.Foreground = new SolidColorBrush(global::Windows.UI.Color.FromArgb(255, 185, 38, 48));
        }
        result.Resources["ButtonBackgroundPointerOver"] = new SolidColorBrush(global::Windows.UI.Color.FromArgb(245,225,235,248));
        result.Resources["ButtonForegroundPointerOver"] = new SolidColorBrush(global::Windows.UI.Color.FromArgb(255,20,45,75));
        result.Resources["ButtonBackgroundPressed"] = new SolidColorBrush(global::Windows.UI.Color.FromArgb(255,195,215,240));
        result.Resources["ButtonForegroundPressed"] = new SolidColorBrush(global::Windows.UI.Color.FromArgb(255,20,45,75));
        result.Click += action;
        return result;
    }

    public static string Value(System.Text.Json.Nodes.JsonNode? node, string fallback = "—")
        => node?.ToString() ?? fallback;

    public static double Number(System.Text.Json.Nodes.JsonNode? node, double fallback = 0)
        => double.TryParse(node?.ToString(), System.Globalization.NumberStyles.Float,
            System.Globalization.CultureInfo.InvariantCulture, out var result) ? result : fallback;

    public static int Integer(System.Text.Json.Nodes.JsonNode? node, int fallback = 0)
        => int.TryParse(node?.ToString(), out var result) ? result : fallback;
}