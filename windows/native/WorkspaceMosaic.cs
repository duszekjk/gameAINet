using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Media;
using Microsoft.UI.Xaml.Media.Imaging;

namespace GameAINet.Native;

// Reflows existing controls without reconstructing them or losing editor state.
internal sealed class WorkspaceMosaic : Panel
{
    private const double Gap = 10;
    private const double Unit = 144;
    private readonly List<(UIElement child, global::Windows.Foundation.Rect rect)> _layout = new();
    private double _measuredWidth;
    private string _filter = "";
    public void Filter(string query) { _filter = query.Trim(); InvalidateMeasure(); }
    private static bool Matches(UIElement element, string query) {
        if (element is TextBlock text && text.Text.Contains(query, StringComparison.OrdinalIgnoreCase)) return true;
        if (element is ContentControl content && content.Content is string label && label.Contains(query, StringComparison.OrdinalIgnoreCase)) return true;
        for (int i=0;i<VisualTreeHelper.GetChildrenCount(element);i++) if (VisualTreeHelper.GetChild(element,i) is UIElement child && Matches(child,query)) return true;
        return false;
    }
    private readonly Dictionary<UIElement, global::Windows.Foundation.Rect> _previous = new();
    private double Build(double width, bool measure)
    {
        width = Math.Max(1, width);
        int columns = Math.Clamp((int)((width + Gap) / Unit), 1, 24);
        if (width >= 720) columns = Math.Max(8, columns);
        double cell = (width - Gap * (columns - 1)) / columns;
        var occupied = new HashSet<(int x,int y)>();
        _layout.Clear();
        int bottom = 0;
        foreach (var child in Children) {
            if (child.Visibility == Visibility.Collapsed) continue;
            if (_filter.Length > 0 && child is FrameworkElement searchable && searchable.Tag is not -1 && !Matches(child,_filter)) { if (!measure) child.Arrange(new global::Windows.Foundation.Rect(-10000,-10000,0,0)); continue; }
            int size = child is FrameworkElement f && f.Tag is int n ? n : 8;
            int preferred = size switch { -2 or -1 or 8 => columns, 0 => 1, 1 => 2, 2 => 4, _ => 8 };
            int span = Math.Min(preferred, columns);
            if (size == 1 && columns >= 4 && child is not Border) span = Math.Max(span, 2);
            double w = cell * span + Gap * (span - 1);
            if (measure) child.Measure(new global::Windows.Foundation.Size(w, double.PositiveInfinity));
            int minimum = size switch { 2 => 2, 4 => 4, _ => 1 };
            int rows = size is 8 or -1 or -2 ? Math.Max(1, (int)Math.Ceiling((child.DesiredSize.Height + Gap) / (cell + Gap))) : minimum;
            if (measure && size is not (8 or -1 or -2)) child.Measure(new global::Windows.Foundation.Size(w, rows*(cell+Gap)-Gap));
            if (size is -1 or -2) {
                double height = size == -1 ? Math.Max(76, child.DesiredSize.Height) : child.DesiredSize.Height;
                int reserved = Math.Max(1, (int)Math.Ceiling((height + Gap)/(cell+Gap)));
                _layout.Add((child,new global::Windows.Foundation.Rect(0,bottom*(cell+Gap),width,height)));
                for(int j=0;j<reserved;j++) for(int i=0;i<columns;i++) occupied.Add((i,bottom+j));
                bottom += reserved; continue;
            }
            int x = 0, y = 0;
            bool found = false;
            for (y = 0; y <= bottom && !found; y++) {
                for (x = 0; x <= columns-span; x++) {
                    bool free = true;
                    for (int j=0;j<rows && free;j++)
                        for (int i=0;i<span;i++)
                            if (occupied.Contains((x+i,y+j))) { free=false; break; }
                    if (free) { found=true; break; }
                }
            }
            y--;
            for (int j=0;j<rows;j++) for(int i=0;i<span;i++) occupied.Add((x+i,y+j));
            bottom = Math.Max(bottom,y+rows);
            _layout.Add((child,new global::Windows.Foundation.Rect(x*(cell+Gap),y*(cell+Gap),w,rows*(cell+Gap)-Gap)));
        }
        return Math.Max(0,bottom*(cell+Gap)-Gap);
    }
    protected override global::Windows.Foundation.Size MeasureOverride(global::Windows.Foundation.Size available)
    {
        _measuredWidth = double.IsFinite(available.Width) ? available.Width : 1000;
        return new global::Windows.Foundation.Size(_measuredWidth, Build(_measuredWidth, true));
    }
    protected override global::Windows.Foundation.Size ArrangeOverride(global::Windows.Foundation.Size final)
    {
        if (Math.Abs(final.Width - _measuredWidth) > 1) Build(final.Width, false);
        foreach (var child in Children) if (!_layout.Any(x => x.child == child)) child.Arrange(new global::Windows.Foundation.Rect(-10000,-10000,0,0));
        foreach (var item in _layout) {
            item.child.Arrange(item.rect);
            if (_previous.TryGetValue(item.child, out var old) && item.child is FrameworkElement element && (Math.Abs(old.X-item.rect.X)>2 || Math.Abs(old.Y-item.rect.Y)>2)) {
                var transform = new TranslateTransform { X = old.X-item.rect.X, Y = old.Y-item.rect.Y };
                element.RenderTransform = transform;
                var animation = new Microsoft.UI.Xaml.Media.Animation.Storyboard();
                foreach (var axis in new[] { "X", "Y" }) {
                    var motion = new Microsoft.UI.Xaml.Media.Animation.DoubleAnimation { To = 0, Duration = new Duration(TimeSpan.FromMilliseconds(220)), EnableDependentAnimation = true, EasingFunction = new Microsoft.UI.Xaml.Media.Animation.CubicEase { EasingMode = Microsoft.UI.Xaml.Media.Animation.EasingMode.EaseOut } };
                    Microsoft.UI.Xaml.Media.Animation.Storyboard.SetTarget(motion, transform);
                    Microsoft.UI.Xaml.Media.Animation.Storyboard.SetTargetProperty(motion, axis);
                    animation.Children.Add(motion);
                }
                animation.Begin();
            }
        }
        _previous.Clear();
        foreach (var item in _layout) _previous[item.child] = item.rect;
        return final;
    }
}

internal sealed class WorkspaceFlow : Panel
{
    public double Gap { get; set; } = 8;
    protected override global::Windows.Foundation.Size MeasureOverride(global::Windows.Foundation.Size available)
    {
        double width = double.IsFinite(available.Width) ? Math.Max(1, available.Width) : 1000;
        double x = 0, y = 0, row = 0;
        foreach (var child in Children) {
            if (child.Visibility == Visibility.Collapsed) continue;
            child.Measure(new global::Windows.Foundation.Size(width, double.PositiveInfinity));
            double w = Math.Min(width, child.DesiredSize.Width);
            if (x > 0 && x + w > width) { y += row + Gap; x = 0; row = 0; }
            x += w + Gap; row = Math.Max(row, child.DesiredSize.Height);
        }
        return new global::Windows.Foundation.Size(width, y + row);
    }
    protected override global::Windows.Foundation.Size ArrangeOverride(global::Windows.Foundation.Size final)
    {
        double x = 0, y = 0, row = 0;
        foreach (var child in Children) {
            if (child.Visibility == Visibility.Collapsed) continue;
            double w = Math.Min(final.Width, child.DesiredSize.Width);
            if (x > 0 && x + w > final.Width) { y += row + Gap; x = 0; row = 0; }
            child.Arrange(new global::Windows.Foundation.Rect(x, y, w, child.DesiredSize.Height));
            x += w + Gap; row = Math.Max(row, child.DesiredSize.Height);
        }
        return final;
    }
}
