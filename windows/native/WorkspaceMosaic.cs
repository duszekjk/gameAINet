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
        int columns = Math.Clamp((int)((width + Gap) / (Unit + Gap)), 1, 16);
        // Keep cells wide enough for compact controls; do not force eight columns at narrow widths.
        if (width >= 1120) columns = Math.Max(8, columns);
        double cell = Math.Max(1, (width - Gap * (columns - 1)) / columns);
        var occupied = new HashSet<(int x,int y)>();
        _layout.Clear();
        int bottom = 0, floor = 0;
        double offset = 0;
        foreach (var child in Children) {
            if (child.Visibility == Visibility.Collapsed) continue;
            int size = child is FrameworkElement f && f.Tag is int n ? n : 8;
            if (_filter.Length > 0 && size != -1 && !Matches(child,_filter)) continue;
            int span = Math.Min(columns, size switch { -2 or -1 or 8 => columns, 0 => 1, 1 => 2, 2 => 4, _ => 8 });
            double panelWidth = cell * span + Gap * (span - 1);
            if (size is -1 or -2 or 8) {
                if (measure) child.Measure(new global::Windows.Foundation.Size(panelWidth, double.PositiveInfinity));
                double height = Math.Max(size == -1 ? 76 : 1, child.DesiredSize.Height);
                int rows = Math.Max(1, (int)Math.Ceiling((height + Gap)/(cell+Gap)));
                _layout.Add((child,new global::Windows.Foundation.Rect(0,offset+bottom*(cell+Gap),panelWidth,height)));
                offset += height + Gap - rows*(cell+Gap);
                bottom += rows; floor = bottom;
                continue;
            }
            int panelRows = size switch { 2 => 2, 4 => 4, _ => 1 };
            if (columns < 4 && size != 0) panelRows = Math.Max(panelRows, 2);
            double panelHeight = panelRows*(cell+Gap)-Gap;
            if (size == 1 && child is Border card && card.Child is ScrollViewer scroll && scroll.Content is UIElement content) {
                content.Measure(new global::Windows.Foundation.Size(Math.Max(1,panelWidth-card.Padding.Left-card.Padding.Right-2),double.PositiveInfinity));
                double needed=content.DesiredSize.Height+card.Padding.Top+card.Padding.Bottom+2;
                panelRows=Math.Max(panelRows,(int)Math.Ceiling((needed+Gap)/(cell+Gap)));
                panelHeight=panelRows*(cell+Gap)-Gap;
            }
            if (measure) child.Measure(new global::Windows.Foundation.Size(panelWidth,panelHeight));
            int bestX = 0, bestY = bottom;
            bool found = false;
            for (int y=floor;y<=bottom && !found;y++) {
                for (int x=0;x<=columns-span;x++) {
                    bool free = true;
                    for (int j=0;j<panelRows && free;j++)
                        for (int i=0;i<span;i++) if (occupied.Contains((x+i,y+j))) { free=false; break; }
                    if (free) { bestX=x; bestY=y; found=true; break; }
                }
            }
            for (int j=0;j<panelRows;j++) for(int i=0;i<span;i++) occupied.Add((bestX+i,bestY+j));
            bottom=Math.Max(bottom,bestY+panelRows);
            _layout.Add((child,new global::Windows.Foundation.Rect(bestX*(cell+Gap),offset+bestY*(cell+Gap),panelWidth,panelHeight)));
        }
        return _layout.Count == 0 ? 0 : _layout.Max(x=>x.rect.Y+x.rect.Height);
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
