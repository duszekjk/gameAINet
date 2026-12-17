using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Media;
using Microsoft.UI.Xaml.Media.Imaging;

namespace GameAINet.Native;

// Reflows existing controls without reconstructing them or losing editor state.
internal sealed class WorkspaceMosaic : Panel
{
    private const double Gap = 10;
    private const double Unit = 150;
    private readonly List<(UIElement child, global::Windows.Foundation.Rect rect)> _layout = new();
    private double _measuredWidth;
    private double Build(double width, bool measure)
    {
        width = Math.Max(1, width);
        int columns = Math.Clamp((int)((width + Gap) / (Unit + Gap)), 1, 8);
        double cell = (width - Gap * (columns - 1)) / columns;
        var heights = new double[columns];
        _layout.Clear();
        foreach (var child in Children) {
            if (child.Visibility == Visibility.Collapsed) continue;
            int span = child is FrameworkElement f && f.Tag is int n ? Math.Clamp(n * 2, 1, columns) : columns;
            double w = cell * span + Gap * (span - 1);
            if (measure) child.Measure(new global::Windows.Foundation.Size(w, double.PositiveInfinity));
            double h = child.DesiredSize.Height;
            int best = 0; double top = double.PositiveInfinity;
            for (int c = 0; c <= columns - span; c++) {
                double y = 0;
                for (int j = c; j < c + span; j++) y = Math.Max(y, heights[j]);
                if (y < top) { top = y; best = c; }
            }
            _layout.Add((child, new global::Windows.Foundation.Rect(best * (cell + Gap), top, w, h)));
            for (int j = best; j < best + span; j++) heights[j] = top + h + Gap;
        }
        return Math.Max(0, heights.Max() - Gap);
    }
    protected override global::Windows.Foundation.Size MeasureOverride(global::Windows.Foundation.Size available)
    {
        _measuredWidth = double.IsFinite(available.Width) ? available.Width : 1000;
        return new global::Windows.Foundation.Size(_measuredWidth, Build(_measuredWidth, true));
    }
    protected override global::Windows.Foundation.Size ArrangeOverride(global::Windows.Foundation.Size final)
    {
        if (Math.Abs(final.Width - _measuredWidth) > 1) Build(final.Width, false);
        foreach (var item in _layout) item.child.Arrange(item.rect);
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
