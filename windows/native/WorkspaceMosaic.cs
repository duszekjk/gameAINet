using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Media;
using Microsoft.UI.Xaml.Media.Imaging;

namespace GameAINet.Native;

// Reflows existing controls without reconstructing them or losing editor state.
internal sealed class WorkspaceMosaic : Panel
{
    private const double Gap = 12;
    protected override global::Windows.Foundation.Size MeasureOverride(global::Windows.Foundation.Size available)
    {
        double width = double.IsFinite(available.Width) ? available.Width : 1000;
        int columns = Math.Max(1, Math.Min(4, (int)((width + Gap) / 340)));
        double unit = Math.Max(1, (width - Gap * (columns - 1)) / columns);
        double y = 0, rowHeight = 0;
        int column = 0;
        foreach (var child in Children)
        {
            if (child.Visibility == Visibility.Collapsed) continue;
            int span = child is FrameworkElement f && f.Tag is int n ? Math.Clamp(n, 1, columns) : columns;
            if (column + span > columns) { y += rowHeight + Gap; column = 0; rowHeight = 0; }
            child.Measure(new global::Windows.Foundation.Size(unit * span + Gap * (span - 1), double.PositiveInfinity));
            rowHeight = Math.Max(rowHeight, child.DesiredSize.Height);
            column += span;
        }
        return new global::Windows.Foundation.Size(width, y + rowHeight);
    }
    protected override global::Windows.Foundation.Size ArrangeOverride(global::Windows.Foundation.Size final)
    {
        int columns = Math.Max(1, Math.Min(4, (int)((final.Width + Gap) / 340)));
        double unit = Math.Max(1, (final.Width - Gap * (columns - 1)) / columns);
        double y = 0, rowHeight = 0;
        int column = 0;
        foreach (var child in Children)
        {
            if (child.Visibility == Visibility.Collapsed) continue;
            int span = child is FrameworkElement f && f.Tag is int n ? Math.Clamp(n, 1, columns) : columns;
            if (column + span > columns) { y += rowHeight + Gap; column = 0; rowHeight = 0; }
            child.Arrange(new global::Windows.Foundation.Rect(column * (unit + Gap), y, unit * span + Gap * (span - 1), child.DesiredSize.Height));
            rowHeight = Math.Max(rowHeight, child.DesiredSize.Height);
            column += span;
        }
        return final;
    }
}
