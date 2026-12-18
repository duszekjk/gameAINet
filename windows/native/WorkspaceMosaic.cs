using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Media;
using Microsoft.UI.Xaml.Media.Imaging;

namespace GameAINet.Native;

// Reflows existing controls without reconstructing them or losing editor state.
internal sealed class WorkspaceMosaic : Panel
{
    private const double Gap = 12;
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
    private record Cell(int Index, int Columns, int Rows) { public int Area => Columns * Rows; }
    private record Placement(int Index, int X, int Y, int W, int H);
    private record Plan(int Columns, List<Placement> Items);
    private readonly Dictionary<string, Plan> _plans = new();
    private string? _lastSignature;
    private readonly Dictionary<string, System.Threading.CancellationTokenSource> _pendingKeys = new();
    private readonly HashSet<string> _activeKeys = new();
    private Plan? _lastPlan;
    

    private static Plan Pack(Cell[] cells, int columns, int[] order, bool right)
    {
        var occupied = new List<ulong>();
        var items = new List<Placement>();
        foreach (int i in order) {
            var c = cells[i];
            ulong mask = (1UL << c.Columns) - 1;
            for (int y = 0;; y++) {
                while (occupied.Count < y+c.Rows) occupied.Add(0);
                bool found = false;
                for (int j=0;j<=columns-c.Columns;j++) {
                    int x = right ? columns-c.Columns-j : j;
                    ulong bits = mask << x;
                    bool free = true;
                    for (int k=0;k<c.Rows;k++) if ((occupied[y+k]&bits)!=0) { free=false; break; }
                    if (!free) continue;
                    for (int k=0;k<c.Rows;k++) occupied[y+k] |= bits;
                    items.Add(new Placement(c.Index,x,y,c.Columns,c.Rows));
                    found=true; break;
                }
                if (found) break;
            }
        }
        return new Plan(columns,items);
    }
    private static Plan Optimize(Cell[] cells, double width, double height, System.Threading.CancellationToken token)
    {
        var watch = System.Diagnostics.Stopwatch.StartNew();
        if (cells.Length==0) return new Plan(1,new());
        int min=cells.Max(c=>c.Columns), max=Math.Max(min,(int)Math.Clamp(width/(144*.99),1,64));
        var original=Enumerable.Range(0,cells.Length).ToArray();
        var orders=new List<int[]> { original, original.OrderByDescending(i=>cells[i].Area).ThenBy(i=>i).ToArray() };
        for(int i=1;i<cells.Length;i++) if(cells[i].Columns>=4)
            foreach(int d in new[]{1,2,4,8}) if(d<=i) {
                var order=original.ToList(); order.RemoveAt(i); order.Insert(i-d,i); orders.Add(order.ToArray());
            }
        var ranks=cells.Select((c,i)=>(c.Index,i)).ToDictionary(x=>x.Index,x=>x.i);
        int area=cells.Sum(c=>c.Area);
        double available=Math.Max(1,height-110), bestScore=double.PositiveInfinity;
        Plan? best=null;
        for(int columns=max;columns>=min;columns--)
            foreach(var order in orders)
                foreach(bool right in new[]{false,true}) {
                    if(best!=null && (token.IsCancellationRequested || watch.Elapsed.TotalSeconds>=1)) return best;
                    var plan=Pack(cells,columns,order,right);
                    int rows=Math.Max(1,plan.Items.Max(p=>p.Y+p.H));
                    double pitch=width/columns, scale=pitch/144, h=rows*pitch;
                    double empty=(double)(columns*rows-area)/(columns*rows);
                    int displacement=plan.Items.OrderBy(p=>p.Y).ThenBy(p=>p.X).Select((p,i)=>Math.Abs(i-ranks[p.Index])).Sum();
                    double score=Math.Max(0,h/available-1)*4+h/available*.5+empty*1.5
                        +(double)displacement/Math.Max(1,cells.Length*cells.Length)*.8
                        +Math.Max(0,scale-1)*2+Math.Max(0,.85-scale)*6;
                    if(score<bestScore) { best=plan; bestScore=score; }
                }
        return best!;
    }
    private Plan GetPlan(Cell[] cells, double width, double height)
    {
        string signature=string.Join(";",cells.Select(c=>$"{c.Index},{c.Columns},{c.Rows}"));
        int w=Math.Max(1,(int)(Math.Min(100000,width)/32)*32);
        int h=Math.Max(1,(int)(Math.Min(100000,height)/32)*32);
        string key=$"{w}:{h}:{signature}";
        _activeKeys.Add(key);
        if(_plans.TryGetValue(key,out var cached)) return cached;
        if(!_pendingKeys.ContainsKey(key)) {
            var cancellation=new System.Threading.CancellationTokenSource();
            _pendingKeys[key]=cancellation;
            
            var dispatcher=DispatcherQueue;
            _=System.Threading.Tasks.Task.Run(()=>{
                var plan=Optimize(cells,w,h,cancellation.Token);
                dispatcher.TryEnqueue(()=>{
                    if(!_pendingKeys.TryGetValue(key,out var current) || !ReferenceEquals(current,cancellation)) return;
                    _pendingKeys.Remove(key);
                    if(cancellation.IsCancellationRequested || !_activeKeys.Contains(key)) return;
                    if(_plans.Count>=24) _plans.Clear();
                    _plans[key]=plan; _lastSignature=signature; _lastPlan=plan;
                    InvalidateMeasure();
                });
            });
        }
        if(_lastSignature==signature && _lastPlan!=null) return _lastPlan;
        int columns=Math.Max(cells.Select(c=>c.Columns).DefaultIfEmpty(1).Max(),(int)Math.Clamp(width/144,1,64));
        int x=0,y=0,shelf=0;
        var items=new List<Placement>();
        foreach(var c in cells) {
            if(x+c.Columns>columns) { y+=shelf; x=0; shelf=0; }
            items.Add(new Placement(c.Index,x,y,c.Columns,c.Rows));
            x+=c.Columns; shelf=Math.Max(shelf,c.Rows);
        }
        return new Plan(columns,items);
    }
    private double Build(double width, bool measure)
    {
        width=Math.Max(1,width);
        double viewportHeight=800;
        for(DependencyObject? parent=this;parent!=null;parent=VisualTreeHelper.GetParent(parent))
            if(parent is ScrollViewer scroll && scroll.ViewportHeight>0 && double.IsFinite(scroll.ViewportHeight)) { viewportHeight=scroll.ViewportHeight; break; }
        var cells=new List<Cell>();
        _activeKeys.Clear();
        _layout.Clear();
        double offset=0;
        // Full-width, intrinsically sized Windows headers remain outside the mosaic.
        void Flush() {
            if(cells.Count==0) return;
            var plan=GetPlan(cells.ToArray(),width,viewportHeight);
            double pitch=width/plan.Columns;
            foreach(var p in plan.Items) {
                var child=Children[p.Index];
                double w=Math.Max(1,p.W*pitch-Gap), h=Math.Max(1,p.H*pitch-Gap);
                if(measure) child.Measure(new global::Windows.Foundation.Size(w,h));
                _layout.Add((child,new global::Windows.Foundation.Rect(p.X*pitch+Gap/2,offset+p.Y*pitch+Gap/2,w,h)));
            }
            offset+=plan.Items.Select(p=>p.Y+p.H).DefaultIfEmpty(0).Max()*pitch;
            cells.Clear();
        }
        for(int i=0;i<Children.Count;i++) {
            var child=Children[i];
            if(child.Visibility==Visibility.Collapsed) continue;
            int size=child is FrameworkElement f && f.Tag is int n?n:2;
            if(_filter.Length>0 && size!=-1 && !Matches(child,_filter)) continue;
            if(size is -1 or -2) {
                Flush();
                if(measure) child.Measure(new global::Windows.Foundation.Size(width,double.PositiveInfinity));
                double h=Math.Max(size==-1?76:1,child.DesiredSize.Height);
                _layout.Add((child,new global::Windows.Foundation.Rect(0,offset,width,h)));
                offset+=h+Gap;
            } else {
                if(size<0 || size>4) size=2;
                cells.Add(new Cell(i,size switch {0=>1,1=>2,2=>4,_=>8},size switch {2=>2,4=>4,_=>1}));
            }
        }
        Flush();
        foreach(var key in _pendingKeys.Keys.Where(key=>!_activeKeys.Contains(key)).ToArray()) {
            _pendingKeys[key].Cancel();
            _pendingKeys.Remove(key);
        }
        return offset;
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
