using System.Text.Json.Nodes;
using Microsoft.UI;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Media;
using Microsoft.UI.Xaml.Shapes;
using Windows.Foundation;
namespace GameAINet.Native;

internal sealed class KnowledgeLibrary : UserControl
{
    private readonly JsonObject[] _topics;
    private readonly WorkspaceMosaic _tiles = new();
    private readonly ComboBox _category = Ui.Choice(new[]{"All","AI lesson","App help","Model guide","Engineering","Evaluation"});
    private readonly TextBox _search = Ui.Entry("", "Search topics");
    public KnowledgeLibrary()
    {
        Tag = -2; var layout = Ui.Stack(8); Content = layout;
        var path = System.IO.Path.Combine(AppContext.BaseDirectory,"knowledge-topics.json");
        _topics = File.Exists(path) ? (JsonNode.Parse(File.ReadAllText(path)) as JsonArray)?.OfType<JsonObject>().ToArray() ?? Array.Empty<JsonObject>() : Array.Empty<JsonObject>();
        layout.Children.Add(Ui.Row(Ui.Field("Content type",_category),_search));
        layout.Children.Add(_tiles);
        _category.SelectionChanged += (_,_) => Refresh();
        _search.TextChanged += (_,_) => Refresh();
        Refresh();
    }
    private void Refresh()
    {
        _tiles.Children.Clear();
        foreach(var topic in _topics) {
            string title=Ui.Value(topic["title"]), category=Ui.Value(topic["category"]);
            if (_category.SelectedIndex>0 && Ui.Chosen(_category)!=category) continue;
            if (!(title+" "+category).Contains(_search.Text,StringComparison.OrdinalIgnoreCase)) continue;
            var button=Ui.Action(title,category switch { "App help"=>"\uE897", "Model guide"=>"\uE950", "Engineering"=>"\uE713", "Evaluation"=>"\uE9D2", _=>"\uE82D" },async (_,_)=>await ShowTopic(topic));
            var content=(StackPanel)button.Content; content.Spacing=3; content.Children.Add(Ui.Text(category,10));
            _tiles.Children.Add(button);
        }
        if(_topics.Length==0) _tiles.Children.Add(Ui.Text("Knowledge content unavailable."));
    }
    internal async Task OpenTopic(string id, XamlRoot root)
    {
        var topic = _topics.FirstOrDefault(t => Ui.Value(t["id"]) == id);
        if (topic is not null) await ShowTopic(topic, root);
    }
    private async Task ShowTopic(JsonObject initial, XamlRoot? host = null)
    {
        var root = host ?? XamlRoot;
        if (root is null) return;
        var panel=Ui.Stack(12);
        var scroll=new ScrollViewer { Content=panel, Width=Math.Min(1500,Math.Max(280,root.Size.Width-100)), Height=Math.Min(850,Math.Max(240,root.Size.Height-120)), HorizontalScrollMode=ScrollMode.Disabled, HorizontalScrollBarVisibility=ScrollBarVisibility.Disabled };
        var dialog=new ContentDialog { Title=Ui.Value(initial["title"]), Content=scroll, CloseButtonText="Done", XamlRoot=root, FullSizeDesired=true, MaxWidth=Math.Max(280,root.Size.Width-32) };
        dialog.Resources["ContentDialogMaxWidth"]=Math.Max(280,root.Size.Width-32);
        dialog.Resources["ContentDialogMaxHeight"]=Math.Max(240,root.Size.Height-32);
        void Render(JsonObject topic) {
            panel.Children.Clear(); dialog.Title=Ui.Value(topic["title"]);
            panel.Children.Add(Ui.Text(Ui.Value(topic["category"]),12));
            foreach(var pair in new[]{("Definition","definition"),("Mathematical formulation","equation"),("Symbols and assumptions","symbols"),("Worked example","example"),("Tradeoffs and limitations","tradeoffs"),("GameAINet implementation","app")}) {
                panel.Children.Add(Ui.Text(pair.Item1,18,true));
                var text=Ui.Text(Ui.Value(topic[pair.Item2])); text.IsTextSelectionEnabled=true; panel.Children.Add(text);
                if(pair.Item2=="example") {
                    try { AddExperiment(panel,Ui.Value(topic["id"])); }
                    catch(Exception ex) { App.Log("Knowledge experiment: "+ex); panel.Children.Add(Ui.Text("Interactive example could not initialize: "+ex.Message)); }
                }
            }
            if (topic["notes"] is JsonArray notes && notes.Count > 0) { panel.Children.Add(Ui.Text("Implementation notes",18,true)); foreach(var note in notes) panel.Children.Add(Ui.Text("• "+Ui.Value(note))); }
            panel.Children.Add(Ui.Text("Further reading",18,true));
            if(Uri.TryCreate(Ui.Value(topic["url"]),UriKind.Absolute,out var url)) panel.Children.Add(new HyperlinkButton { Content=Ui.Value(topic["reference"]), NavigateUri=url });
            panel.Children.Add(Ui.Text("Related topics",18,true));
            if(topic["related"] is JsonArray related) foreach(var id in related) {
                var next=_topics.FirstOrDefault(t=>Ui.Value(t["id"])==Ui.Value(id));
                if(next is not null) panel.Children.Add(Ui.Button(Ui.Value(next["title"]),(_,_)=>{Render(next);scroll.ChangeView(null,0,null);}));
            }
        }
        try { Render(initial); await dialog.ShowAsync(); }
        catch(Exception ex) { App.Log("Knowledge dialog: "+ex); }
    }
    private static void AddExperiment(StackPanel panel,string id)
    {
        KnowledgeVisuals.Add(panel,id);
        if (KnowledgeExperiments.Add(panel,id)) return;
        if(id is not ("learning-rate" or "mse" or "accuracy" or "balancing" or "balanced-accuracy")) return;
        var slider=new Slider { Minimum=id=="learning-rate"?.01:id=="mse"?-2:50, Maximum=id=="learning-rate"?1:id=="mse"?2:100, StepFrequency=id=="learning-rate"?.01:id=="mse"?.05:1, Value=id=="learning-rate"?.15:id=="mse"?.5:90 };
        var result=Ui.Text(""); var chart=new Canvas { Height=180 };
        panel.Children.Add(Ui.Text("Interactive synthetic example",16,true)); panel.Children.Add(slider); panel.Children.Add(result); panel.Children.Add(chart);
        void Draw() {
            chart.Children.Clear(); double w=chart.ActualWidth; if(w<=0)return;
            double v=slider.Value;
            result.Text=id=="learning-rate"?$"Learning rate: {v:F2}":id=="mse"?$"Prediction: {v:F2} · MSE: {v*v:F3}":$"Majority class: {v:F0}% · Always-majority accuracy: {v:F0}% · Balanced accuracy: 50%";
            var line=new Polyline { Stroke=new SolidColorBrush(Colors.DodgerBlue), StrokeThickness=2 };
            for(int i=0;i<=40;i++) {
                double x=i/40.0; double y=id=="learning-rate"?Math.Pow(1-2*v,20*x):id=="mse"?Math.Pow(4*x-2,2)/4:x;
                line.Points.Add(new Point(x*(w-10),170-160*y));
            }
            if(id=="learning-rate") { line.Points.Clear(); for(int i=0;i<=10;i++) line.Points.Add(new Point(i*(w-10)/10,170-160*Math.Pow(1-2*v,2*i))); }
            chart.Children.Add(line);
            if(id=="mse" || id is "accuracy" or "balancing" or "balanced-accuracy") { double x=id=="mse"?(v+2)/4:v/100; double y=id=="mse"?v*v/4:x; var dot=new Ellipse{Width=10,Height=10,Fill=new SolidColorBrush(Colors.Orange)}; Canvas.SetLeft(dot,x*(w-10)-5);Canvas.SetTop(dot,165-160*y);chart.Children.Add(dot); }
        }
        slider.ValueChanged+=(_,_)=>Draw();chart.SizeChanged+=(_,_)=>Draw();Draw();
    }
}
