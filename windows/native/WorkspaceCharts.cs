using Microsoft.UI;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Media;
using Microsoft.UI.Xaml.Shapes;
using Windows.Foundation;
namespace GameAINet.Native;
internal static class WorkspaceCharts
{
    private static void Label(Canvas c,string text,double x,double y) { var t=Ui.Text(text,10);Canvas.SetLeft(t,x);Canvas.SetTop(t,y);c.Children.Add(t); }
    private static void Line(Canvas c,double x,double y,double x2,double y2) { c.Children.Add(new Line { X1=x,Y1=y,X2=x2,Y2=y2,Stroke=new SolidColorBrush(global::Windows.UI.Color.FromArgb(110,125,125,125)),StrokeThickness=1 }); }
    private static void Axes(Canvas c,double max,string yLabel,string xLabel,double left,double top,double right,double bottom) {
        Label(c,yLabel,4,0);Label(c,xLabel,(left+right)/2-15,bottom+20);
        for(int i=0;i<=4;i++){double y=bottom-(bottom-top)*i/4;Line(c,left,y,right,y);Label(c,(max*i/4).ToString("G3"),2,y-7);}
        Line(c,left,top,left,bottom);
    }
    internal static void Loss(Canvas c,List<(int epoch,double train,double val)> points) {
        c.Children.Clear();double l=58,t=28,r=c.ActualWidth-18,b=c.ActualHeight-40;if(r<=l||b<=t)return;
        var valid=points.Where(p=>double.IsFinite(p.train)&&double.IsFinite(p.val)).ToList();
        double max=valid.Count==0?1:Math.Max(1e-8,valid.Max(p=>Math.Max(p.train,p.val))*1.1);
        Axes(c,max,"Loss","Epoch",l,t,r,b);Label(c,"Blue: training   Orange: validation",l+40,0);
        if(valid.Count==0){Label(c,"No completed epochs",l+10,t+10);return;}
        int first=valid.Min(p=>p.epoch),last=valid.Max(p=>p.epoch),span=Math.Max(1,last-first);
        for(int i=0;i<=Math.Min(5,span);i++){int e=first+(int)Math.Round(span*i/(double)Math.Min(5,span));if(e>last)continue;double x=l+(r-l)*(e-first)/span;Line(c,x,b,x,b+4);Label(c,e.ToString(),x-6,b+5);}
        foreach(bool train in new[]{true,false}){var line=new Polyline{Stroke=new SolidColorBrush(train?Colors.DodgerBlue:Colors.DarkOrange),StrokeThickness=2};foreach(var p in valid){double x=l+(r-l)*(p.epoch-first)/span,y=b-(b-t)*Math.Clamp((train?p.train:p.val)/max,0,1);line.Points.Add(new Point(x,y));if(valid.Count==1){var dot=new Ellipse{Width=5,Height=5,Fill=line.Stroke};Canvas.SetLeft(dot,x-2);Canvas.SetTop(dot,y-2);c.Children.Add(dot);}}c.Children.Add(line);}
    }
    internal static void Bars(Canvas c,List<(string name,double count)> values,string xLabel,string yLabel) {
        c.Children.Clear();double l=58,t=28,r=c.ActualWidth-12,b=c.ActualHeight-40;if(r<=l||b<=t)return;double max=values.Count==0?1:Math.Max(1,values.Max(v=>v.count));Axes(c,max,yLabel,xLabel,l,t,r,b);if(values.Count==0)return;double pitch=(r-l)/values.Count;
        for(int i=0;i<values.Count;i++){var v=values[i];double h=(b-t)*v.count/max;var bar=new Rectangle{Width=Math.Max(1,pitch*.75),Height=h,Fill=new SolidColorBrush(Colors.DodgerBlue)};Canvas.SetLeft(bar,l+i*pitch);Canvas.SetTop(bar,b-h);ToolTipService.SetToolTip(bar,v.name+": "+v.count);c.Children.Add(bar);if(i%Math.Max(1,(int)Math.Ceiling(30/pitch))==0)Label(c,v.name,l+i*pitch,b+4);}
    }
}
