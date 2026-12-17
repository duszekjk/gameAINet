using Microsoft.UI;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Media;
using Microsoft.UI.Xaml.Shapes;
using Windows.Foundation;
namespace GameAINet.Native;

internal static class KnowledgeExperiments
{
    internal static bool Add(StackPanel panel,string id)
    {
        bool classification = id is "f1" or "precision" or "recall" or "accuracy" or "balanced-accuracy" or "threshold" or "frequency-mae" or "distribution";
        bool probability = id is "bce" or "ce";
        bool curves = id is "epochs" or "gap" or "quality" or "checkpoint" or "loss";
        bool overlap = id is "iou" or "detector" or "confidence";
        bool parameter = id is "batch-size" or "gradient-accumulation" or "dropout" or "gru" or "tbptt" or "latency" or "fps" or "resolution" or "cache" or "balancing" or "initialization" or "mlp";
        if (!(classification||probability||curves||overlap||parameter)) return false;
        string label=classification?"Prediction threshold":probability?"Correct-label probability":curves?"Overfitting strength":overlap?"Horizontal displacement":id switch {
            "batch-size"=>"Examples per batch","gradient-accumulation"=>"Microbatches per update","dropout"=>"Mask probability","gru"=>"Previous-state retention","tbptt"=>"Gradient window","latency" or "fps"=>"Serial processing time","resolution"=>"Image width","cache"=>"Cached fraction","balancing"=>"Retained common examples","initialization"=>"Fan-in",_=>"Hidden width"};
        var slider=new Slider { Minimum=probability?.01:classification?.05:0, Maximum=probability?.99:classification?.95:overlap?.7:1, StepFrequency=.01, Value=.5 };
        var result=Ui.Text(""); var chart=new Canvas { Height=200 };
        panel.Children.Add(Ui.Text("Interactive synthetic example",17,true)); panel.Children.Add(Ui.Text(label,13,true));panel.Children.Add(slider);panel.Children.Add(result);panel.Children.Add(chart);
        void Draw() {
            chart.Children.Clear(); double w=chart.ActualWidth; if(w<40)return;
            double v=slider.Value;
            void Line(Func<double,double> fn, global::Windows.UI.Color color,double max=1) {
                var line=new Polyline{Stroke=new SolidColorBrush(color),StrokeThickness=2};
                for(int i=0;i<=100;i++){double x=i/100.0;line.Points.Add(new Point(8+x*(w-16),175-160*Math.Clamp(fn(x)/max,0,1)));}chart.Children.Add(line);
            }
            void Bars(params (string name,double value)[] bars) {
                double max=Math.Max(1,bars.Max(b=>b.value));double slot=w/bars.Length;
                for(int i=0;i<bars.Length;i++){var b=bars[i];double h=150*b.value/max;var rect=new Rectangle{Width=Math.Max(1,slot*.55),Height=h,Fill=new SolidColorBrush(i%2==0?Colors.DodgerBlue:Colors.Orange)};Canvas.SetLeft(rect,i*slot+slot*.22);Canvas.SetTop(rect,160-h);chart.Children.Add(rect);var t=Ui.Text(b.name+" "+b.value.ToString("0.##"),11);t.Width=slot; t.TextAlignment=TextAlignment.Center;Canvas.SetLeft(t,i*slot);Canvas.SetTop(t,164);chart.Children.Add(t);}
            }
            if(classification){
                int tp=0,fp=0,tn=0,fn=0;
                for(int i=0;i<40;i++){bool positive=i<20;double score=positive?(9+(i*13)%12)/22.0:(1+(i*7)%14)/22.0;if(score>=v){if(positive)tp++;else fp++;}else{if(positive)fn++;else tn++;}}
                double p=tp+fp==0?0:(double)tp/(tp+fp),r=tp/20.0,f=p+r==0?0:2*p*r/(p+r);
                result.Text=$"Threshold {v:F2} · Precision {p:P0} · Recall {r:P0} · F1 {f:F2} · Accuracy {(tp+tn)/40.0:P0}";Bars(("TP",tp),("FP",fp),("TN",tn),("FN",fn));
            } else if(probability){result.Text=$"p = {v:F2} · loss = {-Math.Log(v):F3} nats";Line(x=>-Math.Log(Math.Max(.01,x)),Colors.DodgerBlue,4.61);}
            else if(curves){double Train(double x)=>.9*Math.Exp(-x/5)+.08;result.Text=$"Overfitting strength {v:F2} · Blue: training · Orange: validation";Line(x=>Train(x*20),Colors.DodgerBlue);Line(x=>Train(x*20)+.025+v*.013*Math.Max(0,x*20-6),Colors.Orange);}
            else if(overlap){double intersection=Math.Max(0,.5-v)*.5;result.Text=$"IoU = {intersection/(.5-intersection):F3}";double side=Math.Min(w/1.35,300);for(int i=0;i<2;i++){var rect=new Rectangle{Width=side*.5,Height=side*.5,Stroke=new SolidColorBrush(i==0?Colors.DodgerBlue:Colors.Orange),StrokeThickness=3};Canvas.SetLeft(rect,side*(.1+(i==0?0:v)));Canvas.SetTop(rect,15);chart.Children.Add(rect);}}
            else {double n=Math.Round(v*15)+1;switch(id){
                case "batch-size":result.Text=$"{n:F0} samples per batch · {Math.Ceiling(128/n)} batches";Bars(("Batch",n),("Batches",Math.Ceiling(128/n)));break;
                case "gradient-accumulation":result.Text=$"{n:F0} microbatches · {Math.Ceiling(64/n)} updates";Bars(("Accumulation",n),("Updates",Math.Ceiling(64/n)));break;
                case "dropout":double p=v*.9;result.Text=$"Mask probability {p:P0}";Bars(("Retained",100*(1-p)),("Masked",100*p));break;
                case "gru":result.Text=$"Retention {v:F2} · State after 8 steps {1-Math.Pow(v,8):F3}";Line(x=>1-Math.Pow(v,x*8),Colors.DodgerBlue);break;
                case "tbptt":result.Text=$"{n:F0} differentiable recurrent steps";Bars(("Window",n),("Outside",16-n));break;
                case "latency":case "fps":double ms=10+190*v;result.Text=$"{ms:F1} ms · {1000/ms:F1} FPS";Line(x=>1000/(10+190*x),Colors.DodgerBlue,100);break;
                case "resolution":double px=n*64;result.Text=$"{px:F0} × {px:F0} · {px*px*12/1048576:F2} MiB RGB float32";Line(x=>Math.Pow(64+960*x,2)*12/1048576,Colors.DodgerBlue,12);break;
                case "cache":result.Text=$"Expected hit rate {v:P0}";Bars(("Hits",100*v),("Misses",100*(1-v)));break;
                case "balancing":double common=n*50;result.Text=$"Rare fraction {100/(100+common):P1}";Bars(("Before",800),("After",common),("Rare",100));break;
                case "initialization":result.Text=$"Fan-in {n*16:F0} · σ = {Math.Sqrt(2/(n*16)):F3}";Line(x=>Math.Sqrt(2/(16+240*x)),Colors.DodgerBlue,.36);break;
                default:result.Text=$"Hidden width {n*16:F0} · {37*n*16+4:F0} parameters";Line(x=>(37*(16+240*x)+4)/9476,Colors.DodgerBlue);break;
            }}
        }
        slider.ValueChanged+=(_,_)=>Draw();chart.SizeChanged+=(_,_)=>Draw();Draw();
        panel.Children.Add(Ui.Text("Illustrative data only. This experiment does not change training settings.",12));
        if(id is "accuracy" or "balanced-accuracy"){var imbalance=new Slider{Minimum=50,Maximum=99,Value=90,StepFrequency=1};var summary=Ui.Text("");panel.Children.Add(Ui.Text("Class imbalance: always predict majority",16,true));panel.Children.Add(imbalance);panel.Children.Add(summary);void Update()=>summary.Text=$"Majority {imbalance.Value:F0}% · Accuracy {imbalance.Value:F0}% · Balanced accuracy 50%";imbalance.ValueChanged+=(_,_)=>Update();Update();}
        return true;
    }
}
