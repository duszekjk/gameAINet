using Microsoft.UI;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Media;
using Microsoft.UI.Xaml.Shapes;
using Microsoft.UI.Xaml.Media.Imaging;
using Windows.Foundation;
using System.Runtime.InteropServices.WindowsRuntime;
using Path = System.IO.Path;
namespace GameAINet.Native;

internal static class KnowledgeVisuals
{
    internal static void Add(StackPanel panel,string id)
    {
        if(id=="fps") Motion(panel);
        if(id=="resolution") Images(panel,id);
        if(id=="augmentation") AugmentationVisuals.Lesson(panel);
        if(id=="segmentation") KnowledgeSegmentation.Add(panel);
    }
    private static void Motion(StackPanel panel)
    {
        var rate=new Slider{Minimum=1,Maximum=60,Value=5,StepFrequency=1};
        var speed=new Slider{Minimum=.1,Maximum=1,Value=.5,StepFrequency=.1};
        var status=Ui.Text("");var reference=new Canvas{Height=48};var sampled=new Canvas{Height=48};
        panel.Children.Add(Ui.Text("Animated frame-rate comparison",17,true));panel.Children.Add(Ui.Text("Sample rate"));panel.Children.Add(rate);panel.Children.Add(Ui.Text("Playback speed"));panel.Children.Add(speed);panel.Children.Add(status);
        panel.Children.Add(Ui.Text("Reference: 60 FPS"));panel.Children.Add(reference);panel.Children.Add(Ui.Text("Selected FPS"));panel.Children.Add(sampled);
        Ellipse Ball(Canvas canvas,global::Windows.UI.Color color){var ball=new Ellipse{Width=24,Height=24,Fill=new SolidColorBrush(color)};canvas.Children.Add(ball);Canvas.SetTop(ball,12);return ball;}
        var a=Ball(reference,Colors.DodgerBlue);var b=Ball(sampled,Colors.Orange);
        var timer=new DispatcherTimer{Interval=TimeSpan.FromMilliseconds(16)};var clock=System.Diagnostics.Stopwatch.StartNew();double time=0,last=0;
        timer.Tick+=(_,_)=>{double now=clock.Elapsed.TotalSeconds;time+=(now-last)*speed.Value;last=now;double Position(double fps)=>Math.Floor(time*fps)/fps%2/2;Canvas.SetLeft(a,Math.Max(0,reference.ActualWidth-24)*Position(60));Canvas.SetLeft(b,Math.Max(0,sampled.ActualWidth-24)*Position(rate.Value));status.Text=$"{rate.Value:F0} FPS · {speed.Value:F1}× playback";};
        reference.Loaded+=(_,_)=>{last=clock.Elapsed.TotalSeconds;timer.Start();};reference.Unloaded+=(_,_)=>timer.Stop();
    }
    private static void Images(StackPanel panel,string id)
    {
        const int W=320,H=180;
        byte[] original=new byte[W*H*4];
        // Deterministic synthetic scene: sky, grass, road, lane markings and vehicles.
        for(int y=0;y<H;y++)for(int x=0;x<W;x++){
            double depth=Math.Max(0,(y-65)/115.0),half=12+depth*140;
            bool road=y>=65&&Math.Abs(x-160)<half;
            bool lane=road&&Math.Abs(x-160)<2+depth*2&&((y/13)%2==0);
            bool car=x>=185&&x<220&&y>=105&&y<128;
            bool other=x>=133&&x<148&&y>=78&&y<91;
            byte r=(byte)(y<65?105:road?66:48),g=(byte)(y<65?175:road?68:132),b=(byte)(y<65?225:road?72:62);
            if(lane){r=240;g=235;b=210;}if(car){r=210;g=55;b=45;}if(other){r=45;g=80;b=200;}
            int i=(y*W+x)*4;original[i]=b;original[i+1]=g;original[i+2]=r;original[i+3]=255;
        }
        byte[] pixels=original;int sw=W,sh=H;
        var left=new Image{Height=180,Stretch=Stretch.Uniform};var right=new Image{Height=180,Stretch=Stretch.Uniform};
        var grid=new Grid{ColumnSpacing=8};grid.ColumnDefinitions.Add(new ColumnDefinition());grid.ColumnDefinitions.Add(new ColumnDefinition());
        var l=Ui.Stack(3);l.Children.Add(Ui.Text("Original",13,true));l.Children.Add(left);var rpanel=Ui.Stack(3);rpanel.Children.Add(Ui.Text("Transformed",13,true));rpanel.Children.Add(right);grid.Children.Add(l);Grid.SetColumn(rpanel,1);grid.Children.Add(rpanel);
        var p=new Slider{Minimum=id=="resolution"?8:0,Maximum=id=="resolution"?320:2,Value=id=="resolution"?64:1,StepFrequency=id=="resolution"?8:.05};
        var q=new Slider{Minimum=id=="resolution"?8:0,Maximum=id=="resolution"?320:2,Value=id=="resolution"?64:1,StepFrequency=id=="resolution"?8:.05};
        var contrast=new Slider{Minimum=0,Maximum=2,Value=1,StepFrequency=.05}; var hue=new Slider{Minimum=-180,Maximum=180,Value=0,StepFrequency=5}; var zoom=new Slider{Minimum=1,Maximum=4,Value=1,StepFrequency=.25};
        var status=Ui.Text("");var smooth=new CheckBox{Content=id=="resolution"?"Smooth interpolation":"Show semantic mask overlay"};
        panel.Children.Add(Ui.Text(id=="resolution"?"Interactive spatial resolution":id=="augmentation"?"Interactive color augmentation":"Synthetic semantic segmentation",17,true));
        panel.Children.Add(Ui.Text("Synthetic road scene; resolution and augmentation can also use a local image.",12));
        if(id!="segmentation"){panel.Children.Add(Ui.Text(id=="resolution"?"Width (px)":"Brightness"));panel.Children.Add(p);panel.Children.Add(Ui.Text(id=="resolution"?"Height (px)":"Saturation"));panel.Children.Add(q);}
        if(id=="augmentation"){panel.Children.Add(Ui.Text("Contrast"));panel.Children.Add(contrast);panel.Children.Add(Ui.Text("Hue rotation (degrees)"));panel.Children.Add(hue);}
        if(id=="resolution"){panel.Children.Add(Ui.Text("Preview zoom"));panel.Children.Add(zoom);}
        if(id!="augmentation")panel.Children.Add(smooth);
        panel.Children.Add(status);panel.Children.Add(grid);
        WriteableBitmap Bitmap(byte[] data,int width,int height){var bmp=new WriteableBitmap(width,height);using(var stream=bmp.PixelBuffer.AsStream())stream.Write(data,0,data.Length);bmp.Invalidate();return bmp;}
        void Draw(){
            left.Source=Bitmap(pixels,sw,sh);
            if(id=="resolution"){left.RenderTransformOrigin=new Point(.5,.5);right.RenderTransformOrigin=new Point(.5,.5);left.RenderTransform=new ScaleTransform{ScaleX=zoom.Value,ScaleY=zoom.Value};right.RenderTransform=new ScaleTransform{ScaleX=zoom.Value,ScaleY=zoom.Value};l.Clip=new RectangleGeometry{Rect=new Rect(0,0,Math.Max(1,l.ActualWidth),Math.Max(1,l.ActualHeight))};rpanel.Clip=new RectangleGeometry{Rect=new Rect(0,0,Math.Max(1,rpanel.ActualWidth),Math.Max(1,rpanel.ActualHeight))};}
            var output=new byte[W*H*4];
            for(int y=0;y<H;y++)for(int x=0;x<W;x++){
                int sx=Math.Min(sw-1,x*sw/W),sy=Math.Min(sh-1,y*sh/H);
                if(id=="resolution"){int rw=(int)p.Value,rh=(int)q.Value;double fx=(Math.Floor((double)x*rw/W)+.5)*sw/rw,fy=(Math.Floor((double)y*rh/H)+.5)*sh/rh;if(smooth.IsChecked==true){fx=(x+.5)*sw/W;fy=(y+.5)*sh/H; // interpolate between low-resolution sample centers
                    double gx=(x+.5)*rw/W-.5,gy=(y+.5)*rh/H-.5;int ax=Math.Clamp((int)Math.Floor(gx),0,rw-1),ay=Math.Clamp((int)Math.Floor(gy),0,rh-1),bx=Math.Min(rw-1,ax+1),by=Math.Min(rh-1,ay+1);double tx=Math.Clamp(gx-ax,0,1),ty=Math.Clamp(gy-ay,0,1);
                    int Sample(int ix,int iy,int c)=>pixels[(Math.Min(sh-1,(int)((iy+.5)*sh/rh))*sw+Math.Min(sw-1,(int)((ix+.5)*sw/rw)))*4+c];
                    int dst=(y*W+x)*4;for(int c=0;c<3;c++)output[dst+c]=(byte)((1-ty)*((1-tx)*Sample(ax,ay,c)+tx*Sample(bx,ay,c))+ty*((1-tx)*Sample(ax,by,c)+tx*Sample(bx,by,c)));output[dst+3]=255;continue;}
                    sx=Math.Clamp((int)fx,0,sw-1);sy=Math.Clamp((int)fy,0,sh-1);}
                int src=(sy*sw+sx)*4,d=(y*W+x)*4;double b=pixels[src],g=pixels[src+1],red=pixels[src+2];
                if(id=="augmentation"){double gray=.299*red+.587*g+.114*b;red=(gray+(red-gray)*q.Value)*p.Value;g=(gray+(g-gray)*q.Value)*p.Value;b=(gray+(b-gray)*q.Value)*p.Value;double angle=hue.Value*Math.PI/180,co=Math.Cos(angle),si=Math.Sin(angle);double nr=(.213+.787*co-.213*si)*red+(.715-.715*co-.715*si)*g+(.072-.072*co+.928*si)*b;double ng=(.213-.213*co+.143*si)*red+(.715+.285*co+.140*si)*g+(.072-.072*co-.283*si)*b;double nb=(.213-.213*co-.787*si)*red+(.715-.715*co+.715*si)*g+(.072+.928*co+.072*si)*b;red=(nr-127.5)*contrast.Value+127.5;g=(ng-127.5)*contrast.Value+127.5;b=(nb-127.5)*contrast.Value+127.5;}
                if(id=="segmentation"){double depth=Math.Max(0,(y-65)/115.0);bool road=y>=65&&Math.Abs(x-160)<12+depth*140;bool vehicle=(x>=185&&x<220&&y>=105&&y<128)||(x>=133&&x<148&&y>=78&&y<91);double rr=vehicle?230:road?120:y<65?30:30,gg=vehicle?40:road?60:y<65?150:200,bb=vehicle?50:road?210:y<65?240:80;double alpha=smooth.IsChecked==true?.55:1;red=red*(1-alpha)+rr*alpha;g=g*(1-alpha)+gg*alpha;b=b*(1-alpha)+bb*alpha;}
                output[d]=(byte)Math.Clamp(b,0,255);output[d+1]=(byte)Math.Clamp(g,0,255);output[d+2]=(byte)Math.Clamp(red,0,255);output[d+3]=255;
            }
            right.Source=Bitmap(output,W,H);status.Text=id=="resolution"?$"{p.Value:F0} × {q.Value:F0} · {p.Value*q.Value:F0} pixels":id=="augmentation"?$"Brightness {p.Value:F2} · Saturation {q.Value:F2}":"Sky: blue · Grass: green · Road: purple · Vehicles: red";
        }
        contrast.ValueChanged+=(_,_)=>Draw();hue.ValueChanged+=(_,_)=>Draw();zoom.ValueChanged+=(_,_)=>Draw();grid.SizeChanged+=(_,_)=>Draw();p.ValueChanged+=(_,_)=>Draw();q.ValueChanged+=(_,_)=>Draw();smooth.Checked+=(_,_)=>Draw();smooth.Unchecked+=(_,_)=>Draw();
        var sourceLabel=Ui.Text("Synthetic road scene",12);panel.Children.Add(sourceLabel);
        async Task LoadImage(global::Windows.Storage.StorageFile file)
        {
            using var stream=await file.OpenAsync(global::Windows.Storage.FileAccessMode.Read);
            var decoder=await global::Windows.Graphics.Imaging.BitmapDecoder.CreateAsync(stream);
            double scale=Math.Min(1,1600.0/Math.Max(decoder.PixelWidth,decoder.PixelHeight));
            uint targetW=(uint)Math.Max(1,Math.Round(decoder.PixelWidth*scale)),targetH=(uint)Math.Max(1,Math.Round(decoder.PixelHeight*scale));
            var transform=new global::Windows.Graphics.Imaging.BitmapTransform{ScaledWidth=targetW,ScaledHeight=targetH};
            var data=await decoder.GetPixelDataAsync(global::Windows.Graphics.Imaging.BitmapPixelFormat.Bgra8,global::Windows.Graphics.Imaging.BitmapAlphaMode.Ignore,transform,global::Windows.Graphics.Imaging.ExifOrientationMode.IgnoreExifOrientation,global::Windows.Graphics.Imaging.ColorManagementMode.DoNotColorManage);
            pixels=data.DetachPixelData();sw=(int)targetW;sh=(int)targetH;Draw();
            sourceLabel.Text=file.Name;
        }
        if(id!="segmentation"){
            panel.Children.Add(Ui.Row(Ui.Button("Choose image…",async (_,_)=>{
                try{var picker=new global::Windows.Storage.Pickers.FileOpenPicker();picker.FileTypeFilter.Add(".png");picker.FileTypeFilter.Add(".jpg");picker.FileTypeFilter.Add(".jpeg");
                    var window=App.KnowledgePickerWindow;if(window is null)return;
                    WinRT.Interop.InitializeWithWindow.Initialize(picker,WinRT.Interop.WindowNative.GetWindowHandle(window));
                    var file=await picker.PickSingleFileAsync();if(file is not null)await LoadImage(file);
                }catch(Exception ex){sourceLabel.Text=ex.Message;}
            }),Ui.Button("Reset",(_,_)=>{pixels=original;sw=W;sh=H;p.Value=id=="resolution"?64:1;q.Value=id=="resolution"?64:1;contrast.Value=1;hue.Value=0;zoom.Value=1;smooth.IsChecked=false;sourceLabel.Text="Synthetic road scene";Draw();})));
            bool attempted=false;
            grid.Loaded+=async (_,_)=>{
                if(attempted)return;attempted=true;
                try{
                    var folder=(App.KnowledgePickerWindow as MainWindow)?.ActiveProject?.Recordings;
                    if(string.IsNullOrEmpty(folder)||!Directory.Exists(folder))return;
                    var path=await Task.Run(()=>Directory.EnumerateFiles(folder,"*",SearchOption.AllDirectories).FirstOrDefault(file=>new[]{".jpg",".jpeg",".png"}.Contains(Path.GetExtension(file),StringComparer.OrdinalIgnoreCase)));
                    if(path is not null && ReferenceEquals(pixels,original))await LoadImage(await global::Windows.Storage.StorageFile.GetFileFromPathAsync(path));
                }catch(Exception ex){App.Log("Knowledge image: "+ex.Message);}
            };
        }
        Draw();
    }
}
