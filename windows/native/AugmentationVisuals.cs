using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Media;
using Microsoft.UI.Xaml.Media.Imaging;
using System.Runtime.InteropServices.WindowsRuntime;
namespace GameAINet.Native;

internal static class AugmentationVisuals
{
    private sealed record Frame(byte[] Pixels,int W,int H);
    private static async Task<Frame> Load(string path,int limit)
    {
        var file=await global::Windows.Storage.StorageFile.GetFileFromPathAsync(path);
        using var stream=await file.OpenAsync(global::Windows.Storage.FileAccessMode.Read);
        var d=await global::Windows.Graphics.Imaging.BitmapDecoder.CreateAsync(stream);
        double scale=Math.Min(1,(double)limit/Math.Max(d.PixelWidth,d.PixelHeight));
        int w=Math.Max(1,(int)(d.PixelWidth*scale)),h=Math.Max(1,(int)(d.PixelHeight*scale));
        var data=await d.GetPixelDataAsync(global::Windows.Graphics.Imaging.BitmapPixelFormat.Bgra8,global::Windows.Graphics.Imaging.BitmapAlphaMode.Ignore,new global::Windows.Graphics.Imaging.BitmapTransform{ScaledWidth=(uint)w,ScaledHeight=(uint)h},global::Windows.Graphics.Imaging.ExifOrientationMode.IgnoreExifOrientation,global::Windows.Graphics.Imaging.ColorManagementMode.DoNotColorManage);
        return new Frame(data.DetachPixelData(),w,h);
    }
    private static WriteableBitmap Bitmap(Frame f){var b=new WriteableBitmap(f.W,f.H);using(var stream=b.PixelBuffer.AsStream())stream.Write(f.Pixels,0,f.Pixels.Length);b.Invalidate();return b;}
    private static IEnumerable<string> Frames(string root)=>Directory.Exists(root)?Directory.EnumerateFiles(root,"*",SearchOption.AllDirectories).Where(p=>new[]{".jpg",".jpeg",".png",".webp"}.Contains(Path.GetExtension(p),StringComparer.OrdinalIgnoreCase)):Enumerable.Empty<string>();
    private static string[] SessionSamples(string root,int limit)
    {
        return Frames(root).Where(p=>string.Equals(Path.GetFileName(Path.GetDirectoryName(p)),"frames",StringComparison.OrdinalIgnoreCase))
            .GroupBy(p=>Path.GetDirectoryName(p),StringComparer.OrdinalIgnoreCase)
            .OrderBy(_=>Random.Shared.Next()).Take(limit).Select(group=>{
                var ordered=group.OrderBy(p=>Path.GetFileName(p),StringComparer.OrdinalIgnoreCase).ToArray();
                int trim=ordered.Length/5;
                return ordered[Random.Shared.Next(trim,ordered.Length-trim)];
            }).ToArray();
    }
    private static byte Byte(double x)=>(byte)Math.Clamp(x,0,255);
    // p: brightness offset, contrast, saturation, hue degrees, rotation, x, y, zoom, blur, noise, erase, perspective, flip, gray, sharpness.
    private static Frame Transform(Frame f,double[] p,bool training=false)
    {
        int w=f.W,h=f.H;var dst=new byte[f.Pixels.Length];double a=p[4]*Math.PI/180,ca=Math.Cos(a),sa=Math.Sin(a),ha=p[3]*Math.PI/180,ch=Math.Cos(ha),sh=Math.Sin(ha);
        double mean=0;for(int i=0;i<f.Pixels.Length;i+=4)mean+=.299*f.Pixels[i+2]+.587*f.Pixels[i+1]+.114*f.Pixels[i];mean/=w*h;
        var random=new Random(42);
        for(int y=0;y<h;y++)for(int x=0;x<w;x++){
            double u=(x+.5)/w-.5-p[5],v=(y+.5)/h-.5-p[6];double px=(ca*u*w+sa*v*h)/p[7]/w,py=(-sa*u*w+ca*v*h)/p[7]/h;
            double perspective=1+p[11]*py*2;px/=perspective;if(p[12]>0)px=-px;
            int sx=(int)Math.Floor((px+.5)*w),sy=(int)Math.Floor((py+.5)*h),i=(y*w+x)*4;dst[i+3]=255;
            if(sx<0||sx>=w||sy<0||sy>=h||(p[10]>0&&Math.Abs((x+.5)/w-.5)<p[10]/2&&Math.Abs((y+.5)/h-.5)<p[10]/2))continue;
            int j=(sy*w+sx)*4;double b=f.Pixels[j],g=f.Pixels[j+1],r=f.Pixels[j+2],gray=.299*r+.587*g+.114*b,sat=p[13]>0?0:p[2];
            r=gray+(r-gray)*sat;g=gray+(g-gray)*sat;b=gray+(b-gray)*sat;
            double center=training?mean:127.5;r=center+(r-center)*p[1];g=center+(g-center)*p[1];b=center+(b-center)*p[1];
            if(training){r*=1+p[0];g*=1+p[0];b*=1+p[0];}else{r+=255*p[0];g+=255*p[0];b+=255*p[0];}
            double yy=.299*r+.587*g+.114*b,ii=.596*r-.274*g-.322*b,qq=.211*r-.523*g+.312*b,ir=ii*ch-qq*sh,qr=ii*sh+qq*ch;
            double noise=(random.NextDouble()*2-1)*255*p[9];dst[i+2]=Byte(yy+.956*ir+.621*qr+noise);dst[i+1]=Byte(yy-.272*ir-.647*qr+noise);dst[i]=Byte(yy-1.106*ir+1.703*qr+noise);
        }
        if(p[8]>0||p[14]>0){
            double sigma=p[8]>0?p[8]:.8;int radius=p[8]>0?(int)Math.Ceiling(3*sigma):1;var weights=Enumerable.Range(-radius,2*radius+1).Select(i=>Math.Exp(-i*i/(2*sigma*sigma))).ToArray();double sum=weights.Sum();var temp=new double[dst.Length];var result=(byte[])dst.Clone();
            for(int y=0;y<h;y++)for(int x=0;x<w;x++)for(int c=0;c<3;c++){double value=0;for(int k=-radius;k<=radius;k++)value+=dst[(y*w+Math.Clamp(x+k,0,w-1))*4+c]*weights[k+radius];temp[(y*w+x)*4+c]=value/sum;}
            for(int y=0;y<h;y++)for(int x=0;x<w;x++)for(int c=0;c<3;c++){int i=(y*w+x)*4+c;double value=0;for(int k=-radius;k<=radius;k++)value+=temp[(Math.Clamp(y+k,0,h-1)*w+x)*4+c]*weights[k+radius];value/=sum;result[i]=Byte(p[14]>0?dst[i]+p[14]*(dst[i]-value):value);}
            dst=result;
        }
        return new Frame(dst,w,h);
    }
    private static double[] Defaults()=>new double[]{0,1,1,0,0,0,0,1,0,0,0,0,0,0,0};
    internal static void Lesson(StackPanel panel)
    {
        var p=Defaults();Frame? source=null;var paths=new List<string>();int index=0,version=0;bool updating=false;
        var original=new Image{MaxHeight=300,Stretch=Stretch.Uniform};var augmented=new Image{MaxHeight=300,Stretch=Stretch.Uniform};var status=Ui.Text("Choose a recorded frame.");
        var grid=new Grid{ColumnSpacing=8};grid.ColumnDefinitions.Add(new ColumnDefinition());grid.ColumnDefinitions.Add(new ColumnDefinition());
        var l=Ui.Stack(3);l.Children.Add(Ui.Text("Original",13,true));l.Children.Add(original);var r=Ui.Stack(3);r.Children.Add(Ui.Text("Augmented",13,true));r.Children.Add(augmented);grid.Children.Add(l);Grid.SetColumn(r,1);grid.Children.Add(r);
        var sliders=new Dictionary<int,Slider>();var flip=new CheckBox{Content="Horizontal flip"};var gray=new CheckBox{Content="Grayscale"};
        var timer=new DispatcherTimer{Interval=TimeSpan.FromMilliseconds(90)};timer.Tick+=async (_,_)=>{timer.Stop();if(source==null)return;int v=++version;var frame=source;var values=(double[])p.Clone();var output=await Task.Run(()=>Transform(frame,values));if(v==version)augmented.Source=Bitmap(output);};
        void Draw(){version++;timer.Stop();timer.Start();}
        async Task Select(int i){if(i<0||i>=paths.Count)return;index=i;int v=++version;try{var frame=await Load(paths[i],640);if(v!=version)return;source=frame;original.Source=Bitmap(frame);status.Text=$"{i+1}/{paths.Count} · {Path.GetFileName(paths[i])}";Draw();}catch(Exception ex){status.Text=ex.Message;}}
        void Set(double[] values){updating=true;p=values;foreach(var pair in sliders)pair.Value.Value=p[pair.Key];flip.IsChecked=p[12]>0;gray.IsChecked=p[13]>0;updating=false;Draw();}
        panel.Children.Add(Ui.Text("Interactive image augmentation",17,true));
        panel.Children.Add(Ui.Row(Ui.Button("Choose frame…",async (_,_)=>{try{var picker=new global::Windows.Storage.Pickers.FileOpenPicker();foreach(var ext in new[]{".jpg",".jpeg",".png",".webp"})picker.FileTypeFilter.Add(ext);var window=App.KnowledgePickerWindow;if(window==null)return;WinRT.Interop.InitializeWithWindow.Initialize(picker,WinRT.Interop.WindowNative.GetWindowHandle(window));var files=await picker.PickMultipleFilesAsync();if(files.Count==0)return;paths.Clear();paths.AddRange(files.Select(f=>f.Path));await Select(0);}catch(Exception ex){status.Text=ex.Message;}}),Ui.Button("Previous",async (_,_)=>await Select(index-1)),Ui.Button("Next",async (_,_)=>await Select(index+1)),Ui.Button("Randomize",(_,_)=>{double R(double a,double b)=>a+Random.Shared.NextDouble()*(b-a);Set(new[]{R(-.25,.25),R(.7,1.4),R(.5,1.5),R(-20,20),R(-12,12),R(-.1,.1),R(-.1,.1),R(.85,1.25),R(0,3),R(0,.12),R(0,.25),R(-.1,.1),0,0,0});}),Ui.Button("Reset",(_,_)=>Set(Defaults()))));
        panel.Children.Add(status);panel.Children.Add(grid);
        var controls=new Grid{ColumnSpacing=16};controls.ColumnDefinitions.Add(new ColumnDefinition());controls.ColumnDefinitions.Add(new ColumnDefinition());var c1=Ui.Stack(2);var c2=Ui.Stack(2);controls.Children.Add(c1);Grid.SetColumn(c2,1);controls.Children.Add(c2);
        void Add(StackPanel target,int i,string label,double min,double max,double step){var slider=new Slider{Minimum=min,Maximum=max,StepFrequency=step,Value=p[i]};sliders[i]=slider;var text=Ui.Text($"{label}: {p[i]:F2}");target.Children.Add(text);target.Children.Add(slider);slider.ValueChanged+=(_,_)=>{text.Text=$"{label}: {slider.Value:F2}";if(!updating){p[i]=slider.Value;Draw();}};}
        Add(c1,0,"Brightness",-.5,.5,.01);Add(c1,1,"Contrast",.5,2,.01);Add(c1,2,"Saturation",0,2,.01);Add(c1,3,"Hue (degrees)",-180,180,1);Add(c1,8,"Gaussian blur (px)",0,10,.1);Add(c1,9,"Noise strength",0,.3,.01);c1.Children.Add(gray);
        Add(c2,4,"Rotation (degrees)",-30,30,1);Add(c2,5,"Horizontal shift",-.25,.25,.01);Add(c2,6,"Vertical shift",-.25,.25,.01);Add(c2,7,"Zoom",.5,2,.01);Add(c2,10,"Erasing (side fraction)",0,.6,.01);Add(c2,11,"Perspective",-.25,.25,.01);c2.Children.Add(flip);
        void Toggle(){if(updating)return;p[12]=flip.IsChecked==true?1:0;p[13]=gray.IsChecked==true?1:0;Draw();}flip.Checked+=(_,_)=>Toggle();flip.Unchecked+=(_,_)=>Toggle();gray.Checked+=(_,_)=>Toggle();gray.Unchecked+=(_,_)=>Toggle();
        panel.Children.Add(controls);panel.Children.Add(Ui.Text("Illustrative transformations, not the training pipeline. Geometric transformations may require corresponding action-label or bounding-box changes. Horizontal flipping requires swapping left and right controls. Erasing uses a fixed central patch; noise uses a fixed pseudorandom pattern.",12));
        bool loaded=false;grid.Loaded+=async (_,_)=>{if(loaded)return;loaded=true;try{var folder=(App.KnowledgePickerWindow as MainWindow)?.ActiveProject?.Recordings??"";var found=await Task.Run(()=>SessionSamples(folder,100));if(paths.Count==0){paths.AddRange(found);if(paths.Count>0)await Select(0);else status.Text="No recorded frames found. Choose a local image.";}}catch(Exception ex){status.Text=ex.Message;}};grid.Unloaded+=(_,_)=>{timer.Stop();version++;};
    }
    internal static void Training(StackPanel panel,Func<string> dataset,Func<double[]> parameters,TextBox[] editors)
    {
        var grid=new Grid{ColumnSpacing=4,RowSpacing=2};for(int i=0;i<2;i++)grid.ColumnDefinitions.Add(new ColumnDefinition());for(int i=0;i<3;i++)grid.RowDefinitions.Add(new RowDefinition{Height=GridLength.Auto});
        var minus=Ui.Text("−0°",10);var plus=Ui.Text("+0°",10);grid.Children.Add(minus);Grid.SetColumn(plus,1);grid.Children.Add(plus);
        var images=new Image[4];for(int i=0;i<4;i++){var im=new Image{Height=64,Stretch=Stretch.Uniform};images[i]=im;var cell=Ui.Stack(1);cell.Children.Add(im);cell.Children.Add(Ui.Text(i<2?"Min":"Max",10));Grid.SetRow(cell,i/2+1);Grid.SetColumn(cell,i%2);grid.Children.Add(cell);}
        var status=Ui.Text("Loading augmentation previews…",10);panel.Children.Add(grid);panel.Children.Add(status);
        Frame? source=null;string loadedPath="";int generation=0;bool loading=false;
        void Draw(){if(source==null)return;var a=parameters();minus.Text=$"−{a[4]*360:F0}°";plus.Text=$"+{a[4]*360:F0}°";for(int i=0;i<4;i++){double sign=i<2?-1:1;var p=Defaults();p[0]=sign*a[0];p[1]=1+sign*a[1];p[2]=1+sign*a[2];p[3]=(i%2==0?-1:1)*a[4]*360;p[14]=i>=2?a[3]:0;images[i].Source=Bitmap(Transform(source,p,true));}}
        async Task Refresh(){string path=dataset();if(loading||path==loadedPath)return;loading=true;int v=++generation;try{source=null;foreach(var image in images)image.Source=null;var file=await Task.Run(()=>SessionSamples(path,1).FirstOrDefault());if(v!=generation)return;loadedPath=path;if(file==null){status.Text="No recorded frame available.";return;}source=await Load(file,128);status.Text=Path.GetFileName(file);Draw();}catch(Exception ex){status.Text=ex.Message;}finally{loading=false;}}
        var timer=new DispatcherTimer{Interval=TimeSpan.FromSeconds(1)};timer.Tick+=async (_,_)=>await Refresh();grid.Loaded+=async (_,_)=>{timer.Start();await Refresh();};grid.Unloaded+=(_,_)=>timer.Stop();foreach(var editor in editors)editor.TextChanged+=(_,_)=>Draw();
    }
}
