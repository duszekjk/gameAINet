using System.Diagnostics;
using System.Text.Json;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Media;
using Microsoft.UI.Xaml.Media.Imaging;
using System.Runtime.InteropServices.WindowsRuntime;

namespace GameAINet.Native;

internal static class KnowledgeSegmentation
{
    internal static void Add(StackPanel panel)
    {
        DirectoryInfo? root = new DirectoryInfo(AppContext.BaseDirectory);
        while(root != null && !File.Exists(Path.Combine(root.FullName,"training","detector_benchmark.py"))) root=root.Parent;
        var project=(App.KnowledgePickerWindow as MainWindow)?.ActiveProject;
        string repository=root?.FullName ?? "";
        var python=Ui.Entry(Environment.GetEnvironmentVariable("GAMEAINET_PYTHON") ?? Path.Combine(repository,".venv","Scripts","python.exe"));
        var checkpoint=Ui.Entry(project==null?"":Path.Combine(project.Root,"detector-fine-tuning"));
        var frames=new List<string>(); int index=0, isolated=-1, width=0,height=0; int[] labels=Array.Empty<int>(); int[][] colors=Array.Empty<int[]>(); string[] names=Array.Empty<string>();
        double elapsed=0; string model=""; bool busy=false;
        var status=Ui.Text("Choose recorded frames to run the fine-tuned model.");
        var detail=Ui.Text(""); var pixel=Ui.Text(""); var opacity=new Slider{Minimum=0,Maximum=1,Value=.5,StepFrequency=.05};
        var original=new Image{Stretch=Stretch.Fill}; var overlay=new Image{Stretch=Stretch.Fill}; var mask=new Image{Stretch=Stretch.Fill};
        var left=new Grid{Height=240,Background=new SolidColorBrush(Microsoft.UI.Colors.Black)};left.Children.Add(original);left.Children.Add(overlay);
        var right=new Grid{Height=240,Background=new SolidColorBrush(Microsoft.UI.Colors.Black)};right.Children.Add(mask);
        var images=new Grid{ColumnSpacing=8};images.ColumnDefinitions.Add(new ColumnDefinition());images.ColumnDefinitions.Add(new ColumnDefinition());
        var l=Ui.Stack(3);l.Children.Add(Ui.Text("Original + overlay",13,true));l.Children.Add(left);var r=Ui.Stack(3);r.Children.Add(Ui.Text("Class mask",13,true));r.Children.Add(right);images.Children.Add(l);Grid.SetColumn(r,1);images.Children.Add(r);
        var legend=new StackPanel{Spacing=2};var resultPanel=Ui.Stack(6);resultPanel.Visibility=Visibility.Visible;
        var prev=new Button{Content="Previous"};var next=new Button{Content="Next"};var run=new Button{Content="Run inference"};
        var choose=new Button{Content="Choose frames…"};
        var config=new StackPanel{Spacing=4};
        config.Children.Add(Ui.Text("Model and Python configuration",13,true));
        var checkpointLabel=Ui.Text("");
        var browse=Ui.Button("Choose…",async (_,_)=>{try{var picker=new global::Windows.Storage.Pickers.FolderPicker();picker.FileTypeFilter.Add("*");var window=App.KnowledgePickerWindow;if(window==null)throw new InvalidOperationException("File picker window unavailable.");WinRT.Interop.InitializeWithWindow.Initialize(picker,WinRT.Interop.WindowNative.GetWindowHandle(window));var folder=await picker.PickSingleFolderAsync();if(folder!=null)checkpoint.Text=folder.Path;}catch(Exception ex){status.Text=ex.Message;}});
        prev.Click+=async (_,_)=>await Run(index-1);
        next.Click+=async (_,_)=>await Run(index+1);
        run.Click+=async (_,_)=>await Run(index);
        choose.Click+=async (_,_)=>{
            try{var picker=new global::Windows.Storage.Pickers.FileOpenPicker();foreach(var ext in new[]{".jpg",".jpeg",".png"})picker.FileTypeFilter.Add(ext);
                var window=App.KnowledgePickerWindow;if(window==null)return;WinRT.Interop.InitializeWithWindow.Initialize(picker,WinRT.Interop.WindowNative.GetWindowHandle(window));
                var files=await picker.PickMultipleFilesAsync();if(files.Count==0){status.Text="No frames selected.";return;}frames.Clear();frames.AddRange(files.Select(f=>f.Path));index=0;await Run(0);
            }catch(Exception ex){status.Text=ex.Message;}
        };
        panel.Children.Add(Ui.Text("Interactive semantic segmentation · YOLO26s fine-tuned",17,true));
        panel.Children.Add(Ui.Row(choose,prev,next,run));var fields=Ui.Stack(4);fields.Children.Add(Ui.Field("Python executable",python));fields.Children.Add(Ui.Field("Fine-tuning directory",checkpoint));fields.Children.Add(browse);config.Children.Add(fields);panel.Children.Add(config);panel.Children.Add(status);
        resultPanel.Children.Add(images);resultPanel.Children.Add(Ui.Field("Overlay opacity",opacity));resultPanel.Children.Add(detail);resultPanel.Children.Add(pixel);resultPanel.Children.Add(Ui.Button("Show all classes",(_,_)=>{isolated=-1;Draw();}));resultPanel.Children.Add(legend);resultPanel.Children.Add(Ui.Text("Checkpoint:"));resultPanel.Children.Add(checkpointLabel);resultPanel.Children.Add(Ui.Text("Every pixel has a semantic class. Separate cars share the same class ID. Click either image to inspect the corresponding native mask pixel."));panel.Children.Add(resultPanel);
        void Buttons(){choose.IsEnabled=!busy;prev.IsEnabled=!busy&&index>0;next.IsEnabled=!busy&&index+1<frames.Count;run.IsEnabled=!busy&&frames.Count>0;python.IsEnabled=!busy;checkpoint.IsEnabled=!busy;browse.IsEnabled=!busy;}
        void Draw(){
            if(labels.Length==0)return;var full=new byte[labels.Length*4];var transparent=new byte[full.Length];
            for(int i=0;i<labels.Length;i++){int k=labels[i],j=i*4;var c=colors[k];bool show=isolated<0||isolated==k;full[j]=transparent[j]=show?(byte)c[2]:(byte)0;full[j+1]=transparent[j+1]=show?(byte)c[1]:(byte)0;full[j+2]=transparent[j+2]=show?(byte)c[0]:(byte)0;full[j+3]=255;transparent[j+3]=show?(byte)255:(byte)0;}
            WriteableBitmap Bitmap(byte[] bytes){var b=new WriteableBitmap(width,height);using(var stream=b.PixelBuffer.AsStream())stream.Write(bytes,0,bytes.Length);b.Invalidate();return b;}
            mask.Source=Bitmap(full);overlay.Source=Bitmap(transparent);overlay.Opacity=opacity.Value;detail.Text=$"Overlay opacity: {opacity.Value:P0} · {width} × {height} · {elapsed:F1} ms (includes first prediction overhead)";
        }
        void Inspect(Grid g,Microsoft.UI.Xaml.Input.PointerRoutedEventArgs e){if(labels.Length==0)return;var p=e.GetCurrentPoint(g).Position;int x=Math.Clamp((int)(p.X/Math.Max(1,g.ActualWidth)*width),0,width-1),y=Math.Clamp((int)(p.Y/Math.Max(1,g.ActualHeight)*height),0,height-1);int k=labels[y*width+x];pixel.Text=$"Mask pixel ({x}, {y}): {names[k]} · class ID {k}";}
        left.PointerPressed+=(_,e)=>Inspect(left,e);right.PointerPressed+=(_,e)=>Inspect(right,e);opacity.ValueChanged+=(_,_)=>{overlay.Opacity=opacity.Value;if(labels.Length>0)detail.Text=$"Overlay opacity: {opacity.Value:P0} · {width} × {height} · {elapsed:F1} ms (includes first prediction overhead)";};
        async Task Run(int i){
            if(busy||i<0||i>=frames.Count)return;busy=true;index=i;Buttons();resultPanel.Visibility=Visibility.Collapsed;status.Text="Loading frame: "+Path.GetFileName(frames[i]);string output=Path.Combine(Path.GetTempPath(),"GameAINetSegmentation-"+Guid.NewGuid());
            try{
                labels=Array.Empty<int>(); mask.Source=null; overlay.Source=null; original.Source=null; legend.Children.Clear(); detail.Text=""; pixel.Text=""; checkpointLabel.Text="";
                var selectedFile=await global::Windows.Storage.StorageFile.GetFileFromPathAsync(frames[i]);
                using(var selectedStream=await selectedFile.OpenAsync(global::Windows.Storage.FileAccessMode.Read)) { var preview=new BitmapImage(); await preview.SetSourceAsync(selectedStream); original.Source=preview; }
                status.Text="Running segmentation: "+Path.GetFileName(frames[i]);
                if(repository.Length==0)throw new DirectoryNotFoundException("GameAINet repository not found.");
                if(!Directory.Exists(checkpoint.Text) && !File.Exists(Path.Combine(repository,"models","yolo26s-sem-driving-v1.pt")))throw new DirectoryNotFoundException("No fine-tuned model found. Choose a fine-tuning directory.");
                var info=new ProcessStartInfo{FileName=python.Text,WorkingDirectory=repository,UseShellExecute=false,CreateNoWindow=true,RedirectStandardOutput=true,RedirectStandardError=true};
                foreach(var arg in new[]{"-u",Path.Combine(repository,"training","detector_benchmark.py"),"--education-frame",frames[i],"--output",output,"--fine-tuned-root",checkpoint.Text})info.ArgumentList.Add(arg);
                using var process=Process.Start(info)??throw new InvalidOperationException("Could not start Python.");
                var stdout=process.StandardOutput.ReadToEndAsync();var stderr=process.StandardError.ReadToEndAsync();await process.WaitForExitAsync();var log=await stdout+"\n"+await stderr;
                if(process.ExitCode!=0)throw new InvalidOperationException(log.Length>3000?log[^3000..]:log);
                using var doc=JsonDocument.Parse(await File.ReadAllTextAsync(Path.Combine(output,"result.json")));var data=doc.RootElement;
                width=data.GetProperty("width").GetInt32();height=data.GetProperty("height").GetInt32();labels=data.GetProperty("labels").EnumerateArray().Select(x=>x.GetInt32()).ToArray();names=data.GetProperty("names").EnumerateArray().Select(x=>x.GetString()??"").ToArray();colors=data.GetProperty("colors").EnumerateArray().Select(x=>x.EnumerateArray().Select(y=>y.GetInt32()).ToArray()).ToArray();elapsed=data.GetProperty("ms").GetDouble();model=data.GetProperty("checkpoint").GetString()??"";
                if(width<=0||height<=0||labels.Length!=(long)width*height||colors.Length!=names.Length||colors.Any(c=>c.Length!=3||c.Any(v=>v<0||v>255))||labels.Any(k=>k<0||k>=names.Length))throw new InvalidDataException("Invalid semantic mask.");
                var file=await global::Windows.Storage.StorageFile.GetFileFromPathAsync(Path.Combine(output,"original.png"));using var stream=await file.OpenAsync(global::Windows.Storage.FileAccessMode.Read);var bitmap=new BitmapImage();await bitmap.SetSourceAsync(stream);original.Source=bitmap;
                double ratio=(double)bitmap.PixelWidth/Math.Max(1,bitmap.PixelHeight);
                void Fit(Grid g){g.Height=Math.Min(240,(g.ActualWidth>1?g.ActualWidth:320)/ratio);}
                Fit(left);Fit(right);isolated=-1;pixel.Text="";legend.Children.Clear();
                for(int k=0;k<names.Length;k++){int selected=k;var c=colors[k];var swatch=new Border{Width=12,Height=12,Background=new SolidColorBrush(global::Windows.UI.Color.FromArgb(255,(byte)c[0],(byte)c[1],(byte)c[2]))};var button=Ui.Button(names[k],(_,_)=>{isolated=isolated==selected?-1:selected;Draw();});legend.Children.Add(Ui.Row(swatch,button));}
                checkpointLabel.Text=model;resultPanel.Visibility=Visibility.Visible;Draw();status.Text=$"Frame {i+1}/{frames.Count} · {Path.GetFileName(frames[i])}";
            }catch(Exception ex){labels=Array.Empty<int>(); mask.Source=null; overlay.Source=null; status.Text="Segmentation failed: "+ex.Message; App.Log("Semantic segmentation: "+ex);}finally{busy=false;Buttons();try{Directory.Delete(output,true);}catch{}}
        }
        left.SizeChanged+=(_,_)=>{if(left.ActualWidth>1&&original.Source is BitmapImage b&&b.PixelWidth>0)left.Height=Math.Min(240,Math.Max(1,left.ActualWidth)*b.PixelHeight/b.PixelWidth);};
        right.SizeChanged+=(_,_)=>{if(right.ActualWidth>1&&original.Source is BitmapImage b&&b.PixelWidth>0)right.Height=Math.Min(240,Math.Max(1,right.ActualWidth)*b.PixelHeight/b.PixelWidth);};
        Buttons();
        panel.Loaded+=async (_,_)=>{
        if(project!=null&&Directory.Exists(project.Recordings)&&frames.Count==0){
            try{var found=await Task.Run(()=>Directory.EnumerateFiles(project.Recordings,"*",SearchOption.AllDirectories).Where(f=>new[]{".jpg",".jpeg",".png"}.Contains(Path.GetExtension(f),StringComparer.OrdinalIgnoreCase)).Take(100).OrderBy(f=>f).ToArray());if(frames.Count==0)frames.AddRange(found);if(frames.Count>0)status.Text=$"{frames.Count} recorded frames available. Run inference to begin.";}catch(Exception ex){status.Text=ex.Message;}
        }Buttons();
        };
    }
}
