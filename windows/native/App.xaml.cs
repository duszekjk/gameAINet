using Microsoft.UI.Xaml;
using System.IO;

namespace GameAINet.Native;

public partial class App : Application
{
    private Window? _window;
    private static readonly string LogPath = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "GameAINet-startup.log");
    private static void Log(string message)
    {
        try { File.AppendAllText(LogPath, DateTimeOffset.Now.ToString("O") + " " + message + Environment.NewLine); } catch { }
    }

    public App()
    {
        Log("App constructor entered; architecture=" + System.Runtime.InteropServices.RuntimeInformation.ProcessArchitecture);
        AppDomain.CurrentDomain.UnhandledException += (_, e) => Log("Unhandled: " + e.ExceptionObject);
        UnhandledException += (_, e) => Log("XAML exception: " + e.Exception);
        try { InitializeComponent(); Log("InitializeComponent completed"); }
        catch (Exception e) { Log(e.ToString()); throw; }
    }

    protected override void OnLaunched(LaunchActivatedEventArgs args)
    {
        try {
            Log("OnLaunched entered");
            _window = new MainWindow();
            Log("MainWindow constructed");
            _window.Activate();
            Log("MainWindow activated");
        } catch (Exception e) { Log(e.ToString()); throw; }
    }
}
