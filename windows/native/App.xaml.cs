using Microsoft.UI.Xaml;
using System.IO;

namespace GameAINet.Native;

public partial class App : Application
{
    internal static Window? KnowledgePickerWindow { get; set; }

    private Window? _window;
    private static readonly string LogPath = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "GameAINet-startup.log");
    private static readonly object LogLock = new();
    internal static void Log(string message)
    {
        try { lock (LogLock) File.AppendAllText(LogPath, DateTimeOffset.Now.ToString("O") + " " + message + Environment.NewLine); } catch { }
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
            if (Environment.GetEnvironmentVariable("GAMEAINET_UI_TEST") is "1" or "2")
            {
                _window = new Window { Title = "GameAINet WinUI diagnostic" };
                _window.Content = new Microsoft.UI.Xaml.Controls.TextBlock { Text = "WinUI diagnostic window", FontSize = 24, Margin = new Thickness(24) };
                if (Environment.GetEnvironmentVariable("GAMEAINET_UI_TEST") == "2")
                {
                    var panel = new Microsoft.UI.Xaml.Controls.StackPanel { Spacing = 8 };
                    panel.Children.Add(new Microsoft.UI.Xaml.Controls.TextBlock { Text = "Control diagnostic" });
                    panel.Children.Add(new Microsoft.UI.Xaml.Controls.Button { Content = "Button" });
                    var combo = new Microsoft.UI.Xaml.Controls.ComboBox();
                    combo.Items.Add("Example");
                    combo.SelectedIndex = 0;
                    panel.Children.Add(combo);
                    _window.Content = panel;
                }
                Log("Minimal diagnostic window constructed");
                _window.Activate();
                Log("Minimal diagnostic window activated");
                return;
            }
            _window = new MainWindow();
            Log("MainWindow constructed");
            _window.Activate();
            Log("MainWindow activated");
        } catch (Exception e) { Log(e.ToString()); throw; }
    }
}
