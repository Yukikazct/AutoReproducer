using System;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Security.Cryptography;
using System.Security.Principal;
using System.Text;
using System.Threading;
using System.Windows.Forms;

internal sealed class Desktop : ApplicationContext
{
    private readonly string home;
    private readonly bool quiet;
    private readonly NotifyIcon tray;
    private readonly Process service;
    private readonly EventWaitHandle reopen;
    private readonly EventWaitHandle stop;
    private readonly System.Windows.Forms.Timer timer;
    private readonly object sync = new object();
    private string url, error;
    private bool opened, stopping;

    public Desktop(string userHome, string instance, bool noBrowser)
    {
        home = userHome;
        quiet = noBrowser;
        reopen = new EventWaitHandle(false, EventResetMode.AutoReset, instance + "-open");
        stop = new EventWaitHandle(false, EventResetMode.ManualReset, instance + "-stop");
        var menu = new ContextMenuStrip();
        menu.Items.Add("打开 AutoReproducer", null, delegate { OpenPage(); });
        menu.Items.Add("打开日志目录", null, delegate { Shell(Path.Combine(home, "logs")); });
        menu.Items.Add("退出并停止本次任务", null, delegate { StopService(); });
        tray = new NotifyIcon { Icon = SystemIcons.Application, Visible = !quiet, ContextMenuStrip = menu,
                                Text = "AutoReproducer 正在启动" };
        tray.DoubleClick += delegate { OpenPage(); };
        if (!quiet) tray.ShowBalloonTip(3000, "AutoReproducer", "正在启动本地服务，首次实验将按需下载依赖。", ToolTipIcon.Info);
        string install = AppDomain.CurrentDomain.BaseDirectory;
        service = new Process();
        service.StartInfo = new ProcessStartInfo {
            FileName = Path.Combine(install, @"python\python.exe"),
            Arguments = "-I -B \"" + Path.Combine(install, @"app\desktop.py") + "\"",
            WorkingDirectory = install, UseShellExecute = false, CreateNoWindow = true,
            RedirectStandardInput = true, RedirectStandardOutput = true, RedirectStandardError = true,
            StandardOutputEncoding = Encoding.UTF8, StandardErrorEncoding = Encoding.UTF8
        };
        service.OutputDataReceived += delegate(object sender, DataReceivedEventArgs e) {
            if (e.Data == null) return;
            lock (sync) {
                if (e.Data.StartsWith("READY http://127.0.0.1:", StringComparison.Ordinal))
                    url = e.Data.Substring(6);
                else if (e.Data.StartsWith("ERROR ", StringComparison.Ordinal))
                    error = e.Data.Substring(6);
            }
        };
        service.ErrorDataReceived += delegate(object sender, DataReceivedEventArgs e) {
            if (e.Data != null) Log(home, e.Data);
        };
        service.Start();
        service.BeginOutputReadLine();
        service.BeginErrorReadLine();
        timer = new System.Windows.Forms.Timer { Interval = 200 };
        timer.Tick += Tick;
        timer.Start();
    }

    private static void Shell(string target)
    {
        Process.Start(new ProcessStartInfo { FileName = target, UseShellExecute = true });
    }

    private void OpenPage()
    {
        lock (sync) {
            if (url != null && !quiet) {
                try { Shell(url); }
                catch (Exception e) { MessageBox.Show(url + Environment.NewLine + e.Message, "请在浏览器中打开"); }
            }
        }
    }

    private void StopService()
    {
        if (stopping) return;
        stopping = true;
        tray.Text = "AutoReproducer 正在停止任务";
        service.StandardInput.Close();
    }

    private void Tick(object sender, EventArgs e)
    {
        if (service.HasExited) {
            service.WaitForExit();
            if (!stopping && service.ExitCode != 0) {
                string message = error ?? ("服务启动失败，请查看 " + Path.Combine(home, "logs"));
                Log(home, message);
                if (!quiet) MessageBox.Show(message, "AutoReproducer", MessageBoxButtons.OK, MessageBoxIcon.Error);
                Environment.ExitCode = 1;
            }
            ExitThread();
            return;
        }
        if (stop.WaitOne(0)) StopService();
        if (stopping) return;
        bool requested = reopen.WaitOne(0);
        lock (sync) {
            if (url != null && (!opened || requested)) {
                opened = true;
                tray.Text = "AutoReproducer · 双击打开，右键退出";
                OpenPage();
            }
        }
    }

    protected override void ExitThreadCore()
    {
        timer.Stop();
        timer.Dispose();
        tray.Visible = false;
        tray.Dispose();
        service.Dispose();
        reopen.Dispose();
        stop.Dispose();
        base.ExitThreadCore();
    }

    private static void Log(string home, string message)
    {
        try {
            string logs = Directory.CreateDirectory(Path.Combine(home, "logs")).FullName;
            File.AppendAllText(Path.Combine(logs, "launcher.log"), DateTime.Now.ToString("s") + " " + message + Environment.NewLine);
        } catch (IOException) {} catch (UnauthorizedAccessException) {}
    }

    [STAThread]
    private static int Main(string[] args)
    {
        string home = Environment.GetEnvironmentVariable("AUTOREPRO_DESKTOP_HOME");
        if (String.IsNullOrWhiteSpace(home)) home = Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "AutoReproducer");
        bool quiet = Array.IndexOf(args, "--no-browser") >= 0;
        bool terminate = Array.IndexOf(args, "--stop") >= 0;
        try {
            string identity = WindowsIdentity.GetCurrent().User.Value + "|" + Path.GetFullPath(home).ToUpperInvariant();
            string name;
            using (var sha = SHA256.Create()) name = @"Local\AutoReproducer-" +
                BitConverter.ToString(sha.ComputeHash(Encoding.UTF8.GetBytes(identity))).Replace("-", "");
            bool first;
            using (var mutex = new Mutex(true, name, out first)) {
                if (!first) {
                    EventWaitHandle signal = null;
                    for (int i = 0; i < 25 && signal == null; i++) {
                        try { signal = EventWaitHandle.OpenExisting(name + (terminate ? "-stop" : "-open")); }
                        catch (WaitHandleCannotBeOpenedException) { Thread.Sleep(100); }
                    }
                    if (signal == null) return 1;
                    using (signal) signal.Set();
                    if (terminate) {
                        try { if (!mutex.WaitOne(45000)) return 2; }
                        catch (AbandonedMutexException) {}
                        mutex.ReleaseMutex();
                    }
                    return 0;
                }
                try {
                    if (!terminate) {
                        Application.EnableVisualStyles();
                        Application.Run(new Desktop(home, name, quiet));
                    }
                } finally { mutex.ReleaseMutex(); }
            }
            return Environment.ExitCode;
        } catch (Exception e) {
            Log(home, e.ToString());
            if (!quiet && !terminate) MessageBox.Show(e.Message + "\n日志目录：" + Path.Combine(home, "logs"), "AutoReproducer");
            return 1;
        }
    }
}
