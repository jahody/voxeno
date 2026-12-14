// voxeno_mute: mute other apps' audio while VoiceMode talks, and restore exactly what it muted.
// Used by Claude Code hooks on JERRY (voxeno project):
//   PreToolUse  mcp__voicemode__converse -> voxeno_mute.exe mute
//   Stop, UserPromptSubmit, SessionEnd   -> voxeno_mute.exe restore
// Usage: voxeno_mute.exe mute | restore | list
// Mutes every audio session on every active playback device, except VoiceMode's own Python
// (any process running from the uv cache) and sessions that were already muted. The muted
// sessions are listed in %LOCALAPPDATA%\voxeno\muted_sessions.txt; "restore" unmutes those
// and deletes the file. Build (C# 5, .NET Framework 4):
//   C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe /nologo /out:voxeno_mute.exe voxeno_mute.cs
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Runtime.InteropServices;

namespace Voxeno
{
    [ComImport, Guid("BCDE0395-E52F-467C-8E3D-C4579291692E")]
    class MMDeviceEnumeratorCom { }

    [Guid("A95664D2-9614-4F35-A746-DE8DB63617E6"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    interface IMMDeviceEnumerator
    {
        [PreserveSig] int EnumAudioEndpoints(int dataFlow, int stateMask, out IMMDeviceCollection devices);
        [PreserveSig] int GetDefaultAudioEndpoint(int dataFlow, int role, out IMMDevice endpoint);
    }

    [Guid("0BD7A1BE-7A1A-44DB-8397-CC5392387B5E"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    interface IMMDeviceCollection
    {
        [PreserveSig] int GetCount(out int count);
        [PreserveSig] int Item(int index, out IMMDevice device);
    }

    [Guid("D666063F-1587-4E43-81F1-B948E807363F"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    interface IMMDevice
    {
        [PreserveSig] int Activate(ref Guid iid, int clsCtx, IntPtr activationParams,
                                   [MarshalAs(UnmanagedType.IUnknown)] out object iface);
    }

    [Guid("77AA99A0-1BD6-484F-8BC7-2C654C9A9B6F"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    interface IAudioSessionManager2
    {
        [PreserveSig] int GetAudioSessionControl(IntPtr groupingParam, int streamFlags, out IntPtr sessionControl);
        [PreserveSig] int GetSimpleAudioVolume(IntPtr groupingParam, int streamFlags, out IntPtr audioVolume);
        [PreserveSig] int GetSessionEnumerator(out IAudioSessionEnumerator sessionEnum);
    }

    [Guid("E2F5BB11-0570-40CA-ACDD-3AA01277DEE8"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    interface IAudioSessionEnumerator
    {
        [PreserveSig] int GetCount(out int count);
        [PreserveSig] int GetSession(int index, out IAudioSessionControl2 session);
    }

    [Guid("bfb7ff88-7239-4fc9-8fa2-07c950be9c6d"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    interface IAudioSessionControl2
    {
        // IAudioSessionControl
        [PreserveSig] int GetState(out int state);
        [PreserveSig] int GetDisplayName([MarshalAs(UnmanagedType.LPWStr)] out string name);
        [PreserveSig] int SetDisplayName([MarshalAs(UnmanagedType.LPWStr)] string value, ref Guid ctx);
        [PreserveSig] int GetIconPath([MarshalAs(UnmanagedType.LPWStr)] out string path);
        [PreserveSig] int SetIconPath([MarshalAs(UnmanagedType.LPWStr)] string value, ref Guid ctx);
        [PreserveSig] int GetGroupingParam(out Guid grouping);
        [PreserveSig] int SetGroupingParam(ref Guid grouping, ref Guid ctx);
        [PreserveSig] int RegisterAudioSessionNotification(IntPtr client);
        [PreserveSig] int UnregisterAudioSessionNotification(IntPtr client);
        // IAudioSessionControl2
        [PreserveSig] int GetSessionIdentifier([MarshalAs(UnmanagedType.LPWStr)] out string id);
        [PreserveSig] int GetSessionInstanceIdentifier([MarshalAs(UnmanagedType.LPWStr)] out string id);
        [PreserveSig] int GetProcessId(out uint pid);
        [PreserveSig] int IsSystemSoundsSession();
        [PreserveSig] int SetDuckingPreference(bool optOut);
    }

    [Guid("87CE5498-68D6-44E5-9215-6DA47EF883D8"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    interface ISimpleAudioVolume
    {
        [PreserveSig] int SetMasterVolume(float level, ref Guid ctx);
        [PreserveSig] int GetMasterVolume(out float level);
        [PreserveSig] int SetMute(bool mute, ref Guid ctx);
        [PreserveSig] int GetMute(out bool mute);
    }

    class Session
    {
        public string InstanceId;
        public uint Pid;
        public string Process;
        public bool System;
        public bool Muted;
        public bool Exempt;
        public ISimpleAudioVolume Volume;
    }

    static class Program
    {
        static readonly string StateDir = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "voxeno");
        static readonly string StateFile = Path.Combine(StateDir, "muted_sessions.txt");

        [DllImport("kernel32.dll", SetLastError = true)]
        static extern IntPtr OpenProcess(uint access, bool inherit, uint pid);
        [DllImport("kernel32.dll", SetLastError = true, CharSet = CharSet.Unicode)]
        static extern bool QueryFullProcessImageName(IntPtr process, uint flags, System.Text.StringBuilder path, ref uint size);
        [DllImport("kernel32.dll")]
        static extern bool CloseHandle(IntPtr handle);

        // PROCESS_QUERY_LIMITED_INFORMATION works for processes that Process.MainModule can't open.
        static string ProcessPath(uint pid, out string name)
        {
            name = pid == 0 ? "System sounds" : "pid " + pid;
            if (pid == 0) return "";
            try { name = Process.GetProcessById((int)pid).ProcessName; } catch { }
            IntPtr h = OpenProcess(0x1000, false, pid);
            if (h == IntPtr.Zero) return "";
            try
            {
                System.Text.StringBuilder sb = new System.Text.StringBuilder(1024);
                uint size = (uint)sb.Capacity;
                return QueryFullProcessImageName(h, 0, sb, ref size) ? sb.ToString() : "";
            }
            finally { CloseHandle(h); }
        }

        static bool IsVoiceMode(string s)
        {
            return s.IndexOf(@"\uv\cache\", StringComparison.OrdinalIgnoreCase) >= 0
                || s.IndexOf("voicemode", StringComparison.OrdinalIgnoreCase) >= 0
                || s.IndexOf("voice_mode", StringComparison.OrdinalIgnoreCase) >= 0;
        }

        static string CommandLine(uint pid)
        {
            try
            {
                using (System.Management.ManagementObjectSearcher q = new System.Management.ManagementObjectSearcher(
                           "SELECT CommandLine FROM Win32_Process WHERE ProcessId = " + pid))
                    foreach (System.Management.ManagementObject o in q.Get())
                        return (o["CommandLine"] as string) ?? "";
            }
            catch { }
            return "";
        }

        static List<Session> Sessions()
        {
            List<Session> result = new List<Session>();
            IMMDeviceEnumerator en = (IMMDeviceEnumerator)new MMDeviceEnumeratorCom();
            IMMDeviceCollection devices;
            if (en.EnumAudioEndpoints(0 /* eRender */, 1 /* ACTIVE */, out devices) != 0) return result;
            int nDev; devices.GetCount(out nDev);
            Guid iidMgr = typeof(IAudioSessionManager2).GUID;
            int self = Process.GetCurrentProcess().Id;
            for (int d = 0; d < nDev; d++)
            {
                IMMDevice dev; if (devices.Item(d, out dev) != 0) continue;
                object o; if (dev.Activate(ref iidMgr, 23 /* CLSCTX_ALL */, IntPtr.Zero, out o) != 0) continue;
                IAudioSessionEnumerator se; if (((IAudioSessionManager2)o).GetSessionEnumerator(out se) != 0) continue;
                int n; se.GetCount(out n);
                for (int i = 0; i < n; i++)
                {
                    IAudioSessionControl2 c; if (se.GetSession(i, out c) != 0) continue;
                    Session s = new Session();
                    c.GetSessionInstanceIdentifier(out s.InstanceId);
                    c.GetProcessId(out s.Pid);
                    s.System = c.IsSystemSoundsSession() == 0;
                    string path = ProcessPath(s.Pid, out s.Process);
                    string cmdline = s.Process.StartsWith("python", StringComparison.OrdinalIgnoreCase) ? CommandLine(s.Pid) : "";
                    s.Exempt = s.Pid == self
                               || IsVoiceMode(path) || IsVoiceMode(cmdline)   // VoiceMode's Python (uv's launcher runs C:\Python314\python.exe)
                               || s.Process.IndexOf("voicemode", StringComparison.OrdinalIgnoreCase) >= 0;
                    s.Volume = (ISimpleAudioVolume)c;
                    s.Volume.GetMute(out s.Muted);
                    result.Add(s);
                }
            }
            return result;
        }

        static int Main(string[] args)
        {
            string cmd = args.Length > 0 ? args[0].ToLowerInvariant() : "list";
            Guid ctx = Guid.Empty;
            try
            {
                if (cmd == "mute")
                {
                    List<string> muted = new List<string>();
                    foreach (Session s in Sessions())
                    {
                        if (s.Exempt || s.Muted || string.IsNullOrEmpty(s.InstanceId)) continue;
                        if (s.Volume.SetMute(true, ref ctx) == 0) muted.Add(s.InstanceId);
                    }
                    if (muted.Count > 0)
                    {
                        Directory.CreateDirectory(StateDir);
                        File.AppendAllLines(StateFile, muted);
                    }
                    return 0;
                }
                if (cmd == "restore")
                {
                    if (!File.Exists(StateFile)) return 0;
                    HashSet<string> ids = new HashSet<string>(File.ReadAllLines(StateFile));
                    foreach (Session s in Sessions())
                        if (ids.Contains(s.InstanceId) && s.Muted) s.Volume.SetMute(false, ref ctx);
                    File.Delete(StateFile);
                    return 0;
                }
                foreach (Session s in Sessions())
                    Console.WriteLine("{0,6} {1,-22} muted={2,-5} exempt={3,-5}{4}", s.Pid, s.Process, s.Muted, s.Exempt, s.System ? " (system sounds)" : "");
                Console.WriteLine("state file: {0} ({1})", StateFile, File.Exists(StateFile) ? "pending restore" : "none");
                return 0;
            }
            catch (Exception e)
            {
                Console.Error.WriteLine("voxeno_mute " + cmd + " failed: " + e.Message);
                return 1;   // never block a voice turn because of muting
            }
        }
    }
}
