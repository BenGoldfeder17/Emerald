# proxy.ps1 - the way to the internet for install.ps1 (dot-sourced by it; ASCII only, Windows PowerShell 5.1).
#
# The installer downloads with four programs: .NET (cuBLAS, uv, the packs), uv, curl.exe and huggingface_hub (both started
# by its Python scripts). Each has rules of its own for finding a proxy, and only .NET can sign in to one as the Windows
# user. So the choice is made once, here: the proxy of HTTPS_PROXY, HTTP_PROXY (or ALL_PROXY) and NO_PROXY when they are
# set, else the one Windows uses (a setup script of the network's as well). .NET gets it directly. The other programs get
# the address of a small relay on this computer, which passes their connections on to the same proxy and signs in to it:
# with the name and password in the address, or as the Windows user (Negotiate, NTLM). Without a proxy nothing of this runs.
#
# A password stays in this process: it is not printed, not written to a file and not on a command line.
#
# Some networks and security programs open HTTPS and sign it again with a certificate of their own, which is installed in
# Windows. .NET, curl.exe and huggingface_hub go by the certificates of Windows; uv has a list of its own and is asked to
# use Windows' first (Invoke-Uv). A certificate that is not trusted ends the run at once, in words (Get-CertificateAdvice).

$script:ProxyRoute = $null       # an Emerald.ProxyRoute when a proxy is in use
$script:ProxyLooked = $false
$script:ProxyRefused = $false    # a proxy did not let us in (HTTP 407)
$script:CertRefused = $false     # a site answered with a certificate that is not trusted here
$script:CertUrl = ""             # and which one, when uv met it and said so
$script:PageAnswered = $false    # something else than the file came with a status of success, twice
$script:ReleasePage = "https://github.com/BenGoldfeder17/Emerald/releases"
$script:ProxyCode = @'
using System;
using System.Collections.Generic;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading;

namespace Emerald {

// Which proxy an address is reached through, and how to sign in to it.
public sealed class ProxyRoute : IWebProxy, ICredentials {
    sealed class Named { public Uri Address; public NetworkCredential User; public string From; }
    readonly Named https, http;
    readonly IWebProxy windows;
    readonly List<Regex> direct = new List<Regex>();
    public string Problem = "";      // a variable that is set for https, the kind of address every download has, and cannot be used

    public ProxyRoute(string httpsProxy, string httpProxy, string allProxy, string noProxy, IWebProxy windowsProxy) {
        // An unusable HTTP_PROXY, or such an ALL_PROXY beside a good HTTPS_PROXY, plays no part for https and is passed over.
        Named all = Read("ALL_PROXY", allProxy); string allProblem = Problem;
        http = Read("HTTP_PROXY", httpProxy) ?? all; Problem = "";
        https = Read("HTTPS_PROXY", httpsProxy) ?? all;
        if (https == null && Problem == "") Problem = allProblem;
        windows = windowsProxy;
        foreach (string item in (noProxy ?? "").Split(new char[] { ',', ' ', ';' }, StringSplitOptions.RemoveEmptyEntries)) {
            if (item == "*") { direct.Add(new Regex("")); continue; }
            Match m = Regex.Match(item, @"^(?:\*?\.)?(.+?)(?::(\d+))?$");
            string port = m.Groups[2].Success ? m.Groups[2].Value : "\\d+";
            direct.Add(new Regex(@"^(?:.*\.)?" + Regex.Escape(m.Groups[1].Value) + ":" + port + "$", RegexOptions.IgnoreCase));
        }
    }

    // "[http://][name[:password]@]host[:port]"; a sign in the password that belongs into an address as %xx is let through.
    Named Read(string variable, string value) {
        value = (value ?? "").Trim();
        if (value == "") return null;
        Match m = Regex.Match(value, @"^(?:([A-Za-z][A-Za-z0-9+.-]*)://)?(?:(.*)@)?([^@/]+)/*$", RegexOptions.Singleline);
        Uri address;
        if (!m.Success || !Uri.TryCreate("http://" + m.Groups[3].Value + "/", UriKind.Absolute, out address)) {
            Problem = variable + " is not an address of the form http://name:password@proxy:port";
            return null;
        }
        string scheme = m.Groups[1].Value.ToLowerInvariant();
        if (scheme != "" && scheme != "http") {
            Problem = variable + " names a proxy that is reached by " + scheme + "://, and the installer can use only one of http://";
            return null;
        }
        Named n = new Named();
        n.Address = address; n.From = variable;
        string who = m.Groups[2].Value, password = "";
        int colon = who.IndexOf(':');
        if (colon >= 0) { password = Uri.UnescapeDataString(who.Substring(colon + 1)); who = who.Substring(0, colon); }
        who = Uri.UnescapeDataString(who);
        if (who != "") {
            int slash = who.IndexOf('\\');
            n.User = slash > 0 ? new NetworkCredential(who.Substring(slash + 1), password, who.Substring(0, slash)) : new NetworkCredential(who, password);
        }
        return n;
    }

    Named NamedFor(Uri to) { return to.Scheme == "http" ? http : https; }

    // The proxy for this address; the address itself when it is reached directly.
    public Uri GetProxy(Uri to) {
        if (to.IsLoopback) return to;
        foreach (Regex r in direct) if (r.IsMatch(to.Host.Trim('[', ']') + ":" + to.Port)) return to;
        Named n = NamedFor(to);
        if (n != null) return n.Address;
        return windows == null ? to : (windows.GetProxy(to) ?? to);
    }
    public bool IsBypassed(Uri to) { return GetProxy(to) == to; }

    // for .NET's downloads and for the relay: `at` is the proxy's address
    public ICredentials Credentials { get { return this; } set { } }
    public NetworkCredential GetCredential(Uri at, string scheme) {
        foreach (Named n in new Named[] { https, http })
            if (n != null && n.User != null && n.Address.Authority == at.Authority) return n.User;
        return CredentialCache.DefaultNetworkCredentials;
    }

    public string Name(Uri to) {      // for a message: never with the name or the password
        Uri p = GetProxy(to);
        if (p == to) return "";
        return p.Host + ":" + p.Port + (NamedFor(to) != null ? " (from " + NamedFor(to).From + ")" : " (from Windows' settings)");
    }
    public bool HasName(Uri to) { return !IsBypassed(to) && GetCredential(GetProxy(to), "") != CredentialCache.DefaultNetworkCredentials; }
}

// The client's side of a Windows sign-in (SSPI) on one connection.
sealed class WindowsSignIn : IDisposable {
    [StructLayout(LayoutKind.Sequential)] struct Handle { public IntPtr Low, High; }
    [StructLayout(LayoutKind.Sequential)] struct Buf { public int Size, Kind; public IntPtr Data; }
    [StructLayout(LayoutKind.Sequential)] struct Desc { public int Version, Count; public IntPtr Buffers; }
    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)] struct Identity {
        public string User; public int UserLength; public string Domain; public int DomainLength; public string Password; public int PasswordLength; public int Flags;
    }
    [DllImport("secur32.dll", CharSet = CharSet.Unicode)]
    static extern int AcquireCredentialsHandleW(string principal, string package, int use, IntPtr logon, IntPtr identity, IntPtr f, IntPtr a, out Handle credential, out long until);
    [DllImport("secur32.dll", CharSet = CharSet.Unicode)]
    static extern int InitializeSecurityContextW(ref Handle credential, IntPtr context, string target, int flags, int zero, int rep, IntPtr input, int zero2, out Handle newContext, IntPtr output, out int attributes, out long until);
    [DllImport("secur32.dll")] static extern int DeleteSecurityContext(ref Handle h);
    [DllImport("secur32.dll")] static extern int FreeCredentialsHandle(ref Handle h);

    const int Room = 65536;
    Handle credential, context;
    readonly bool have; bool begun;
    readonly string target;

    public WindowsSignIn(string package, NetworkCredential user, string proxyHost) {
        target = "HTTP/" + proxyHost;
        long until; IntPtr id = IntPtr.Zero;
        bool named = user != CredentialCache.DefaultNetworkCredentials;
        if (named) {
            Identity i = new Identity();
            i.User = user.UserName; i.UserLength = i.User.Length; i.Domain = user.Domain; i.DomainLength = i.Domain.Length;
            i.Password = user.Password; i.PasswordLength = i.Password.Length; i.Flags = 2;
            id = Marshal.AllocHGlobal(Marshal.SizeOf(typeof(Identity)));
            Marshal.StructureToPtr(i, id, false);
        }
        try { have = AcquireCredentialsHandleW(null, package, 2, IntPtr.Zero, id, IntPtr.Zero, IntPtr.Zero, out credential, out until) == 0; }
        finally { if (named) { Marshal.DestroyStructure(id, typeof(Identity)); Marshal.FreeHGlobal(id); } }
    }

    // What to send next, or null when Windows has no answer to what the proxy sent (null at the start).
    public byte[] Next(byte[] sent) {
        if (!have) return null;
        List<IntPtr> memory = new List<IntPtr>();
        try {
            IntPtr output = Describe(memory, Room, null), old = IntPtr.Zero;
            if (begun) { old = Take(memory, Marshal.SizeOf(typeof(Handle))); Marshal.StructureToPtr(context, old, false); }
            Handle made; int attributes; long until;
            int r = InitializeSecurityContextW(ref credential, old, target, 0x800, 0, 0, sent == null ? IntPtr.Zero : Describe(memory, sent.Length, sent), 0,
                                               out made, output, out attributes, out until);
            if (r != 0 && r != 0x90312) return null;      // done, or: another turn is needed
            if (!begun) { context = made; begun = true; }
            Desc d = (Desc)Marshal.PtrToStructure(output, typeof(Desc));
            Buf b = (Buf)Marshal.PtrToStructure(d.Buffers, typeof(Buf));
            byte[] token = new byte[b.Size];
            Marshal.Copy(b.Data, token, 0, token.Length);
            return token;
        } finally { foreach (IntPtr p in memory) Marshal.FreeHGlobal(p); }
    }
    static IntPtr Take(List<IntPtr> memory, int size) { IntPtr p = Marshal.AllocHGlobal(size); memory.Add(p); return p; }
    static IntPtr Describe(List<IntPtr> memory, int size, byte[] content) {
        Buf b = new Buf(); b.Size = size; b.Kind = 2; b.Data = Take(memory, Math.Max(1, size));
        if (content != null) Marshal.Copy(content, 0, b.Data, size);
        Desc d = new Desc(); d.Count = 1; d.Buffers = Take(memory, Marshal.SizeOf(typeof(Buf)));
        Marshal.StructureToPtr(b, d.Buffers, false);
        IntPtr p = Take(memory, Marshal.SizeOf(typeof(Desc)));
        Marshal.StructureToPtr(d, p, false);
        return p;
    }
    public void Dispose() {
        if (begun) { DeleteSecurityContext(ref context); begun = false; }
        if (have) FreeCredentialsHandle(ref credential);
    }
}

// A proxy on this computer for the programs the installer starts. It asks them for a name and password made up for this
// run, so that no other program goes through it with the user's sign-in.
public sealed class ProxyRelay : IDisposable {
    static readonly Encoding Text = Encoding.GetEncoding(28591);
    readonly ProxyRoute route;
    readonly TcpListener listener = new TcpListener(IPAddress.Loopback, 0);
    readonly HashSet<TcpClient> open = new HashSet<TcpClient>();
    readonly string pass;
    readonly object gate = new object();      // held by the first request until the proxy has let it in: uv opens twenty connections
    volatile bool letIn;                      // at once, and a wrong password sent as often would lock the user's account
    bool over;
    public readonly string Address;
    public volatile bool Refused;      // the proxy did not let us in; nothing is sent to it after that

    public ProxyRelay(ProxyRoute r) {
        route = r;
        byte[] b = new byte[16];
        using (RandomNumberGenerator g = RandomNumberGenerator.Create()) g.GetBytes(b);
        string word = BitConverter.ToString(b).Replace("-", "").ToLowerInvariant();
        pass = "Basic " + Convert.ToBase64String(Encoding.ASCII.GetBytes("emerald:" + word));
        listener.Start();
        Address = "http://emerald:" + word + "@127.0.0.1:" + ((IPEndPoint)listener.LocalEndpoint).Port;
        Begin(delegate {
            while (true) {
                TcpClient c;
                try { c = listener.AcceptTcpClient(); } catch (Exception) { return; }
                Begin(delegate { Serve(c); });
            }
        });
    }
    public void Dispose() {
        listener.Stop();
        lock (open) { over = true; foreach (TcpClient c in open) c.Close(); open.Clear(); }
    }
    static void Begin(ThreadStart work) { Thread t = new Thread(work); t.IsBackground = true; t.Start(); }
    TcpClient Keep(TcpClient c) { lock (open) { if (over) { c.Close(); throw new IOException("over"); } open.Add(c); } c.NoDelay = true; c.ReceiveTimeout = 120000; return c; }
    void Drop(TcpClient c) { if (c == null) return; lock (open) open.Remove(c); c.Close(); }

    // The lines of a message's head, without the empty one; null when the connection ends first.
    static List<string> ReadHead(Stream s) {
        List<string> lines = new List<string>(); StringBuilder line = new StringBuilder(); int c, all = 0;
        while ((c = s.ReadByte()) >= 0 && ++all < 262144) {
            if (c != '\n') { line.Append((char)c); continue; }
            string l = line.ToString().TrimEnd('\r'); line.Length = 0;
            if (l == "") { if (lines.Count == 0) continue; return lines; }
            lines.Add(l);
        }
        return null;
    }
    static string Value(List<string> head, string name) {
        for (int i = 1; i < head.Count; i++) if (head[i].StartsWith(name + ":", StringComparison.OrdinalIgnoreCase)) return head[i].Substring(name.Length + 1).Trim();
        return "";
    }
    static List<string> Without(List<string> head, params string[] names) {
        return head.FindAll(delegate(string l) { foreach (string n in names) if (l.StartsWith(n + ":", StringComparison.OrdinalIgnoreCase)) return false; return true; });
    }
    static void Send(Stream s, List<string> head, byte[] body) {
        byte[] b = Text.GetBytes(string.Join("\r\n", head.ToArray()) + "\r\n\r\n");
        if (body != null && body.Length > 0) { Array.Resize(ref b, b.Length + body.Length); body.CopyTo(b, b.Length - body.Length); }
        s.Write(b, 0, b.Length);
    }
    static byte[] ReadBytes(Stream s, long n) {
        if (n > 1 << 24) throw new IOException("too large");
        byte[] b = new byte[n]; int at = 0, got;
        while (at < b.Length) { if ((got = s.Read(b, at, b.Length - at)) <= 0) throw new IOException("cut off"); at += got; }
        return b;
    }
    // Reads the page that comes with a 407. False: the connection cannot be used on. True does not mean that it can: HTTP/1.0
    // closes without saying so, and some proxies of HTTP/1.1 do as well (see `again` in Serve).
    static bool SkipBody(Stream s, List<string> head, bool noBody) {
        bool close = Regex.IsMatch(Value(head, "Connection") + Value(head, "Proxy-Connection"), "close", RegexOptions.IgnoreCase);
        long n;
        if (noBody) return !close;
        try {
            if (Value(head, "Transfer-Encoding").ToLowerInvariant().Contains("chunked")) {
                while (true) {
                    string l = "";
                    for (int c; (c = s.ReadByte()) != '\n'; l += (char)c) if (c < 0 || l.Length > 100) return false;
                    n = Convert.ToInt64(l.Split(';')[0].Trim(), 16);
                    ReadBytes(s, n + 2);      // a trailer after the last one is not expected on a 407
                    if (n == 0) return !close;
                }
            }
            if (!long.TryParse(Value(head, "Content-Length"), out n)) return false;
            ReadBytes(s, n);
        } catch (IOException) { return false; }      // the page was cut off; its head says all that is needed
        return !close;
    }
    static bool TimedOut(IOException e) { SocketException s = e.InnerException as SocketException; return s != null && s.SocketErrorCode == SocketError.TimedOut; }

    // The next Proxy-Authorization for this 407, or null when there is none left to try.
    static string SignIn(List<string> answer, bool sameConnection, NetworkCredential user, string host, List<string> tried, ref WindowsSignIn windows) {
        List<string> offers = new List<string>();
        foreach (string l in answer) if (l.StartsWith("Proxy-Authenticate:", StringComparison.OrdinalIgnoreCase)) offers.Add(l.Substring(19).Trim());
        if (windows != null) {
            string last = tried[tried.Count - 1];
            foreach (string o in offers) {
                if (!sameConnection || !o.StartsWith(last + " ", StringComparison.OrdinalIgnoreCase)) continue;
                byte[] more = null;
                try { more = windows.Next(Convert.FromBase64String(o.Substring(last.Length + 1).Split(',')[0].Trim())); } catch (FormatException) { }
                if (more != null && more.Length > 0) return last + " " + Convert.ToBase64String(more);
            }
            windows.Dispose(); windows = null;
        }
        foreach (string scheme in new string[] { "Negotiate", "NTLM", "Basic" }) {
            if (tried.Contains(scheme) || !offers.Exists(delegate(string o) { return Regex.IsMatch(o, "(^|,\\s*)" + scheme + "($|[\\s,])", RegexOptions.IgnoreCase); })) continue;
            tried.Add(scheme);
            if (scheme == "Basic") {
                if (user == CredentialCache.DefaultNetworkCredentials) continue;      // Windows does not give a password out
                return "Basic " + Convert.ToBase64String(Encoding.UTF8.GetBytes((user.Domain != "" ? user.Domain + "\\" : "") + user.UserName + ":" + user.Password));
            }
            windows = new WindowsSignIn(scheme, user, host);
            byte[] first = windows.Next(null);
            if (first != null) return scheme + " " + Convert.ToBase64String(first);
            windows.Dispose(); windows = null;
        }
        return null;
    }

    static List<string> Answer(string status) { return new List<string>(new string[] { "HTTP/1.1 " + status, "Content-Length: 0", "Connection: close" }); }

    void Serve(TcpClient client) {
        TcpClient up = null; WindowsSignIn windows = null; Stream c = null; bool holding = false, told = false;
        try {
            Keep(client); c = client.GetStream();
            List<string> head = ReadHead(c);
            if (head == null) return;
            string[] first = head[0].Split(' ');
            if (first.Length != 3) return;
            if (Value(head, "Proxy-Authorization") != pass) {
                List<string> no = Answer("407 Proxy Authentication Required"); no.Add("Proxy-Authenticate: Basic realm=\"Emerald\""); Send(c, no, null);
                return;
            }
            bool tunnel = first[0] == "CONNECT";
            Uri to = new Uri(tunnel ? "https://" + first[1] + "/" : first[1]), via = route.GetProxy(to);
            long length; long.TryParse(Value(head, "Content-Length"), out length);
            byte[] body = tunnel ? null : ReadBytes(c, length);
            List<string> answer = null;
            if (via == to) {
                up = Keep(new TcpClient(to.DnsSafeHost, to.Port));
                if (!tunnel) {
                    head = Without(head, "Proxy-Authorization", "Proxy-Connection", "Connection");
                    head[0] = first[0] + " " + to.PathAndQuery + " " + first[2]; head.Add("Connection: close");
                    Send(up.GetStream(), head, body);
                }
            } else {
                if (!letIn) Monitor.Enter(gate, ref holding);
                if (Refused) { Send(c, Answer("407 Proxy Authentication Required"), null); return; }
                head = Without(head, "Proxy-Authorization", "Proxy-Connection", "Connection");
                head.Add("Proxy-Connection: Keep-Alive");
                if (!tunnel) head.Add("Connection: Keep-Alive");
                List<string> tried = new List<string>(); string who = "";
                bool again = false;      // no answer: once more on a new connection, because the proxy may have closed this one after its 407
                while (true) {
                    if (up == null) { up = Keep(new TcpClient(via.DnsSafeHost, via.Port)); again = false; }
                    List<string> h = new List<string>(head);
                    if (who != "") h.Add("Proxy-Authorization: " + who);
                    Stream u = up.GetStream();
                    try { Send(u, h, body); answer = ReadHead(u); }
                    catch (IOException e) { if (!again || TimedOut(e)) throw; answer = null; }
                    if (answer == null) {
                        if (!again) throw new IOException("the proxy closed the connection");
                        Drop(up); up = null; continue;
                    }
                    if (!Regex.IsMatch(answer[0], @"^HTTP/1\.\d 407")) break;
                    bool usable = SkipBody(u, answer, first[0] == "HEAD");
                    int turns = tried.Count;
                    who = SignIn(answer, usable, route.GetCredential(via, ""), via.DnsSafeHost, tried, ref windows);
                    if (who == null) { Refused = true; Send(c, Answer("407 Proxy Authentication Required"), null); return; }
                    if (!usable) { Drop(up); up = null; }
                    again = tried.Count > turns;      // a sign-in begins; one in its middle belongs to this connection
                }
                letIn = true;
                if (holding) { Monitor.Exit(gate); holding = false; }
            }
            if (tunnel && (answer == null || Regex.IsMatch(answer[0], @"^HTTP/1\.\d 2"))) answer = new List<string>(new string[] { "HTTP/1.1 200 Connection established" });
            else if (answer != null) { answer = Without(answer, "Connection", "Proxy-Connection", "Keep-Alive"); answer.Add("Connection: close"); }
            told = true;
            if (answer != null) Send(c, answer, null);
            client.ReceiveTimeout = 0; up.ReceiveTimeout = 0;
            TcpClient far = up;
            Begin(delegate { Pump(client, far); try { far.Client.Shutdown(SocketShutdown.Send); } catch (Exception) { } });
            Pump(up, client);
        } catch (Exception) {
            try { if (!told && c != null) Send(c, Answer("502 Bad Gateway"), null); } catch (Exception) { }
        } finally {
            if (holding) Monitor.Exit(gate);
            if (windows != null) windows.Dispose();
            Drop(up); Drop(client);
        }
    }
    static void Pump(TcpClient from, TcpClient to) {
        byte[] b = new byte[131072]; int n;
        try { Stream i = from.GetStream(), o = to.GetStream(); while ((n = i.Read(b, 0, b.Length)) > 0) o.Write(b, 0, n); } catch (Exception) { }
    }
}
}
'@

# The proxy for the downloads as an Emerald.ProxyRoute, or $null when none is in use. Looked up once.
function Get-ProxyRoute {
    if ($script:ProxyLooked) { return $script:ProxyRoute }
    $script:ProxyLooked = $true
    $windows = [Net.WebRequest]::DefaultWebProxy
    $used = [bool]($env:HTTPS_PROXY -or $env:HTTP_PROXY -or $env:ALL_PROXY)
    foreach ($u in "https://files.pythonhosted.org/", "https://developer.download.nvidia.com/", "https://github.com/", "https://pypi.org/", "https://huggingface.co/") {
        if ($used -or $windows -eq $null) { break }
        try { $p = $windows.GetProxy([Uri]$u); $used = ($p -ne $null -and $p -ne [Uri]$u) } catch { }
    }
    if (-not $used) { return $null }
    try {
        if (-not ("Emerald.ProxyRoute" -as [type])) { Add-Type -TypeDefinition $script:ProxyCode -ReferencedAssemblies "System" }
        $script:ProxyRoute = New-Object Emerald.ProxyRoute $env:HTTPS_PROXY, $env:HTTP_PROXY, $env:ALL_PROXY, $env:NO_PROXY, $windows
    } catch {      # a computer that lets no script bring code of its own
        Say-Warn "the installer's own way through a proxy does not work on this computer ($($_.Exception.Message)); trying Windows' settings."
        if ($windows -ne $null) { $windows.Credentials = [Net.CredentialCache]::DefaultCredentials }
        return $null
    }
    if ($script:ProxyRoute.Problem) { Say-Warn "$($script:ProxyRoute.Problem). The installer's own downloads go without it; uv, curl and huggingface_hub, which it starts for some others, still use it." }
    return $script:ProxyRoute
}
# For the message when uv failed: the variable that uv goes by and the installer does not. "" without one.
function Get-UnusedProxyHint {
    if ($script:ProxyRoute -eq $null -or -not $script:ProxyRoute.Problem) { return "" }
    $name = ($script:ProxyRoute.Problem -split ' ')[0]
    return " uv goes by the variable $name. When that proxy does not work, remove the variable (in this PowerShell window: Remove-Item Env:$name) and run the installer again."
}

function Get-ProxyName([string]$Url) { if ($script:ProxyRoute -ne $null) { return $script:ProxyRoute.Name([Uri]$Url) } else { return "" } }

# What to do about a proxy that refuses the sign-in. $Url: an address that was asked for.
function Get-ProxyAdvice([string]$Url = "https://huggingface.co/") {
    $route = $script:ProxyRoute; $name = Get-ProxyName $Url; $at = "proxy:port"
    if ($name) { $at = ($name -split ' ')[0] }
    if ($route -ne $null -and $route.HasName([Uri]$Url)) { $how = "It did not accept the name and password in the address." }
    else { $how = "It did not accept your Windows sign-in, so it wants a name and password." }
    return @"
The proxy $(if ($name) { $name } else { 'of this network' }) refused the sign-in (HTTP 407). $how
       Give them in the variable HTTPS_PROXY and run the installer again. In a PowerShell window in the Emerald folder:
         `$env:HTTPS_PROXY = 'http://NAME:PASSWORD@$at'
         powershell -ExecutionPolicy Bypass -File installer\install.ps1
       Write a name in a Windows domain as DOMAIN%5CNAME, and in both @ as %40, : as %3A, / as %2F, ' as %27 and % as %25. The variable
       is gone when the window is closed. If you do not know the name and password, ask whoever runs the network, or install
       over another one. What is downloaded already is kept.
"@
}

# Runs a script block whose programs download something, with the relay as their proxy when one is in use.
function Invoke-ThroughProxy([scriptblock]$Run) {
    $route = Get-ProxyRoute
    if ($route -eq $null -or $route.Problem) { & $Run; return }
    $relay = New-Object Emerald.ProxyRelay $route
    $set = @{ HTTPS_PROXY = $relay.Address; HTTP_PROXY = $relay.Address; ALL_PROXY = $null; NO_PROXY = "127.0.0.1,localhost" }; $old = @{}
    try {
        foreach ($k in $set.Keys) { $old[$k] = [Environment]::GetEnvironmentVariable($k); [Environment]::SetEnvironmentVariable($k, $set[$k]) }
        & $Run
    } finally {
        foreach ($k in $old.Keys) { [Environment]::SetEnvironmentVariable($k, $old[$k]) }
        if ($relay.Refused) { $script:ProxyRefused = $true }
        $relay.Dispose()
    }
}

# What to do about a site whose certificate is not trusted. $Url "": nobody said which.
function Get-CertificateAdvice([string]$Url) {
    return @"
This computer does not trust the certificate that $(if ($Url) { ([Uri]$Url).Host } else { 'the package server' }) answered with.
       Some company networks and security programs open encrypted connections and sign them again with a certificate of their
       own. It has to be installed in Windows as a trusted root certificate, and here it is not. Ask whoever runs the network
       (or see the settings of the security program), or install over another network. A wrong date has the same effect: this
       computer's says $((Get-Date).ToString("yyyy-MM-dd")). What is downloaded already is kept.
"@
}

# What an answer says that it is, for a message.
function Get-AnswerName($Resp) {
    $type = ([string]$Resp.ContentType -split ';')[0].Trim(); $len = [int64]$Resp.ContentLength
    return "$(if ($type) { $type } else { "something without a type" })$(if ($len -ge 0) { ", $len bytes" }), from $($Resp.ResponseUri.Host)"
}
# A network's sign-in or block page comes with a status of success. What tells it from the file: a length or a place that is not
# the file's, or HTML where no length is given. $Have: the bytes that are here, so the rest was asked for; $Size: the file's, 0
# when it is not known. Returns what came, in words, or "" for the file. A 200 with the whole file instead of its rest is right.
# One without a length that is not named HTML is still open: some proxies that scan downloads answer so, and some pages do.
# Read-Start then goes by its first bytes.
function Get-WrongAnswer($Resp, [int64]$Have, [int64]$Size) {
    $len = [int64]$Resp.ContentLength; $html = [string]$Resp.ContentType -match '^\s*(text/html|application/xhtml)'
    $rest = [int]$Resp.StatusCode -eq 206
    if ($Size -le 0) { $wrong = $html }
    elseif ($rest -and [string]$Resp.Headers["Content-Range"] -match '^\s*bytes\s+(\d+)-\d+/(\d+|\*)\s*$') { $wrong = $Matches[1] -ne "$Have" -or $Matches[2] -notin "$Size", "*" }
    elseif ($len -ge 0) { $wrong = $len -ne $(if ($rest) { $Size - $Have } else { $Size }) }
    else { $wrong = $html -or $rest }      # a part that says neither its place nor its length
    if ($wrong) { return (Get-AnswerName $Resp) } else { return "" }
}
# The first bytes of a whole file whose length nobody said, into $Buf: Count of them. Wrong: they are not the file's. With $Have
# bytes of it in $Part they have to be the same as there. From the first byte on, a file that fits into $Buf (the helper model's
# config.json, which is text) is read to its end and has to have its $Size; a larger one (packs, archives) must not begin as
# plain text, because all of those have bytes in their head that no text has.
function Read-Start($In, [byte[]]$Buf, [string]$Part, [int64]$Have, [int64]$Size) {
    $small = $Size -lt $Buf.Length      # with room for one byte more, which tells a longer answer
    $want = if ($Have -gt 0) { [int][Math]::Min($Have, $Buf.Length) } elseif ($small) { [int]$Size + 1 } else { 1024 }; $n = 0
    while ($n -lt $want -and ($r = $In.Read($Buf, $n, $want - $n)) -gt 0) { $n += $r }
    if ($n -eq 0) { return @{ Count = 0; Wrong = $false } }
    if ($Have -le 0 -and $small) { return @{ Count = $n; Wrong = $n -ne $Size } }
    if ($Have -le 0) { return @{ Count = $n; Wrong = [Text.Encoding]::GetEncoding(28591).GetString($Buf, 0, $n) -notmatch '[\x00-\x08\x0E-\x1A\x1C-\x1F]' } }
    $old = New-Object byte[] $n; $new = New-Object byte[] $n; [Array]::Copy($Buf, $new, $n)
    $f = [IO.File]::OpenRead($Part)
    try { $at = 0; while ($at -lt $n -and ($r = $f.Read($old, $at, $n - $at)) -gt 0) { $at += $r } } finally { $f.Close() }
    return @{ Count = $n; Wrong = -not [Linq.Enumerable]::SequenceEqual($old, $new) }
}
# What comes as text is taken for a page of the network. Anything else is only not the expected file: it may have been replaced.
function Test-PageName([string]$What) { return $What -match '^(text/|application/([a-z.+-]*\+)?(xhtml|json|xml)\b|HTTP 511)' }
# $Part: the begun file, when what came was compared with it.
function Get-PageAdvice([string]$What, [string]$Part = "") {
    $damaged = if ($Part) { " If it is the same over another network, what is here may be damaged: delete $Part and run the installer again." } else { "" }
    if (Test-PageName $What) { return "A page of the network answered instead of the file ($What). Open any page in your browser, sign in, and run the installer again. When no sign-in page appears, the network may block the address: use another one. What arrived is kept.$damaged" }
    return "The server sent something else than the expected file ($What). The file may have been replaced there: look for a newer Emerald on $($script:ReleasePage). Or the network answers in its place: open any page in your browser, and if you have to sign in there, do so and run the installer again. What arrived is kept.$damaged"
}

# Runs uv with the certificates of Windows. When they do not fit, once more with uv's own list, for a Windows that does
# not know the certificate of the package server (it fetches rare root certificates from Microsoft, which some networks
# block). SSL_CERT_FILE and SSL_CERT_DIR replace every list in uv: they are used first, and left out the second time.
# uv.lock holds the packages' hashes, so no list can let a wrong package in. Sets $LASTEXITCODE, CertRefused and CertUrl.
function Invoke-Uv([string]$Uv, [string[]]$Arguments) {
    $ErrorActionPreference = "Continue"      # uv writes all it says to stderr
    $names = "UV_SYSTEM_CERTS", "UV_NATIVE_TLS", "SSL_CERT_FILE", "SSL_CERT_DIR"; $old = @{}      # UV_NATIVE_TLS: the first one's name in older versions
    foreach ($k in $names) { $old[$k] = [Environment]::GetEnvironmentVariable($k) }
    $said = @{ Certificate = $false; Site = ""; Refused = "" }; $script:CertRefused = $false; $script:CertUrl = ""
    $run = {
        & $Uv @Arguments 2>&1 | ForEach-Object {
            $line = "$_"; if ($line -eq "System.Management.Automation.RemoteException") { $line = "" }      # an empty line
            # uv names the address first and the certificate last; only the host is kept, never a name and password before it
            if ($line -match 'https?://(?:[^\s/@`]*@)?([A-Za-z0-9.-]+)') { $said.Site = "https://$($Matches[1])/" }
            if ($line -match "invalid peer certificate") { $said.Certificate = $true; $said.Refused = $said.Site }
            Write-Host $line
        }
    }
    try {
        $env:UV_SYSTEM_CERTS = "true"; $env:UV_NATIVE_TLS = "true"
        Invoke-ThroughProxy $run
        if ($LASTEXITCODE -eq 0 -or $script:ProxyRefused -or -not $said.Certificate) { return }
        if ($env:SSL_CERT_FILE -or $env:SSL_CERT_DIR) {
            Say-Warn "uv does not trust the server's certificate with the list that SSL_CERT_FILE or SSL_CERT_DIR names; trying the certificates of Windows"
            $env:SSL_CERT_FILE = $null; $env:SSL_CERT_DIR = $null
        } else {
            Say-Warn "Windows does not trust the server's certificate; trying uv's own list of certificates"
            $env:UV_SYSTEM_CERTS = "false"; $env:UV_NATIVE_TLS = "false"
        }
        $said.Certificate = $false
        Invoke-ThroughProxy $run
        $script:CertRefused = ($LASTEXITCODE -ne 0 -and $said.Certificate); $script:CertUrl = $said.Refused
    } finally { foreach ($k in $names) { [Environment]::SetEnvironmentVariable($k, $old[$k]) } }
}

# For install.ps1: Get-Download and a JSON file, where a failure ends the run in plain words.
function Save-Download { try { Get-Download @args } catch { Stop-Install $_.Exception.Message } }
function Get-WebJson([string]$Url, [string]$Dest) {
    foreach ($f in $Dest, "$Dest.part") { if (Test-Path -LiteralPath $f) { Remove-Item -LiteralPath $f -Force } }
    Save-Download $Url $Dest
    try { return ([IO.File]::ReadAllText($Dest) | ConvertFrom-Json) }
    catch { Stop-Install "$Url answered with something else than the expected list. A sign-in page of the network may have answered instead: open any page in your browser, sign in, and run the installer again." }
    finally { Remove-Item -LiteralPath $Dest -Force -ErrorAction SilentlyContinue }
}
