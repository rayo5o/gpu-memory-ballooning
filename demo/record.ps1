# 錄 demo 影片：開一個真的 Windows Terminal 視窗 ssh 進 GPU4、接上 tmux session，用 ffmpeg 錄這個視窗的範圍，
# GPU4 上的 demo/drive.sh 負責在 tmux 裡打字（srun、nvidia-smi、bash demo/demo.sh show），跑完就停止錄影。
# 用法：.\record.ps1 -Job 12345
# 本機測錄影本身（不連 GPU4）：.\record.ps1 -TestSeconds 8
param(
    [string] $Job,
    [int] $Cols = 160,
    [int] $Rows = 45,
    [int] $PosX = 1960,          # 視窗放在哪個螢幕（預設右邊那個 1920x1080 的螢幕）
    [int] $PosY = 20,
    [string] $OutDir = (Join-Path $PSScriptRoot 'video'),
    [int] $TestSeconds = 0
)
$ErrorActionPreference = 'Stop'
if (-not ('RecWin' -as [type])) {
Add-Type @'
using System;
using System.Text;
using System.Collections.Generic;
using System.Runtime.InteropServices;
public static class RecWin {
    public delegate bool EnumProc(IntPtr h, IntPtr p);
    [DllImport("user32.dll")] public static extern bool EnumWindows(EnumProc cb, IntPtr p);
    [DllImport("user32.dll", CharSet=CharSet.Unicode)] public static extern int GetClassName(IntPtr h, StringBuilder s, int n);
    [DllImport("user32.dll")] public static extern bool IsWindowVisible(IntPtr h);
    [DllImport("user32.dll")] public static extern bool SetForegroundWindow(IntPtr h);
    [DllImport("user32.dll")] public static extern bool SetWindowPos(IntPtr h, IntPtr after, int x, int y, int cx, int cy, uint f);
    [DllImport("user32.dll")] public static extern bool PostMessage(IntPtr h, uint m, IntPtr w, IntPtr l);
    [DllImport("user32.dll")] public static extern bool SetProcessDPIAware();
    [StructLayout(LayoutKind.Sequential)] public struct RECT { public int L, T, R, B; }
    [DllImport("dwmapi.dll")] public static extern int DwmGetWindowAttribute(IntPtr h, int a, out RECT r, int size);
    public static List<IntPtr> Terminals() {
        var list = new List<IntPtr>();
        EnumWindows((h, p) => {
            var sb = new StringBuilder(256); GetClassName(h, sb, 256);
            if (sb.ToString() == "CASCADIA_HOSTING_WINDOW_CLASS" && IsWindowVisible(h)) list.Add(h);
            return true; }, IntPtr.Zero);
        return list;
    }
}
'@
}
[RecWin]::SetProcessDPIAware() | Out-Null
New-Item -ItemType Directory -Force $OutDir | Out-Null
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$out = Join-Path $OutDir "demo-$stamp.mp4"

if ($TestSeconds -gt 0) {
    $inner = "ping -n 40 127.0.0.1"   # 不能有分號：wt 會把分號當成開新分頁
} else {
    if (-not $Job) { throw '要給 -Job <demo job 編號>' }
    # 開一個乾淨的 tmux session；狀態列關掉，畫面只有終端機內容
    ssh GPU4 "tmux kill-session -t vtdemo 2>/dev/null; cd /work/ray/vt-demo && tmux new-session -d -s vtdemo -x $Cols -y $Rows 'bash --rcfile demo/bashrc' && tmux set -t vtdemo status off" | Out-Null
    if ($LASTEXITCODE -ne 0) { throw '開 tmux session 失敗' }
    $inner = "ssh -t GPU4 tmux attach -t vtdemo"
}

$before = [RecWin]::Terminals()
Start-Process wt.exe -ArgumentList "-w new --focus --pos $PosX,$PosY --size $Cols,$Rows $inner"   # --focus：不顯示分頁列
$h = $null
for ($i = 0; $i -lt 60 -and -not $h; $i++) {
    Start-Sleep -Milliseconds 500
    $h = [RecWin]::Terminals() | Where-Object { $before -notcontains $_ } | Select-Object -First 1
}
if (-not $h) { throw '找不到新開的終端機視窗' }
Start-Sleep -Seconds 3   # 等 ssh 連上、tmux 接好
$TOPMOST = [IntPtr](-1); $NOTOPMOST = [IntPtr](-2)
[RecWin]::SetWindowPos($h, $TOPMOST, 0, 0, 0, 0, 0x0003) | Out-Null   # 保持在最上層，不被別的視窗擋到
[RecWin]::SetForegroundWindow($h) | Out-Null
Start-Sleep -Milliseconds 800
$r = New-Object RecWin+RECT
[RecWin]::DwmGetWindowAttribute($h, 9, [ref]$r, [Runtime.InteropServices.Marshal]::SizeOf($r)) | Out-Null
$w = ($r.R - $r.L) -band -2; $hh = ($r.B - $r.T) -band -2   # 影片寬高要是偶數
Write-Host "錄影範圍：($($r.L), $($r.T)) $w x $hh -> $out"

$psi = New-Object System.Diagnostics.ProcessStartInfo 'ffmpeg'
$psi.Arguments = "-hide_banner -loglevel error -f gdigrab -framerate 30 -offset_x $($r.L) -offset_y $($r.T) -video_size ${w}x${hh} -draw_mouse 0 -i desktop -c:v libx264 -preset veryfast -crf 20 -pix_fmt yuv420p -y `"$out`""
$psi.UseShellExecute = $false
$psi.RedirectStandardInput = $true
$ff = [System.Diagnostics.Process]::Start($psi)
Start-Sleep -Seconds 1

try {
    if ($TestSeconds -gt 0) {
        Start-Sleep -Seconds ($TestSeconds + 2)
    } else {
        ssh GPU4 "cd /work/ray/vt-demo && bash demo/drive.sh $Job"
        if ($LASTEXITCODE -ne 0) { Write-Warning "drive.sh 結束碼 $LASTEXITCODE" }
    }
} finally {
    $ff.StandardInput.Write('q'); $ff.StandardInput.Close()   # 讓 ffmpeg 正常收尾，mp4 才完整
    if (-not $ff.WaitForExit(30000)) { $ff.Kill() }
    [RecWin]::SetWindowPos($h, $NOTOPMOST, 0, 0, 0, 0, 0x0003) | Out-Null
    [RecWin]::PostMessage($h, 0x0010, [IntPtr]::Zero, [IntPtr]::Zero) | Out-Null   # 關掉視窗
}
Write-Host "影片：$out"
