# Allow the native speech server (voxeno/native/server.py) on TCP 8000 from Tailscale addresses only.
# The listening process is uv's base Python 3.12 (the venv's python.exe only launches it), so the rule names that
# program. The older port rules "Speaches 8000 - allow Tailscale" and "Speaches 8000 - block non-Tailscale" stay
# and still refuse every non-Tailscale address. Run once, elevated.
$log = Join-Path $PSScriptRoot "speaches-native-firewall.log"
Start-Transcript -Path $log -Force | Out-Null
try {
    $name = "Speech server 8000 - allow Tailscale (native Python)"
    $program = "$env:APPDATA\uv\python\cpython-3.12.11-windows-x86_64-none\python.exe"
    Get-NetFirewallRule -DisplayName $name -ErrorAction SilentlyContinue | Remove-NetFirewallRule
    New-NetFirewallRule -DisplayName $name -Direction Inbound -Protocol TCP -LocalPort 8000 `
        -RemoteAddress 100.64.0.0/10, fd7a:115c:a1e0::/48 -Program $program `
        -Action Allow -Profile Any -ErrorAction Stop | Out-Null
    "RESULT: OK"
} catch {
    "RESULT: FAILED - $($_.Exception.Message)"
} finally {
    Stop-Transcript | Out-Null
}
