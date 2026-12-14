$log = Join-Path $PSScriptRoot "speaches-gate-firewall.log"
Start-Transcript -Path $log -Force | Out-Null
try {
    $name = "Speaches gate 8001 - allow Tailscale"
    Get-NetFirewallRule -DisplayName $name -ErrorAction SilentlyContinue | Remove-NetFirewallRule
    New-NetFirewallRule -DisplayName $name -Direction Inbound -Protocol TCP -LocalPort 8001 `
        -RemoteAddress 100.64.0.0/10, fd7a:115c:a1e0::/48 -Program "C:\Python314\pythonw.exe" `
        -Action Allow -Profile Any -ErrorAction Stop | Out-Null
    "RESULT: OK"
} catch {
    "RESULT: FAILED - $($_.Exception.Message)"
} finally {
    Stop-Transcript | Out-Null
}
