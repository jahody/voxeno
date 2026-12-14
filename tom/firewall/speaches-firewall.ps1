$log = Join-Path $PSScriptRoot "speaches-firewall.log"
Start-Transcript -Path $log -Force | Out-Null
try {
    $names = "Speaches 8000 - allow Tailscale", "Speaches 8000 - block non-Tailscale"
    Get-NetFirewallRule -DisplayName $names -ErrorAction SilentlyContinue | Remove-NetFirewallRule

    New-NetFirewallRule -DisplayName "Speaches 8000 - allow Tailscale" -Direction Inbound -Protocol TCP -LocalPort 8000 `
        -RemoteAddress 100.64.0.0/10, fd7a:115c:a1e0::/48 -Action Allow -Profile Any -ErrorAction Stop | Out-Null

    New-NetFirewallRule -DisplayName "Speaches 8000 - block non-Tailscale" -Direction Inbound -Protocol TCP -LocalPort 8000 `
        -RemoteAddress 0.0.0.0-100.63.255.255, 100.128.0.0-126.255.255.255, 128.0.0.0-255.255.255.255, `
                       ::2-fd7a:115c:a1df:ffff:ffff:ffff:ffff:ffff, fd7a:115c:a1e1::-ffff:ffff:ffff:ffff:ffff:ffff:ffff:ffff `
        -Action Block -Profile Any -ErrorAction Stop | Out-Null

    "RESULT: OK"
} catch {
    "RESULT: FAILED - $($_.Exception.Message)"
} finally {
    Stop-Transcript | Out-Null
}
