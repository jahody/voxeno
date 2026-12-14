# Measures one Kokoro TTS request while sampling host GPU utilization and container CPU.
param([string]$Label = "run", [int]$Parallel = 1)
$scratch = $PSScriptRoot
$text = "This is a longer test sentence for measuring Kokoro speech synthesis speed on the desktop server, so that the audio lasts around nine seconds."
$body = @{ model = "speaches-ai/Kokoro-82M-v1.0-ONNX"; voice = "af_heart"; input = $text; response_format = "wav" } | ConvertTo-Json -Compress
$bodyFile = Join-Path $scratch "tts-body.json"; Set-Content -Path $bodyFile -Value $body -NoNewline -Encoding utf8NoBOM

# GPU sampler (host nvidia-smi, 100 ms) and container CPU sampler (docker stats, ~1 s)
$gpuLog = Join-Path $scratch "gpu-$Label.csv"; $cpuLog = Join-Path $scratch "cpu-$Label.txt"
$gpu = Start-Process nvidia-smi -ArgumentList "--query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader,nounits -lms 100" -RedirectStandardOutput $gpuLog -NoNewWindow -PassThru
$cpuJob = Start-Job -ArgumentList $cpuLog { param($f) while ($true) { docker stats speaches --no-stream --format "{{.CPUPerc}} {{.MemUsage}}" >> $f } }
Start-Sleep -Milliseconds 1500
$baseline = (Get-Content $gpuLog | Select-Object -Last 5 | ForEach-Object { [int]($_ -split ',')[1].Trim() } | Measure-Object -Average).Average

$sw = [Diagnostics.Stopwatch]::StartNew()
$jobs = 1..$Parallel | ForEach-Object { $i = $_; Start-Job -ArgumentList $bodyFile, (Join-Path $scratch "tts-$Label-$i.wav") { param($b, $o)
    $t = [Diagnostics.Stopwatch]::StartNew(); curl.exe -s -o $o -H "Content-Type: application/json" --data-binary "@$b" http://localhost:8000/v1/audio/speech; $t.Stop(); $t.Elapsed.TotalSeconds } }
$times = $jobs | Wait-Job | Receive-Job; $jobs | Remove-Job
$sw.Stop()
Start-Sleep -Milliseconds 800
Stop-Process -Id $gpu.Id -Force; Stop-Job $cpuJob; Remove-Job $cpuJob -Force

$samples = Get-Content $gpuLog | ForEach-Object { $p = $_ -split ','; [pscustomobject]@{ Util = [int]$p[1].Trim(); Mem = [int]$p[2].Trim() } }
$audio = Get-Item (Join-Path $scratch "tts-$Label-1.wav"); $dur = ($audio.Length - 44) / (24000 * 2)
"[$Label] parallel=$Parallel  wall=$([math]::Round($sw.Elapsed.TotalSeconds,2)) s  per-request=$(($times | ForEach-Object { [math]::Round($_,2) }) -join ', ') s"
"[$Label] audio per request: $([math]::Round($dur,2)) s  -> real-time factor (single request): $([math]::Round($dur / ($times | Measure-Object -Minimum).Minimum,1))x"
"[$Label] GPU util: baseline ~$([math]::Round($baseline))%, max $(($samples.Util | Measure-Object -Maximum).Maximum)%, avg during run $([math]::Round(($samples.Util | Measure-Object -Average).Average))%;  GPU mem min/max $(($samples.Mem | Measure-Object -Minimum).Minimum)/$(($samples.Mem | Measure-Object -Maximum).Maximum) MiB"
"[$Label] container CPU samples: $((Get-Content $cpuLog -ErrorAction SilentlyContinue | ForEach-Object { ($_ -split ' ')[0] }) -join ', ')"
