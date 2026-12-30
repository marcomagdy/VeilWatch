# Tests a self-contained Windows build. Usage: pwsh tests/smoke.ps1 path\to\veilwatch.exe
param([Parameter(Mandatory)][string]$Exe)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false

$Exe = (Resolve-Path $Exe).Path
$conf = Join-Path $PSScriptRoot 'smoke.conf'
$data = Join-Path $PSScriptRoot 'data'

function Assert($ok, $message) {
    if (-not $ok) { throw "FAILED: $message" }
    Write-Host "ok: $message"
}

function Invoke-Veilwatch {
    $out = (& $Exe @args 2>&1 | Out-String)
    Write-Host $out
    Assert ($LASTEXITCODE -eq 0) "exit code 0 from: $args"
    $out
}

# --- Only DLLs that ship with Windows ---
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$dumpbin = & $vswhere -latest -products * -find 'VC\Tools\MSVC\**\bin\Hostx64\x64\dumpbin.exe' | Select-Object -First 1
$dlls = @(& $dumpbin /nologo /dependents $Exe | ForEach-Object { if ($_ -match '^\s+(\S+\.dll)\s*$') { $Matches[1] } })
Write-Host "DLLs: $($dlls -join ', ')"
Assert ($dlls.Count -gt 0) 'dumpbin listed the DLLs'
# System32 on a build machine also holds the Visual C++ redistributable, so rule that out by name.
$bad = @($dlls | Where-Object {
    $_ -match '^(vcruntime|msvcp|concrt|vcomp|ucrtbased|opencv|av|sw)' -or
    ($_ -notmatch '^api-ms-win-' -and -not (Test-Path "$env:SystemRoot\System32\$_"))
})
Assert ($bad.Count -eq 0) "no DLLs to ship beside the exe $bad"

$work = Join-Path ([IO.Path]::GetTempPath()) "veilwatch-smoke-$PID"
New-Item -ItemType Directory $work | Out-Null
Push-Location $work
try {
    # --- Images ---
    $out = Invoke-Veilwatch check -c $conf "$data\closed.png"
    Assert ($out -match 'verdict:\s+CLOSED') 'the image reads CLOSED'

    # --- A trained model. tests/make_model.py makes these files ---
    $model = "$data\model"
    Set-Content model.conf "detector = model`nmodel_file = $model\model.onnx"
    foreach ($case in @(('closed', 'CLOSED'), ('open', 'OPEN'), ('other', 'NEITHER'), ('flat', 'NEITHER'))) {
        $out = Invoke-Veilwatch check -c model.conf "$model\$($case[0]).png"
        Assert ($out -match "verdict:\s+$($case[1])") "the model reads $($case[0]).png as $($case[1])"
    }
    Set-Content broken.onnx 'not a model'
    Copy-Item "$model\model.json" .
    Set-Content broken.conf "detector = model`nmodel_file = broken.onnx"
    $out = (& $Exe check -c broken.conf "$model\open.png" 2>&1 | Out-String)
    Assert ($LASTEXITCODE -eq 1 -and $out -match 'cannot load broken.onnx') 'a damaged model is an error, not a crash'

    # --- Video, trigger, snapshot, command ---
    $clip = "$data\closed-then-open.mp4"
    $out = Invoke-Veilwatch run -c $conf --source $clip
    Assert ($out -match 'TRIGGER: veil opened, snapshot') 'the clip fires and saves a snapshot'
    for ($i = 0; $i -lt 50 -and -not (Get-Content fired.txt -ErrorAction Ignore); $i++) { Start-Sleep -Milliseconds 200 }
    $fired = Get-Content fired.txt -Raw
    Assert ($fired -match '^opened (snapshots/opened-\S+\.jpg)') 'the command ran with its variables'
    Assert (Test-Path $Matches[1]) 'the snapshot exists'

    # --- State file ---
    $out = Invoke-Veilwatch run -c $conf --source $clip
    Assert ($out -match 'already fired today') 'it does not fire twice in a day'

    # --- RTSP: a listener that only checks for a real RTSP request ---
    $listener = [Net.Sockets.TcpListener]::new([Net.IPAddress]::Loopback, 0)
    $listener.Start()
    $client = $null
    $url = "rtsp://127.0.0.1:$($listener.LocalEndpoint.Port)/test"
    $process = Start-Process $Exe -ArgumentList 'run', '-c', "`"$conf`"", '--source', $url, '--dry-run' -PassThru -NoNewWindow
    try {
        $accept = $listener.AcceptTcpClientAsync()
        Assert ($accept.Wait(20000)) 'it connects to an RTSP address'
        $client = $accept.Result
        $client.ReceiveTimeout = 10000
        $line = [IO.StreamReader]::new($client.GetStream()).ReadLine()
        Assert ($line -like "OPTIONS $url*RTSP/1.0") "it speaks RTSP: $line"
    }
    finally {
        if (-not $process.HasExited) { $process.Kill(); $process.WaitForExit() }
        if ($client) { $client.Dispose() }
        $listener.Stop()
    }
}
finally {
    Pop-Location
    Remove-Item $work -Recurse -Force -ErrorAction Ignore
}
Write-Host 'All smoke tests passed.'
exit 0
