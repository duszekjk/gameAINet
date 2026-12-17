param([ValidateSet('auto','cpu','cu126','cu128')][string]$Compute = 'auto')
$ErrorActionPreference = 'Stop'
Set-Location (Join-Path $PSScriptRoot '..')
$root = (Get-Location).Path
function Check-Exit { if ($LASTEXITCODE -ne 0) { throw "Command failed: $LASTEXITCODE" } }
if ($env:PROCESSOR_ARCHITECTURE -eq 'ARM64' -or $env:PROCESSOR_ARCHITEW6432 -eq 'ARM64') { Write-Host 'Windows ARM detected: using x64 emulation; install x64 Python 3.11 and x64 .NET SDK.' }
$dotnetCandidates = @((Join-Path $env:ProgramFiles 'dotnet\x64\dotnet.exe'), (Join-Path $env:ProgramFiles 'dotnet\dotnet.exe'))
$dotnetCommand = Get-Command dotnet -ErrorAction SilentlyContinue
if ($dotnetCommand) { $dotnetCandidates += $dotnetCommand.Source }
$dotnetExe = $null
foreach ($candidate in ($dotnetCandidates | Select-Object -Unique)) {
    if (!(Test-Path $candidate)) { continue }
    $sdks = & $candidate --list-sdks
    if ($LASTEXITCODE -eq 0 -and ($sdks -match '^10\.')) { $dotnetExe = $candidate; break }
}
if (!$dotnetExe) { throw 'No .NET 10 SDK found. Install Microsoft.DotNet.SDK.10 with winget and restart CMD.' }
Write-Host "Using .NET SDK: $dotnetExe"
if (!(Test-Path '.venv\Scripts\python.exe')) { py -3.11-64 -m venv .venv; Check-Exit }
& .\.venv\Scripts\python.exe -c "import platform; assert platform.machine().lower() in ('amd64','x86_64'), 'Use x64 Python, not ARM64 Python'"
Check-Exit
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
Check-Exit
$nvidia = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if ($Compute -eq 'auto') {
    $Compute = 'cpu'
    if ($nvidia) {
        $caps = & $nvidia.Source --query-gpu=compute_cap --format=csv,noheader,nounits
        if ($LASTEXITCODE -eq 0) {
            $versions = @($caps | ForEach-Object { if ($_ -match '^\s*(\d+)\.(\d+)\s*$') { [version]$_.Trim() } })
            if ($versions.Count -gt 0) {
                $min = $versions | Sort-Object | Select-Object -First 1
                if ($min -ge [version]'7.5') { $Compute = 'cu128' }
                elseif ($min -ge [version]'5.0') { $Compute = 'cu126' }
            }
        }
    }
}
$index = "https://download.pytorch.org/whl/$Compute"
Write-Host "Installing PyTorch backend: $Compute"
$installedBackend = & .\.venv\Scripts\python.exe -c "import importlib.metadata as m; print(next((d.version.split('+')[-1] for d in m.distributions() if d.metadata['Name'].lower() == 'torch'), 'missing'))"
if ($LASTEXITCODE -ne 0 -or $installedBackend -ne $Compute) {
    & .\.venv\Scripts\python.exe -m pip uninstall -y torch torchvision
    Check-Exit
}
& .\.venv\Scripts\python.exe -m pip install --upgrade --index-url $index torch torchvision
Check-Exit
& .\.venv\Scripts\python.exe -m pip install -r training\mlp-requirements.txt -r education\racing-ai\recording-requirements.txt
Check-Exit
& .\.venv\Scripts\python.exe -m pip check
Check-Exit
& .\.venv\Scripts\python.exe -c "import torch, torchvision, cv2, ultralytics, onnxruntime, pynput, mss; print('Python dependencies OK; CUDA:', torch.cuda.is_available())"
Check-Exit
if ($Compute -ne 'cpu') {
    & .\.venv\Scripts\python.exe -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable: update NVIDIA driver or rerun with -Compute cpu'; print(torch.cuda.get_device_name(0)); print(torch.ones(1, device='cuda').item())"
    Check-Exit
}
if (!(Get-Command dot -ErrorAction SilentlyContinue) -and !(Test-Path "$env:ProgramFiles\Graphviz\bin\dot.exe")) {
    Write-Host 'Installing Graphviz for architecture diagrams'
    winget install --id Graphviz.Graphviz -e --accept-package-agreements --accept-source-agreements
    if ($LASTEXITCODE -ne 0) { Write-Warning 'Graphviz installation failed; architecture diagrams require Graphviz.' }
}
$out = Join-Path $root 'windows\native\installed'
& $dotnetExe publish windows/native/GameAINet.Windows.csproj -c Release -p:Platform=x64 -r win-x64 --self-contained true -o $out
Check-Exit
$exe = Join-Path $out 'GameAINet.Windows.exe'
if (!(Test-Path $exe)) { throw "Published executable not found: $exe" }
$shell = New-Object -ComObject WScript.Shell
foreach ($folder in @([Environment]::GetFolderPath('DesktopDirectory'), [Environment]::GetFolderPath('Programs'))) {
    $shortcut = $shell.CreateShortcut((Join-Path $folder 'GameAINet.lnk'))
    $shortcut.TargetPath = $exe
    $shortcut.WorkingDirectory = $root
    $shortcut.Save()
}
Start-Process $exe -WorkingDirectory $root
