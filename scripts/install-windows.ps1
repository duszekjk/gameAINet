$ErrorActionPreference = 'Stop'
Set-Location (Join-Path $PSScriptRoot '..')
$root = (Get-Location).Path
function Check-Exit { if ($LASTEXITCODE -ne 0) { throw "Command failed: $LASTEXITCODE" } }
if ($env:PROCESSOR_ARCHITECTURE -eq 'ARM64' -or $env:PROCESSOR_ARCHITEW6432 -eq 'ARM64') { Write-Host 'Windows ARM detected: using x64 emulation; install x64 Python 3.11 and x64 .NET SDK.' }
if (!(Test-Path '.venv\Scripts\python.exe')) { py -3.11-64 -m venv .venv; Check-Exit }
& .\.venv\Scripts\python.exe -c "import platform; assert platform.machine().lower() in ('amd64','x86_64'), 'Use x64 Python, not ARM64 Python'"
Check-Exit
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
Check-Exit
& .\.venv\Scripts\python.exe -m pip install -r training\mlp-requirements.txt -r education\racing-ai\recording-requirements.txt
Check-Exit
& .\.venv\Scripts\python.exe -m pip check
Check-Exit
& .\.venv\Scripts\python.exe -c "import torch, torchvision, cv2, ultralytics, onnxruntime, pynput, mss; print('Python dependencies OK; CUDA:', torch.cuda.is_available())"
Check-Exit
$out = Join-Path $root 'windows\native\installed'
dotnet publish windows/native/GameAINet.Windows.csproj -c Release -p:Platform=x64 -r win-x64 --self-contained true -o $out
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
