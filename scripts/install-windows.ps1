$ErrorActionPreference = 'Stop'
Set-Location (Join-Path $PSScriptRoot '..')
$root = (Get-Location).Path
function Check-Exit { if ($LASTEXITCODE -ne 0) { throw "Command failed: $LASTEXITCODE" } }
if (!(Test-Path '.venv\Scripts\python.exe')) { py -3.11 -m venv .venv; Check-Exit }
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
Check-Exit
& .\.venv\Scripts\python.exe -m pip install -r training\mlp-requirements.txt -r education\racing-ai\recording-requirements.txt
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
