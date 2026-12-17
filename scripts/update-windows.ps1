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
if (!(Test-Path '.venv\Scripts\python.exe')) { throw 'Existing Python environment not found. Run install-windows.ps1 first.' }
if (Get-Process -Name 'GameAINet.Windows' -ErrorAction SilentlyContinue) { throw 'Close GameAINet before updating.' }
git pull --ff-only
Check-Exit
$out = Join-Path $root 'windows\native\installed'
& $dotnetExe publish windows/native/GameAINet.Windows.csproj -c Release -p:Platform=x64 -r win-x64 --self-contained true -o $out
Check-Exit
$exe = Join-Path $out 'GameAINet.Windows.exe'
if (!(Test-Path $exe)) { throw "Published executable not found: $exe" }
Start-Process $exe -WorkingDirectory $root
