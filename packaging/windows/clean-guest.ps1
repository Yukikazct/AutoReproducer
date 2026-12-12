# Run inside a disposable, clean Windows 10/11 x64 guest using Windows PowerShell.
# The guest gets the installer and smoke.py from a read-only host share.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Installer,
    [Parameter(Mandatory)][string]$EvidenceDirectory
)
$ErrorActionPreference = 'Stop'
$setupPath = (Resolve-Path -LiteralPath $Installer).Path
$smokePath = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot 'smoke.py')).Path
$rootPath = [IO.Path]::GetFullPath($EvidenceDirectory)
if (Test-Path -LiteralPath $rootPath) { throw 'Choose a new guest evidence directory.' }
New-Item -ItemType Directory -Path $rootPath | Out-Null
$before = [ordered]@{
    windows = [Environment]::OSVersion.VersionString
    architecture = $env:PROCESSOR_ARCHITECTURE
    python_commands = @(Get-Command python,python3,py -All -ErrorAction SilentlyContinue | ForEach-Object Source)
    git_commands = @(Get-Command git -All -ErrorAction SilentlyContinue | ForEach-Object Source)
}
$before | ConvertTo-Json -Depth 3 | Set-Content -LiteralPath (Join-Path $rootPath 'guest-before-install.json') -Encoding UTF8
# A fresh Microsoft Store execution alias is not an installed Python runtime.
$realPython = @($before.python_commands | Where-Object { $_ -notlike '*\Microsoft\WindowsApps\python*.exe' })
if ($realPython.Count -or $before.git_commands.Count) { throw 'This clean-guest check needs a guest without preinstalled Python or Git.' }

$bootstrap = Join-Path $rootPath 'bundled-python'
$install = Start-Process -FilePath $setupPath -ArgumentList "/S /PORTABLE /D=$bootstrap" -WindowStyle Hidden -Wait -PassThru
if ($install.ExitCode -ne 0) { throw "Initial offline install failed with $($install.ExitCode)." }
try {
    $env:AUTOREPRO_DESKTOP_HOME = Join-Path $rootPath 'browser-profile'
    $launcher = Join-Path $bootstrap 'package\AutoReproducer.exe'
    $appProcess = Start-Process -FilePath $launcher -WindowStyle Hidden -PassThru
    try {
        $deadline = (Get-Date).AddSeconds(100)
        $browser = $null
        $sessionFile = Join-Path $env:AUTOREPRO_DESKTOP_HOME 'desktop-session.json'
        while ((Get-Date) -lt $deadline -and -not $browser) {
            if ($appProcess.HasExited) { throw 'Desktop launcher exited before the browser connected.' }
            if (Test-Path -LiteralPath $sessionFile) {
                $session = Get-Content -LiteralPath $sessionFile -Raw -Encoding UTF8 | ConvertFrom-Json
                $port = ([uri]$session.url).Port
                $clients = Get-NetTCPConnection -RemoteAddress 127.0.0.1 -RemotePort $port -State Established -ErrorAction SilentlyContinue
                $browser = $clients | ForEach-Object { Get-Process -Id $_.OwningProcess -ErrorAction SilentlyContinue } |
                    Where-Object { $_.ProcessName -match '^(msedge|chrome|firefox|brave|opera|iexplore)$' } | Select-Object -First 1
            }
            Start-Sleep -Milliseconds 300
        }
        if (-not $browser) { throw 'The default browser did not connect to the local application.' }
        @{ browser = $browser.ProcessName; port = $port } | ConvertTo-Json |
            Set-Content -LiteralPath (Join-Path $rootPath 'guest-browser.json') -Encoding UTF8
    } finally {
        $stopped = Start-Process -FilePath $launcher -ArgumentList '--stop' -WindowStyle Hidden -Wait -PassThru
        if ($stopped.ExitCode -ne 0) { throw 'Desktop process did not stop cleanly.' }
    }
    # The test driver itself is the installed product's interpreter.
    $python = Join-Path $bootstrap 'package\python\python.exe'
    & $python -I $smokePath $setupPath --work (Join-Path $rootPath 'acceptance') --registered
    if ($LASTEXITCODE -ne 0) { throw "Installer smoke failed with $LASTEXITCODE." }
} finally {
    $uninstall = Join-Path $bootstrap 'Uninstall.exe'
    if (Test-Path -LiteralPath $uninstall) {
        # Run a separate copy so both the installed binary and registration are removable.
        $copy = Join-Path $rootPath 'remove-bootstrap.exe'
        Copy-Item -LiteralPath $uninstall -Destination $copy
        $removal = Start-Process -FilePath $copy -ArgumentList "/S _?=$bootstrap" -WindowStyle Hidden -Wait -PassThru
        if ($removal.ExitCode -ne 0) { Write-Error "Bootstrap removal failed with $($removal.ExitCode)." }
    }
}
