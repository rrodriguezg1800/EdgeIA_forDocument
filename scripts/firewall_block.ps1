<#
OS-level layer of the air gap: a Windows Firewall rule that blocks all outbound
traffic from the Python interpreter that runs EdgeDoc Review.

Run from an elevated PowerShell (Run as administrator):

    .\scripts\firewall_block.ps1            # add the rule
    .\scripts\firewall_block.ps1 -Remove    # remove it (needed before pip install or provisioning)

A virtual environment's python.exe is a launcher: the process that would open
sockets is the base interpreter, so both executables are blocked, together with
their pythonw.exe twins (the desktop application starts through pythonw). While
the rule is active, pip and scripts/provision.py cannot download anything.
#>
param(
    [string]$Python = "$env:USERPROFILE\EdgeDocReview\venv\Scripts\python.exe",
    [switch]$Remove
)

$ruleName = "EdgeDocReview - bloquear salida de red"

$identity = [Security.Principal.WindowsIdentity]::GetCurrent()
$isAdmin = ([Security.Principal.WindowsPrincipal]$identity).IsInRole(
    [Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $isAdmin) {
    Write-Error "Ejecute este script desde PowerShell como administrador."
    exit 1
}

Get-NetFirewallRule -DisplayName "$ruleName*" -ErrorAction SilentlyContinue | Remove-NetFirewallRule
if ($Remove) {
    Write-Output "Regla eliminada."
    exit 0
}

if (-not (Test-Path $Python)) {
    Write-Error "No existe $Python. Indique el intérprete con -Python."
    exit 1
}
$base = & $Python -c "import sys; print(sys._base_executable)"
# pythonw.exe (used by "EdgeDoc Review.bat" to start the desktop app without a console) is blocked too.
$candidates = @($Python, $base) | Where-Object { $_ } | ForEach-Object {
    $_
    Join-Path (Split-Path $_ -Parent) "pythonw.exe"
}
$targets = $candidates | Where-Object { Test-Path $_ } | Select-Object -Unique
$index = 0
foreach ($target in $targets) {
    $index++
    New-NetFirewallRule -DisplayName "$ruleName ($index)" -Direction Outbound -Action Block `
        -Program $target -Profile Any | Out-Null
    Write-Output "Salida de red bloqueada para: $target"
}
Write-Output "Listo. Verifique con: python -m edgedoc doctor"
