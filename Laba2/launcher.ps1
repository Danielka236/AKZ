param([string]$Source = '')
$ErrorActionPreference = 'Stop'
$projectRoot = $PSScriptRoot

try {
    $candidates = [System.Collections.Generic.List[string]]::new()
    $candidates.Add((Join-Path $projectRoot '.venv/Scripts/pythonw.exe'))
    $candidates.Add((Join-Path $projectRoot '.venv/Scripts/python.exe'))
    foreach ($entry in @(Get-Command pythonw.exe,python.exe -All -ErrorAction SilentlyContinue)) {
        if ($entry.Source -notlike '*WindowsApps*') { $candidates.Add($entry.Source) }
    }
    foreach ($registryRoot in @('HKCU:\Software\Python\PythonCore', 'HKLM:\Software\Python\PythonCore')) {
        if (Test-Path -LiteralPath $registryRoot) {
            foreach ($versionKey in Get-ChildItem -LiteralPath $registryRoot) {
                $installKey = Join-Path $versionKey.PSPath 'InstallPath'
                if (Test-Path -LiteralPath $installKey) {
                    $installation = (Get-Item -LiteralPath $installKey).GetValue('')
                    if ($installation) { $candidates.Add((Join-Path $installation 'pythonw.exe')) }
                }
            }
        }
    }
    $pythonPath = $candidates | Select-Object -Unique | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
    if (-not $pythonPath) { throw 'Python 3.11+ was not found. Install Python from python.org with Tcl/Tk and run this launcher again.' }
    $bootstrapPath = Join-Path $projectRoot 'launcher.py'
    $argumentList = @('"' + $bootstrapPath + '"')
    if ($Source) { $argumentList += @('--source', '"' + $Source + '"') }
    $logDirectory = Join-Path $projectRoot 'logs'
    New-Item -ItemType Directory -Path $logDirectory -Force | Out-Null
    $errorLog = Join-Path $logDirectory 'bootstrap-error.log'
    $outputLog = Join-Path $logDirectory 'bootstrap-output.log'
    $startInfo = New-Object System.Diagnostics.ProcessStartInfo
    $startInfo.FileName = $pythonPath
    $startInfo.Arguments = $argumentList -join ' '
    $startInfo.WorkingDirectory = $projectRoot
    $startInfo.UseShellExecute = $false
    $startInfo.CreateNoWindow = $true
    $startInfo.RedirectStandardError = $true
    $startInfo.RedirectStandardOutput = $true
    $bootstrap = New-Object System.Diagnostics.Process
    $bootstrap.StartInfo = $startInfo
    [void]$bootstrap.Start()
    $errorTask = $bootstrap.StandardError.ReadToEndAsync()
    $outputTask = $bootstrap.StandardOutput.ReadToEndAsync()
    $bootstrap.WaitForExit()
    $details = $errorTask.Result
    $details | Set-Content -LiteralPath $errorLog -Encoding UTF8
    $outputTask.Result | Set-Content -LiteralPath $outputLog -Encoding UTF8
    $exitCode = $bootstrap.ExitCode
    $bootstrap.Dispose()
    if ($exitCode -ne 0) {
        throw "Launch failed. Install Python 3.11+ with Tcl/Tk if it is missing. Details: $details"
    }
} catch {
    $failureDirectory = Join-Path $projectRoot 'logs'
    New-Item -ItemType Directory -Path $failureDirectory -Force | Out-Null
    $_.Exception.ToString() | Set-Content -LiteralPath (Join-Path $failureDirectory 'launch-error.log') -Encoding UTF8
    Add-Type -AssemblyName System.Windows.Forms
    [System.Windows.Forms.MessageBox]::Show($_.Exception.Message, 'YOLO26 - Launch error', 'OK', 'Error') | Out-Null
    exit 1
}
