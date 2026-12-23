$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $MyInvocation.MyCommand.Path
$python = Join-Path $project '.venv\Scripts\pythonw.exe'
if (-not (Test-Path -LiteralPath $python)) {
    $pythonConsole = Join-Path $project '.venv\Scripts\python.exe'
    $py = Get-Command py -ErrorAction SilentlyContinue
    if (-not $py) {
        Add-Type -AssemblyName PresentationFramework
        [System.Windows.MessageBox]::Show('Python 3.10+ is required. Install Python and enable Add Python to PATH, then launch this shortcut again.', 'Fuzzy CPU Scheduler') | Out-Null
        exit 1
    }
    & $py.Source -3 -m venv (Join-Path $project '.venv')
    if ($LASTEXITCODE -ne 0) { throw 'Could not create the project Python environment.' }
    & $pythonConsole -m pip install -r (Join-Path $project 'requirements.txt')
    if ($LASTEXITCODE -ne 0) { throw 'Could not install project dependencies. Check your internet connection and try again.' }
}
Start-Process -FilePath $python -ArgumentList @((Join-Path $project 'main.py'), '--gui') -WorkingDirectory $project
