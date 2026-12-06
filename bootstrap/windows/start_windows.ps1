param(
    [string]$LaunchUrl = "https://www.python.org/downloads/windows/",
    [ValidateSet("cpu", "cuda")]
    [string]$Variant,
    [switch]$InstallOnly
)

$ErrorActionPreference = "Stop"
Add-Type -AssemblyName PresentationFramework | Out-Null

$BootstrapRoot = Split-Path -Parent $PSScriptRoot
$ProjectRoot = Split-Path -Parent $BootstrapRoot
Set-Location $ProjectRoot
$VariantFile = Join-Path $ProjectRoot "output\.startup_variant"

function Get-StoredVariant {
    if (-not (Test-Path $VariantFile)) {
        return $null
    }

    $value = (Get-Content $VariantFile -Raw).Trim().ToLowerInvariant()
    if ($value -in @("cpu", "cuda")) {
        return $value
    }

    return $null
}

function Set-StoredVariant {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Variant
    )

    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $VariantFile) | Out-Null
    Set-Content -Path $VariantFile -Value $Variant -Encoding UTF8
}

function Get-PythonCommand {
    $preferred = @("3.12", "3.13", "3.14", "3.11", "3.10")
    $candidates = @($preferred | ForEach-Object { @{ Exe = "py"; Args = @("-$_") } })
    $candidates += @(
        @{ Exe = "python"; Args = @() },
        @{ Exe = "python3"; Args = @() }
    )
    if ($env:LOCALAPPDATA) {
        foreach ($version in $preferred) {
            # The Python install manager can coexist with a legacy py launcher
            # that does not enumerate all of its managed interpreters.
            foreach ($build in @("64", "arm64", "32")) {
                $managed = Join-Path $env:LOCALAPPDATA "Python\pythoncore-${version}-${build}\python.exe"
                if (Test-Path -LiteralPath $managed -PathType Leaf) {
                    $candidates += @{ Exe = $managed; Args = @() }
                }
            }
        }
    }

    foreach ($candidate in $candidates) {
        $command = Get-Command $candidate.Exe -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
        if (-not $command) { continue }
        try {
            $argsForPython = $candidate.Args
            $resolved = & $command.Source @argsForPython -c "import sys; v=sys.version_info; print(sys.executable) if (3,10) <= v[:2] < (3,15) and v.releaselevel == 'final' else sys.exit(1)" 2>$null
            if ($LASTEXITCODE -eq 0 -and $resolved -and (Test-Path -LiteralPath $resolved -PathType Leaf)) {
                return $resolved
            }
        }
        catch {
            # A missing launcher tag or failing interpreter is not usable.
            continue
        }
    }

    return $null
}

function Show-PythonMissingDialog {
    $message = @"
ImageCluster on Windows requires a stable Python 3.10 through 3.14.
Python 3.12 is recommended for the automatic installation.

Choose Yes to try the automatic Windows installer, or No to open the official download page.
"@

    $result = [System.Windows.MessageBox]::Show(
        $message,
        "ImageCluster",
        [System.Windows.MessageBoxButton]::YesNoCancel,
        [System.Windows.MessageBoxImage]::Warning
    )

    switch ($result) {
        "Yes" {
            if (Get-Command winget -ErrorAction SilentlyContinue) {
                Start-Process winget -ArgumentList @(
                    "install",
                    "-e",
                    "--id",
                    "Python.Python.3.12",
                    "--source",
                    "winget"
                ) | Out-Null
            }
            else {
                Start-Process $LaunchUrl | Out-Null
            }
        }
        "No" {
            Start-Process $LaunchUrl | Out-Null
        }
    }
}

function Select-TorchVariant {
    $message = @"
Choose the Windows startup mode.

Yes = CPU, the safest first choice.
No  = CUDA, only for compatible NVIDIA systems.
Cancel = stop.
"@

    $result = [System.Windows.MessageBox]::Show(
        $message,
        "ImageCluster",
        [System.Windows.MessageBoxButton]::YesNoCancel,
        [System.Windows.MessageBoxImage]::Question
    )

    switch ($result) {
        "Yes" { return "cpu" }
        "No" { return "cuda" }
        default { return $null }
    }
}

$python = Get-PythonCommand
if (-not $python) {
    Show-PythonMissingDialog
    exit 1
}

$selectedVariant = if ($Variant) { $Variant } else { Get-StoredVariant }
if (-not $selectedVariant) {
    $selectedVariant = Select-TorchVariant
}
if (-not $selectedVariant) {
    exit 1
}

$launchArgs = @("launcher.py", "--torch", $selectedVariant)
if ($InstallOnly) {
    $launchArgs += @("--no-start", "--reinstall")
}
else {
    Set-StoredVariant -Variant $selectedVariant
}
& $python @launchArgs
exit $LASTEXITCODE
