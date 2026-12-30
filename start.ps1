param(
    [Parameter(Position = 0)]
    [string]$Cmd = "help",
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$Rest
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Bin = Join-Path $Root "target\release\acopf.exe"
$OfflineArgs = @()
if ($env:ACOPF_OFFLINE -eq "1" -or (Test-Path (Join-Path $Root "vendor"))) { $OfflineArgs = @("--offline") }

function Ensure-Bin {
    Push-Location $Root
    cargo build @OfflineArgs --release -p acopf-cli --quiet
    Pop-Location
}

switch ($Cmd) {
    { $_ -in @("solve", "verify", "certify", "series", "bench", "bench-gpu", "screen-n1", "serve", "gpu-info") } {
        Ensure-Bin
        & $Bin $Cmd @Rest
    }
    "colab-l4" { python (Join-Path $Root "scripts\colab_l4_bench.py") @Rest }
    "prove-external" {
        Ensure-Bin
        $noPy = $Rest -contains "--no-py-check"
        $fwd = $Rest | Where-Object { $_ -ne "--no-py-check" }
        $tmp = Join-Path ([System.IO.Path]::GetTempPath()) ("acopf_prove_" + [System.Guid]::NewGuid().ToString("N"))
        New-Item -ItemType Directory -Path $tmp | Out-Null
        try {
            & $Bin prove-external --dump-solutions-dir $tmp @fwd
            if (-not $noPy) {
                python (Join-Path $Root "python\acopf\independent_verify.py") $tmp
            }
        } finally { Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue }
    }
    "mcp" { node --experimental-strip-types (Join-Path $Root "mcp\src\mcp_server.ts") @Rest }
    "verify-fast" {
        Push-Location $Root
        cargo test @OfflineArgs --workspace --tests
        cargo build @OfflineArgs --release -p acopf-ffi -p acopf-cli --quiet
        $env:PYTHONPATH = Join-Path $Root "python"
        pytest -q (Join-Path $Root "python\tests")
        node --experimental-strip-types --test (Join-Path $Root "mcp\test\mcp_server.test.ts")
        Pop-Location
    }
    "test" {
        Push-Location $Root
        cargo test @OfflineArgs --release --workspace
        cargo build @OfflineArgs --release -p acopf-ffi -p acopf-cli --quiet
        $env:PYTHONPATH = Join-Path $Root "python"
        pytest (Join-Path $Root "python\tests")
        node --experimental-strip-types --test (Join-Path $Root "mcp\test\mcp_server.test.ts")
        Pop-Location
    }
    default { Write-Host "Usage: .\start.ps1 <solve|verify|certify|series|bench|bench-gpu|colab-l4|prove-external|screen-n1|serve|gpu-info|mcp|verify-fast|test> [args...]" }
}
