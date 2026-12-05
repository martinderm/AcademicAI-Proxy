# AcademicAI Proxy - lokaler Teststart mit isolierten Defaults.
#
# Jede Testinstanz bekommt einen eigenen Port und eine eigene PID-Datei:
#   ACADEMICAI_TEST_PORT  Port der Testinstanz (Default: 11436); ungueltige Werte und
#                         der Live-Port 11435 brechen ab
#   PID-Datei             .test-runtime/server-<port>.pid
#
# Die Live-PID-Datei server.pid im Repo-Wurzelverzeichnis wird nie gelesen oder
# geschrieben. Der Proxy-Schluessel der Testinstanz wird in dieser Reihenfolge
# aufgeloest:
#   1. ACADEMICAI_TEST_PROXY_API_KEY aus dem Prozess-Env (gewinnt gegen die Datei),
#   2. sonst der Testwert aus .env.localtest,
#   3. sonst bleibt ein geerbter ACADEMICAI_PROXY_API_KEY unveraendert; der Server
#      validiert ihn dann fail-closed.
# Analog gewinnt ein explizit gesetzter Prozess-ACADEMICAI_TEST_PORT gegen die Datei.

function Import-EnvFile {
    param(
        [string]$Path,
        [string[]]$PreserveExisting = @()
    )
    if (-not (Test-Path -LiteralPath $Path)) {
        return
    }

    Get-Content -LiteralPath $Path | ForEach-Object {
        if ($_ -match '^\s*#' -or $_ -match '^\s*$') {
            return
        }
        $parts = $_ -split '=', 2
        if ($parts.Count -eq 2) {
            $key = $parts[0].Trim()
            # Ein explizit im Prozess-Env gesetzter Wert gewinnt gegen die Datei;
            # ein leerer/nicht gesetzter Wert laesst den Dateiwert zu.
            if ($PreserveExisting -contains $key -and [System.Environment]::GetEnvironmentVariable($key, 'Process')) {
                return
            }
            [System.Environment]::SetEnvironmentVariable($key, $parts[1].Trim(), 'Process')
        }
    }
}

function Get-EnvFileValue {
    <#
    Liest einen einzelnen Wert aus einer Env-Datei, ohne den Prozess-Env zu
    veraendern. Kommentar- und Leerzeilen werden uebersprungen; die letzte
    Zuweisung eines Schluessels gewinnt. Ein leerer Wert gilt als nicht gesetzt.
    #>
    param(
        [string]$Path,
        [string]$Key
    )
    if (-not (Test-Path -LiteralPath $Path)) {
        return $null
    }

    $value = $null
    foreach ($line in (Get-Content -LiteralPath $Path)) {
        if ($line -match '^\s*#' -or $line -match '^\s*$') {
            continue
        }
        $parts = $line -split '=', 2
        if ($parts.Count -eq 2 -and $parts[0].Trim() -eq $Key) {
            $value = $parts[1].Trim()
        }
    }
    if ([string]::IsNullOrWhiteSpace($value)) {
        return $null
    }
    return $value
}

function Import-BackendCredsFromEnvFile {
    param([string]$Path)
    if (-not (Test-Path -LiteralPath $Path)) {
        return
    }

    $allowed = @{
        "ACADEMICAI_BASE_URL"      = $true
        "ACADEMICAI_CLIENT_ID"     = $true
        "ACADEMICAI_CLIENT_SECRET" = $true
    }

    Get-Content -LiteralPath $Path | ForEach-Object {
        if ($_ -match '^\s*#' -or $_ -match '^\s*$') {
            return
        }
        $parts = $_ -split '=', 2
        if ($parts.Count -ne 2) {
            return
        }
        $key = $parts[0].Trim()
        $value = $parts[1].Trim()
        if (-not $allowed.ContainsKey($key)) {
            return
        }
        if (-not [System.Environment]::GetEnvironmentVariable($key, 'Process')) {
            [System.Environment]::SetEnvironmentVariable($key, $value, 'Process')
        }
    }
}

$envFile = Join-Path $PSScriptRoot ".env.localtest"
if (-not (Test-Path -LiteralPath $envFile)) {
    Write-Host ".env.localtest fehlt. Bitte .env.localtest.example kopieren und anpassen."
    exit 1
}

Import-EnvFile -Path $envFile -PreserveExisting @("ACADEMICAI_TEST_PROXY_API_KEY","ACADEMICAI_TEST_PORT")

# Schluessel der Testinstanz, echte Reihenfolge: expliziter Prozess-Testschluessel
# > Testwert aus .env.localtest > geerbter Produktionsschluessel (Fallback, wird
# vom Server fail-closed validiert). Der Testwert wird unbedingt gesetzt, bevor
# start_server.ps1 aufgerufen wird.
$testProxyKey = $env:ACADEMICAI_TEST_PROXY_API_KEY
if (-not $testProxyKey) {
    $testProxyKey = Get-EnvFileValue -Path $envFile -Key "ACADEMICAI_TEST_PROXY_API_KEY"
}
if (-not $testProxyKey) {
    $testProxyKey = Get-EnvFileValue -Path $envFile -Key "ACADEMICAI_PROXY_API_KEY"
}
if ($testProxyKey) {
    $env:ACADEMICAI_PROXY_API_KEY = $testProxyKey
}

$backendMissing = (-not $env:ACADEMICAI_BASE_URL) -or (-not $env:ACADEMICAI_CLIENT_ID) -or (-not $env:ACADEMICAI_CLIENT_SECRET)
if ($backendMissing) {
    Import-BackendCredsFromEnvFile -Path (Join-Path $PSScriptRoot ".env")
}

$testPort = 11436
if ($env:ACADEMICAI_TEST_PORT) {
    $parsedPort = 0
    if (-not ([int]::TryParse($env:ACADEMICAI_TEST_PORT, [ref]$parsedPort)) -or $parsedPort -le 0 -or $parsedPort -ge 65536) {
        [Console]::Error.WriteLine("Ungueltiger ACADEMICAI_TEST_PORT '$($env:ACADEMICAI_TEST_PORT)'. Erwartet wird eine Portnummer 1-65535. Teststart abgebrochen.")
        exit 1
    }
    if ($parsedPort -eq 11435) {
        [Console]::Error.WriteLine("ACADEMICAI_TEST_PORT=11435 ist der Live-Port und fuer Testinstanzen gesperrt. Teststart abgebrochen.")
        exit 1
    }
    $testPort = $parsedPort
}

$testRuntimeDir = Join-Path $PSScriptRoot ".test-runtime"
if (-not (Test-Path -LiteralPath $testRuntimeDir)) {
    New-Item -ItemType Directory -Force -Path $testRuntimeDir | Out-Null
}

# Instanzkonfiguration fuer start_server.ps1: eigener Port, eigene PID-Datei.
$env:ACADEMICAI_PROXY_PORT = "$testPort"
$env:ACADEMICAI_PID_FILE = (Join-Path $testRuntimeDir "server-$testPort.pid")

& (Join-Path $PSScriptRoot "start_server.ps1")
exit $LASTEXITCODE
