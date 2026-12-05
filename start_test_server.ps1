# AcademicAI Proxy - lokaler Teststart mit isolierten Defaults.
#
# Jede Testinstanz bekommt einen eigenen Port und eine eigene PID-Datei:
#   ACADEMICAI_TEST_PORT  Port der Testinstanz (Default: 11436); ungueltige Werte und
#                         der Live-Port 11435 brechen ab
#   PID-Datei             .test-runtime/server-<port>.pid
#
# Die Live-PID-Datei server.pid im Repo-Wurzelverzeichnis wird nie gelesen oder
# geschrieben. Der Proxy-Schluessel der Testinstanz ist immer der Testwert:
# ACADEMICAI_TEST_PROXY_API_KEY, sonst der Wert aus .env.localtest. Ein im
# Prozess-Env geerbter Produktionsschluessel ACADEMICAI_PROXY_API_KEY gewinnt
# dadurch nie. Ist kein Testschluessel aufloesbar, bleibt der geerbte Wert
# unveraendert; der Server validiert dann fail-closed.

function Import-EnvFile {
    param([string]$Path)
    if (-not (Test-Path -LiteralPath $Path)) {
        return
    }

    Get-Content -LiteralPath $Path | ForEach-Object {
        if ($_ -match '^\s*#' -or $_ -match '^\s*$') {
            return
        }
        $parts = $_ -split '=', 2
        if ($parts.Count -eq 2) {
            [System.Environment]::SetEnvironmentVariable($parts[0].Trim(), $parts[1].Trim(), 'Process')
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

Import-EnvFile -Path $envFile

# Schluessel der Testinstanz: ACADEMICAI_TEST_PROXY_API_KEY gewinnt, sonst der
# Wert aus .env.localtest. Der Schluessel wird unbedingt auf diesen Testwert
# gesetzt, damit ein geerbter Produktionsschluessel nicht gewinnt.
$testProxyKey = $env:ACADEMICAI_TEST_PROXY_API_KEY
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
