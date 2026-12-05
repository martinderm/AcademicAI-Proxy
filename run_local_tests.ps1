param(
    [ValidateSet('offline', 'e2e', 'all')]
    [string]$Mode = 'offline'
)

# Die Env-Helfer werden ausschliesslich im E2E-Zweig aufgerufen. Der Offline-Lauf
# braucht weder .env noch .env.localtest und keine Backend-Zugangsdaten.
function Import-EnvFile {
    param([string]$Path)
    if (-not (Test-Path $Path)) {
        return
    }

    Get-Content $Path | ForEach-Object {
        if ($_ -match '^\s*#' -or $_ -match '^\s*$') {
            return
        }
        $parts = $_ -split '=', 2
        if ($parts.Count -eq 2) {
            [System.Environment]::SetEnvironmentVariable($parts[0].Trim(), $parts[1].Trim(), 'Process')
        }
    }
}

function Import-BackendCredsFromEnvFile {
    param([string]$Path)
    if (-not (Test-Path $Path)) {
        return
    }

    $allowed = @{
        "ACADEMICAI_BASE_URL" = $true
        "ACADEMICAI_CLIENT_ID" = $true
        "ACADEMICAI_CLIENT_SECRET" = $true
    }

    Get-Content $Path | ForEach-Object {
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

$python = "$PSScriptRoot\.venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    $python = "py"
}

if ($Mode -in @('offline', 'all')) {
    Write-Host "Offline-Suite: pytest -m 'not e2e' (ohne Backend-Zugangsdaten, ohne Serverstart)."
    & $python -m pytest -q -m "not e2e"
    if ($LASTEXITCODE -ne 0) {
        exit $LASTEXITCODE
    }
}

if ($Mode -in @('e2e', 'all')) {
    # Backend-Zugangsdaten nur hier: Prozess-Env gewinnt, dann .env.localtest, dann .env.
    $envFile = "$PSScriptRoot\.env.localtest"
    Import-EnvFile -Path $envFile

    $backendMissing = (-not $env:ACADEMICAI_BASE_URL) -or (-not $env:ACADEMICAI_CLIENT_ID) -or (-not $env:ACADEMICAI_CLIENT_SECRET)
    if ($backendMissing) {
        Import-BackendCredsFromEnvFile -Path "$PSScriptRoot\.env"
    }

    if (-not $env:ACADEMICAI_BASE_URL -or -not $env:ACADEMICAI_CLIENT_ID -or -not $env:ACADEMICAI_CLIENT_SECRET) {
        Write-Host "E2E-Modus braucht ACADEMICAI_BASE_URL, ACADEMICAI_CLIENT_ID und ACADEMICAI_CLIENT_SECRET in der Umgebung, .env.localtest oder .env."
        exit 1
    }

    $testPort = 11436
    if ($env:ACADEMICAI_TEST_PORT) {
        $parsedPort = 0
        if (-not ([int]::TryParse($env:ACADEMICAI_TEST_PORT, [ref]$parsedPort)) -or $parsedPort -le 0 -or $parsedPort -ge 65536) {
            [Console]::Error.WriteLine("Ungueltiger ACADEMICAI_TEST_PORT. Erwartet wird eine Portnummer 1-65535. E2E-Lauf abgebrochen.")
            exit 1
        }
        if ($parsedPort -eq 11435) {
            [Console]::Error.WriteLine("ACADEMICAI_TEST_PORT=11435 ist der Live-Port und fuer Testinstanzen gesperrt. E2E-Lauf abgebrochen.")
            exit 1
        }
        $testPort = $parsedPort
    }

    # Ein bereits gesetzter Basispfad darf die Testsuite nicht auf einen anderen Port
    # umlenken als die Instanz, die dieser Lauf selbst startet: eine abweichende
    # Vorbelegung bricht ab (fail-closed), statt still umgebogen zu werden. Der Wert
    # stammt aus dem Prozess-Env oder aus .env.localtest; der Live-Port 11435 und ein
    # nicht parsebarer Wert sind immer ein Widerspruch.
    $existingBase = $env:ACADEMICAI_TEST_BASE_URL
    $existingBasePort = -1
    $existingBaseValid = $false
    $existingBaseUri = $null
    if ($existingBase -and [System.Uri]::TryCreate($existingBase, [System.UriKind]::Absolute, [ref]$existingBaseUri)) {
        $existingBaseValid = $true
        $existingBasePort = $existingBaseUri.Port
    }
    $baseConflict = $false
    if ($existingBase -and (-not $existingBaseValid -or $existingBasePort -eq 11435 -or $existingBasePort -ne $testPort)) {
        $baseConflict = $true
    }
    if ($baseConflict) {
        [Console]::Error.WriteLine("ACADEMICAI_TEST_BASE_URL=$existingBase widerspricht ACADEMICAI_TEST_PORT=$testPort (erwartet: http://127.0.0.1:$testPort; Port 11435 ist als Live-Port gesperrt). E2E-Lauf abgebrochen.")
        exit 1
    }

    # Die Testbasis folgt immer dem aufgeloesten Instanz-Port: der Wert wird
    # unbedingt ueberschrieben, damit tests/_local_env.BASE und die gestartete
    # Instanz garantiert denselben Port nutzen.
    $env:ACADEMICAI_TEST_BASE_URL = "http://127.0.0.1:$testPort"

    $env:ACADEMICAI_TEST_PORT = "$testPort"
    & "$PSScriptRoot\start_test_server.ps1"
    if ($LASTEXITCODE -ne 0) {
        exit $LASTEXITCODE
    }

    try {
        & $python -m pytest -q -m e2e
        $testExitCode = $LASTEXITCODE
    }
    finally {
        # Nur die eigene Instanz beenden: eigener Port, eigene PID-Datei.
        $env:ACADEMICAI_PROXY_PORT = "$testPort"
        $env:ACADEMICAI_PID_FILE = "$PSScriptRoot\.test-runtime\server-$testPort.pid"
        & "$PSScriptRoot\stop_server.ps1" | Out-Null
    }

    exit $testExitCode
}
