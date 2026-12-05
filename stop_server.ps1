# AcademicAI Proxy Server - Stop Script
# Stoppt ausschliesslich die in der konfigurierten PID-Datei registrierte Instanz.
#
# Instanzbindung:
#   ACADEMICAI_PID_FILE  PID-Datei der Instanz (Default: server.pid im Repo-Wurzelverzeichnis)
#   ACADEMICAI_PROXY_PORT  Port der Instanz (Default: 11435); ungueltige Werte brechen ab
#
# Sicherheitsregel: beendet wird nur eine lebende PID aus der eigenen PID-Datei, deren
# Kommandozeile auf server.py dieses Repositorys zeigt UND die den Listener auf dem
# Instanz-Port besitzt. Eine unaufloesbare Kommandozeile oder ein server.py einer anderen
# Instanz gilt nie als unsere Instanz. Ein fremder Listener auf dem konfigurierten Port
# wird nie beendet; die PID-Datei wird nur entfernt, wenn sie noch die gestoppte PID nennt.

$repoRoot = $PSScriptRoot

function Resolve-InstancePath {
    param(
        [string]$Path,
        [string]$Base
    )
    if (-not $Path) {
        return $null
    }
    if ([System.IO.Path]::IsPathRooted($Path)) {
        return $Path
    }
    return (Join-Path $Base $Path)
}

function Get-ProcessIdentity {
    param([int]$ProcessId)
    $cim = Get-CimInstance Win32_Process -Filter "ProcessId = $ProcessId" -ErrorAction SilentlyContinue
    if (-not $cim) {
        return $null
    }
    return [pscustomobject]@{
        ProcessId   = [int]$cim.ProcessId
        Name        = $cim.Name
        CommandLine = $cim.CommandLine
    }
}

function Get-ListenerOwners {
    param([int]$Port)
    $owners = @()
    $connections = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
    foreach ($conn in $connections) {
        $owner = [int]$conn.OwningProcess
        if ($owner -gt 0 -and $owners -notcontains $owner) {
            $owners += $owner
        }
    }
    return $owners
}

function Test-IsRepositoryServerProcess {
    param(
        $Identity,
        [string]$RepoRoot
    )
    if (-not $Identity) {
        return $false
    }
    # Eine unaufloesbare Kommandozeile ist kein Nachweis fuer unsere Instanz.
    if (-not $Identity.CommandLine) {
        return $false
    }
    if ($Identity.Name -notmatch '^(?i)py') {
        return $false
    }
    $expected = Join-Path $RepoRoot "server.py"
    $normalized = $Identity.CommandLine.Replace('/', '\').Trim()
    # Anker: Pfadgrenze vor dem Treffer (Start oder Trenner) und Grenze danach
    # (Trenner oder Ende), damit server.py.bak nicht als server.py gilt.
    $separator = '(?:^|[\s"''(])'
    $endBoundary = '(?=$|[\s"'')])'
    $pattern = $separator + [regex]::Escape($expected) + $endBoundary
    return [bool]([regex]::IsMatch($normalized, $pattern, [System.Text.RegularExpressions.RegexOptions]::IgnoreCase))
}

function Test-IsInstanceServerProcess {
    param(
        $Identity,
        [string]$RepoRoot,
        [int]$Port
    )
    if (-not (Test-IsRepositoryServerProcess -Identity $Identity -RepoRoot $RepoRoot)) {
        return $false
    }
    $owners = Get-ListenerOwners -Port $Port
    if ($owners -notcontains $Identity.ProcessId) {
        return $false
    }
    return $true
}

$port = 11435
if ($env:ACADEMICAI_PROXY_PORT) {
    $parsedPort = 0
    if ([int]::TryParse($env:ACADEMICAI_PROXY_PORT, [ref]$parsedPort) -and $parsedPort -gt 0 -and $parsedPort -lt 65536) {
        $port = $parsedPort
    }
    else {
        [Console]::Error.WriteLine("Ungueltiger ACADEMICAI_PROXY_PORT '$($env:ACADEMICAI_PROXY_PORT)'. Erwartet wird eine Portnummer 1-65535. Stop abgebrochen.")
        exit 1
    }
}

$pidFile = Resolve-InstancePath -Path $env:ACADEMICAI_PID_FILE -Base $repoRoot
if (-not $pidFile) {
    $pidFile = Join-Path $repoRoot "server.pid"
}

if (-not (Test-Path -LiteralPath $pidFile)) {
    Write-Host "Keine PID-Datei unter $pidFile gefunden. Es wird kein Prozess beendet (Port $port bleibt unangetastet)."
    exit 0
}

$rawPid = ""
$firstLine = Get-Content -LiteralPath $pidFile -ErrorAction SilentlyContinue | Select-Object -First 1
if ($null -ne $firstLine) {
    $rawPid = $firstLine.Trim()
}

if ($rawPid -notmatch '^\d+$') {
    Write-Host "PID-Datei $pidFile enthaelt keine gueltige PID ('$rawPid'). Es wird kein Prozess beendet."
    exit 0
}

$targetPid = [int]$rawPid
$identity = Get-ProcessIdentity -ProcessId $targetPid

if (-not $identity) {
    Write-Host "PID $targetPid aus $pidFile laeuft nicht mehr. Es wird kein Prozess beendet und die PID-Datei bleibt unveraendert."
    exit 0
}

if (-not (Test-IsInstanceServerProcess -Identity $identity -RepoRoot $repoRoot -Port $port)) {
    if (-not $identity.CommandLine) {
        Write-Host "PID $targetPid aus $pidFile hat keine aufloesbare Kommandozeile; sie ist nicht als unsere Instanz belegbar. Es wird kein Prozess beendet und die PID-Datei bleibt unveraendert."
    }
    elseif (-not (Test-IsRepositoryServerProcess -Identity $identity -RepoRoot $repoRoot)) {
        Write-Host "PID $targetPid aus $pidFile gehoert zu keinem server.py dieses Repositorys (Prozess: $($identity.Name), Port $port). Es wird kein Prozess beendet und die PID-Datei bleibt unveraendert."
    }
    else {
        Write-Host "PID $targetPid aus $pidFile ist ein server.py dieses Repositorys, besitzt aber nicht den Listener auf Port $port (andere Instanz). Es wird kein Prozess beendet und die PID-Datei bleibt unveraendert."
    }
    exit 0
}

Stop-Process -Id $targetPid -Force -ErrorAction SilentlyContinue

# Kurz auf das Prozessende warten, bevor die PID-Datei entfernt wird.
$remaining = $identity
for ($i = 0; $i -lt 30; $i++) {
    $remaining = Get-ProcessIdentity -ProcessId $targetPid
    if (-not $remaining) {
        break
    }
    Start-Sleep -Milliseconds 100
}

if ($remaining) {
    Write-Host "AcademicAI Proxy (PID: $targetPid) konnte nicht beendet werden. Die PID-Datei $pidFile bleibt erhalten."
    exit 1
}

# Die PID-Datei nur entfernen, wenn sie noch die gestoppte PID nennt: eine
# zwischenzeitlich ersetzte Datei gehoert einer anderen Instanz.
$currentRaw = ""
$currentLine = Get-Content -LiteralPath $pidFile -ErrorAction SilentlyContinue | Select-Object -First 1
if ($null -ne $currentLine) {
    $currentRaw = $currentLine.Trim()
}
if ($currentRaw -match '^\d+$' -and [int]$currentRaw -eq $targetPid) {
    Remove-Item -LiteralPath $pidFile -Force -ErrorAction SilentlyContinue
    Write-Host "AcademicAI Proxy gestoppt (PID: $targetPid, Port $port, PID-Datei: $pidFile entfernt)."
}
else {
    Write-Host "AcademicAI Proxy gestoppt (PID: $targetPid, Port $port). Die PID-Datei $pidFile nennt inzwischen eine andere PID und bleibt erhalten."
}
exit 0
