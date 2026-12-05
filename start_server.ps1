# AcademicAI Proxy Server - Start Script
# Startet eine Proxy-Instanz und bereinigt stale PID-Dateien.
#
# Instanzbindung:
#   ACADEMICAI_PROXY_PORT  Port der Instanz (Default: 11435); ungueltige Werte brechen ab
#   ACADEMICAI_PID_FILE    PID-Datei der Instanz (Default: server.pid im Repo-Wurzelverzeichnis)
#
# "Laeuft bereits" gilt nur, wenn die PID der eigenen PID-Datei lebt, zu einem server.py
# dieses Repositorys gehoert UND den Listener auf dem Instanz-Port besitzt. Eine
# unaufloesbare Kommandozeile, eine fremde Instanz oder eine stale PID-Datei wird ersetzt
# und blockiert den Start nie. Ohne echten Listener auf dem Port meldet der Start einen
# Fehler und beendet den gesamten Startversuch samt Kindprozessen; die von der Lifespan
# bereits geschriebene PID-Datei bleibt als stale zurueck und wird beim naechsten Start
# ersetzt.

$repoRoot = $PSScriptRoot
$serverScript = Join-Path $repoRoot "server.py"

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

function Get-DescendantProcessIds {
    <#
    Liefert alle Nachfahren-PIDs eines Prozesses (rekursiv ueber ParentProcessId).
    Wird beim Abbau eines Startversuchs genutzt, damit ein python-Kind auch dann
    beendet wird, wenn taskkill /T den Baum nicht mehr vollstaendig kennt.
    #>
    param([int]$RootProcessId)
    $descendants = @()
    if (-not $RootProcessId -or $RootProcessId -le 0) {
        return $descendants
    }
    $pending = @($RootProcessId)
    while ($pending.Count -gt 0) {
        $current = $pending[0]
        if ($pending.Count -gt 1) {
            $pending = $pending[1..($pending.Count - 1)]
        }
        else {
            $pending = @()
        }
        $children = Get-CimInstance Win32_Process -Filter "ParentProcessId = $current" -ErrorAction SilentlyContinue
        foreach ($child in $children) {
            $childPid = [int]$child.ProcessId
            if ($childPid -le 0 -or $descendants -contains $childPid) {
                continue
            }
            $descendants += $childPid
            $pending += $childPid
        }
    }
    return $descendants
}

function Stop-StartAttemptProcessTree {
    <#
    Beendet den gesamten Prozessbaum eines fehlgeschlagenen Startversuchs.
    Der WMI-Start legt einen powershell-Wrapper an, der python startet; ein
    Stop-Process auf nur den Wrapper liesse das python-Kind weiterlaufen und
    spaeter den Port binden. taskkill /T beendet Wrapper und Kinder; ein bereits
    aufgeloester Listen-Owner-PID (python-Kind) wird zusaetzlich direkt beendet.
    #>
    param(
        [int]$RootProcessId,
        [int[]]$ChildProcessId = @()
    )
    $taskkill = Join-Path $env:SystemRoot "System32\taskkill.exe"
    $hasTaskkill = Test-Path -LiteralPath $taskkill
    $targets = @()
    if ($RootProcessId -and $RootProcessId -gt 0) {
        $targets += [int]$RootProcessId
    }
    foreach ($childPid in $ChildProcessId) {
        if (-not $childPid -or $childPid -le 0) {
            continue
        }
        if ($targets -contains [int]$childPid) {
            continue
        }
        $targets += [int]$childPid
    }
    foreach ($target in $targets) {
        if ($hasTaskkill) {
            # Start-Process -Wait statt einer Pipeline: der Aufruf kehrt erst
            # zurueck, wenn taskkill fertig ist. /T erfasst den ganzen Baum.
            try {
                Start-Process -FilePath $taskkill -ArgumentList @('/PID', "$target", '/T', '/F') -NoNewWindow -Wait -ErrorAction Stop | Out-Null
            }
            catch {
                # taskkill nicht startbar; der Fallback unten greift.
            }
        }
        # Fallback, falls taskkill fehlt oder den Prozess bereits nicht mehr kennt.
        Stop-Process -Id $target -Force -ErrorAction SilentlyContinue
    }
}


$port = 11435
if ($env:ACADEMICAI_PROXY_PORT) {
    $parsedPort = 0
    if ([int]::TryParse($env:ACADEMICAI_PROXY_PORT, [ref]$parsedPort) -and $parsedPort -gt 0 -and $parsedPort -lt 65536) {
        $port = $parsedPort
    }
    else {
        [Console]::Error.WriteLine("Ungueltiger ACADEMICAI_PROXY_PORT '$($env:ACADEMICAI_PROXY_PORT)'. Erwartet wird eine Portnummer 1-65535. Start abgebrochen.")
        exit 1
    }
}

$pidFile = Resolve-InstancePath -Path $env:ACADEMICAI_PID_FILE -Base $repoRoot
if (-not $pidFile) {
    $pidFile = Join-Path $repoRoot "server.pid"
}

# Das Kind schreibt seine Konsole in eine Weiterleitung. Bei einer eigenen PID-Datei
# bekommt die Instanz eine eigene Konsolenlog-Datei daneben, damit parallele Instanzen
# sich nicht gegenseitig die Datei sperren; der Live-Default bleibt console.log.
if ($env:ACADEMICAI_PID_FILE) {
    $pidFileDir = Split-Path -Parent $pidFile
    $pidFileBase = [System.IO.Path]::GetFileNameWithoutExtension($pidFile)
    $consoleLog = Join-Path $pidFileDir "$pidFileBase.console.log"
}
else {
    $consoleLog = Join-Path $repoRoot "console.log"
}
$consoleLogDir = Split-Path -Parent $consoleLog
if ($consoleLogDir -and -not (Test-Path -LiteralPath $consoleLogDir)) {
    New-Item -ItemType Directory -Force -Path $consoleLogDir | Out-Null
}

if (Test-Path -LiteralPath $pidFile) {
    $rawPid = ""
    $firstLine = Get-Content -LiteralPath $pidFile -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($null -ne $firstLine) {
        $rawPid = $firstLine.Trim()
    }

    if ($rawPid -match '^\d+$') {
        $existingPid = [int]$rawPid
        $identity = Get-ProcessIdentity -ProcessId $existingPid
        $resolvable = [bool]($identity -and $identity.CommandLine)
        if (Test-IsInstanceServerProcess -Identity $identity -RepoRoot $repoRoot -Port $port) {
            Write-Host "AcademicAI Proxy laeuft bereits (PID: $existingPid, Port $port, PID-Datei: $pidFile)"
            exit 0
        }
        if (-not $identity) {
            Write-Host "Stale PID-Datei $pidFile (PID: $existingPid laeuft nicht); sie wird ersetzt."
        }
        elseif (-not $resolvable) {
            Write-Host "PID-Datei $pidFile nennt PID $existingPid ohne aufloesbare Kommandozeile; der Prozess ist nicht als unsere Instanz belegbar. Die PID-Datei wird ersetzt."
        }
        elseif (-not (Test-IsRepositoryServerProcess -Identity $identity -RepoRoot $repoRoot)) {
            Write-Host "PID-Datei $pidFile gehoert zu keinem server.py dieses Repositorys (PID: $existingPid, Prozess: $($identity.Name)); sie wird ersetzt."
        }
        else {
            Write-Host "PID $existingPid aus $pidFile ist ein server.py dieses Repositorys, besitzt aber nicht den Listener auf Port $port (andere Instanz); die PID-Datei wird ersetzt."
        }
    }
    elseif ($rawPid) {
        Write-Host "PID-Datei $pidFile enthaelt keine gueltige PID ('$rawPid'); sie wird ersetzt."
    }
    else {
        Write-Host "Leere PID-Datei $pidFile wird ersetzt."
    }
    Remove-Item -LiteralPath $pidFile -Force -ErrorAction SilentlyContinue
}

$pidDir = Split-Path -Parent $pidFile
if ($pidDir -and -not (Test-Path -LiteralPath $pidDir)) {
    New-Item -ItemType Directory -Force -Path $pidDir | Out-Null
}

$inUse = Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue
if ($inUse) {
    Write-Host "Port $port ist bereits belegt. Start abgebrochen."
    exit 1
}

$pythonExe = Join-Path $repoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $pythonExe)) {
    $pythonExe = "py"
}

# Der Kindprozess erbt die Instanzkonfiguration explizit, damit Port und PID-Datei
# unabhaengig von Defaults und Arbeitsverzeichnis dieselben bleiben.
$env:ACADEMICAI_PROXY_PORT = "$port"
$env:ACADEMICAI_PID_FILE = $pidFile

Write-Host "Starte AcademicAI Proxy auf Port $port (PID-Datei: $pidFile)..."
$envPrefix = ""
Get-ChildItem env: | Where-Object { $_.Name -like 'ACADEMICAI_*' -or $_.Name -eq 'TENANT_ID' } | ForEach-Object {
    $val = $_.Value -replace "'", "''"
    $envPrefix += "`$env:$($_.Name) = '$val'; "
}
$cmd = "powershell.exe -NoProfile -Command `"$envPrefix & '$pythonExe' -u '$serverScript' > '$consoleLog' 2>&1`""
$startup = [wmiclass]"Win32_ProcessStartup"
$startupInfo = $startup.CreateInstance()
$startupInfo.ShowWindow = 0
$process = [wmiclass]"Win32_Process"
$result = $process.Create($cmd, $repoRoot, $startupInfo)

if ($result.ReturnValue -eq 0) {
    # Wait up to 15 seconds for the port to be served by a server.py of this
    # repository, then record that process. This script only writes its own PID
    # file after that proof; without a listener the start fails closed. The
    # instance lifespan writes its PID file before the socket bind, so a failed
    # start can leave a stale file behind (see docs/system-map/effects.md).
    $realPid = $null
    for ($i = 0; $i -lt 30; $i++) {
        Start-Sleep -Milliseconds 500
        $owners = Get-ListenerOwners -Port $port
        if (-not $owners) {
            continue
        }
        foreach ($owner in $owners) {
            $ownerIdentity = Get-ProcessIdentity -ProcessId $owner
            if (Test-IsRepositoryServerProcess -Identity $ownerIdentity -RepoRoot $repoRoot) {
                $realPid = $owner
                break
            }
        }
        if ($realPid) {
            break
        }
        # Port belegt, aber nicht von unserer Instanz: nicht als Erfolg werten.
        Write-Host "Port $port wird von PID $($owners -join ', ') belegt, die kein server.py dieses Repositorys ist. Start abgebrochen."
        $attemptTree = Get-DescendantProcessIds -RootProcessId $result.ProcessId
        Stop-StartAttemptProcessTree -RootProcessId $result.ProcessId -ChildProcessId $attemptTree
        exit 1
    }
    if (-not $realPid) {
        Write-Host "AcademicAI Proxy konnte Port $port nicht binden: kein server.py-Prozess dieses Repositorys besitzt den Listener. Der Startversuch wird samt Kindprozessen beendet."
        # Wichtig: die Lifespan schreibt die PID-Datei vor dem Bind; ein spaeter
        # bindendes python-Kind wuerde eine Datei ohne Listener hinterlassen.
        $attemptTree = Get-DescendantProcessIds -RootProcessId $result.ProcessId
        Stop-StartAttemptProcessTree -RootProcessId $result.ProcessId -ChildProcessId $attemptTree
        exit 1
    }
    $realPid | Out-File -LiteralPath $pidFile -Encoding UTF8
    Write-Host "AcademicAI Proxy gestartet (PID: $realPid, Port $port, PID-Datei: $pidFile)"
    exit 0
} else {
    Write-Error "Fehler beim Starten des AcademicAI Proxy (WMI ReturnValue: $($result.ReturnValue))"
    exit 1
}
