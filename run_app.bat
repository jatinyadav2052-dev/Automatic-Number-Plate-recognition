@echo off
setlocal
set "ANPR_PYTHON=%~dp0.venv\Scripts\python.exe"
if not exist "%ANPR_PYTHON%" (
    echo Could not find the project's Python interpreter at "%ANPR_PYTHON%".
    pause
    exit /b 1
)
pushd "%~dp0" || exit /b 1
set "NO_COLOR=1"

rem Port 0 lets Windows reserve an available port. Streamlit prints the actual URL.
rem Keep the server in this console so Ctrl+C stops it.
powershell.exe -NoLogo -NoProfile -Command ^
    "$url = $null;" ^
    "& $env:ANPR_PYTHON -u -m streamlit run app.py --server.address=127.0.0.1 --server.headless=true --server.port=0 --logger.hideWelcomeMessage=false | ForEach-Object {" ^
    "    Write-Host $_;" ^
    "    if (-not $url -and $_ -match 'URL:\s+(http://127\.0\.0\.1:[0-9]+(?:/\S*)?)') {" ^
    "        $url = $Matches[1];" ^
    "        $health = $url.TrimEnd('/') + '/_stcore/health';" ^
    "        $deadline = (Get-Date).AddSeconds(30);" ^
    "        do {" ^
    "            $ready = $false;" ^
    "            try {" ^
    "                $response = Invoke-WebRequest -Uri $health -UseBasicParsing -TimeoutSec 2 -ErrorAction Stop;" ^
    "                $ready = $response.StatusCode -eq 200 -and $response.Content.Trim() -eq 'ok';" ^
    "            } catch {}" ^
    "            if (-not $ready) { Start-Sleep -Milliseconds 300 }" ^
    "        } until ($ready -or (Get-Date) -ge $deadline);" ^
    "        if ($ready) {" ^
    "            try { Start-Process -FilePath $url -ErrorAction Stop }" ^
    "            catch { Write-Warning ('Open this URL in your browser: ' + $url) }" ^
    "        } else { Write-Warning ('Startup check timed out. Try this URL once the server is ready: ' + $url) }" ^
    "    }" ^
    "}; exit $LASTEXITCODE"
set "ANPR_EXIT=%ERRORLEVEL%"
popd
if not "%ANPR_EXIT%"=="0" pause
exit /b %ANPR_EXIT%
