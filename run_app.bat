@echo off
rem SPDX-FileCopyrightText: 2026 Jatin Yadav
rem SPDX-License-Identifier: AGPL-3.0-only
setlocal DisableDelayedExpansion
pushd "%~dp0" || exit /b 1
if not exist ".venv\Scripts\python.exe" (
    echo Project Python is missing. Follow the Windows installation steps in README.md.
    popd
    pause
    exit /b 1
)
for %%F in ("models\license_plate_detector.pt" "models\easyocr\model\craft_mlt_25k.pth" "models\easyocr\model\english_g2.pth") do (
    if not exist "%%~F" (
        echo Missing %%~F. Run .venv\Scripts\python.exe setup_models.py first.
        popd
        pause
        exit /b 1
    )
)

rem Use Streamlit's browser launch and keep the server in this console for Ctrl+C.
if not defined STREAMLIT_SERVER_HEADLESS set "STREAMLIT_SERVER_HEADLESS=false"
".venv\Scripts\python.exe" -m streamlit run app.py --server.address=127.0.0.1 "--server.headless=%STREAMLIT_SERVER_HEADLESS%"
set "ANPR_EXIT=%ERRORLEVEL%"
popd
if not "%ANPR_EXIT%"=="0" pause
exit /b %ANPR_EXIT%
