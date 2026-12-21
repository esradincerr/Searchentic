@echo off
rem Searchentic launcher: double-click to start the app.
rem The first run creates .venv and installs the libraries.
setlocal
title Searchentic
cd /d "%~dp0"
set "VENV_PY=.venv\Scripts\python.exe"

rem Step 1: virtual environment (created on the first run only)
if not exist "%VENV_PY%" goto create_venv
"%VENV_PY%" --version >nul 2>&1
if errorlevel 1 goto broken_venv
goto check_packages

:create_venv
set "BASE_PY="
py -3 -c "import sys; sys.exit(sys.version_info < (3, 11))" >nul 2>&1
if not errorlevel 1 set "BASE_PY=py -3"
if defined BASE_PY goto make_venv
python -c "import sys; sys.exit(sys.version_info < (3, 11))" >nul 2>&1
if not errorlevel 1 set "BASE_PY=python"
if not defined BASE_PY goto no_python

:make_venv
echo [1/3] Sanal ortam olusturuluyor...
%BASE_PY% -m venv .venv
if errorlevel 1 goto failed

rem Step 2: libraries (installed only when missing)
:check_packages
"%VENV_PY%" -c "import sys, importlib.util as u; sys.exit(any(u.find_spec(m) is None for m in ['streamlit','langgraph','langchain_google_genai','langchain_groq','tavily','arxiv','sqlalchemy','plotly','reportlab']))" >nul 2>&1
if not errorlevel 1 goto check_env
echo [2/3] Kutuphaneler kuruluyor, 10-15 dakika surebilir, pencereyi kapatmayin...
"%VENV_PY%" -m pip install -r requirements.txt
if errorlevel 1 goto failed

rem Step 3: settings file
:check_env
if exist ".env" goto run
copy ".env.example" ".env" >nul
echo.
echo .env dosyasi olusturuldu. Gercek arastirma icin API anahtarlarinizi bu dosyaya yazin.
echo Anahtar olmadan Settings sayfasindan "mock" secerek demo modunu kullanabilirsiniz.
echo.

rem Step 4: start the app (the browser opens by itself)
:run
echo [3/3] Searchentic baslatiliyor... Tarayici birazdan acilacak.
echo Durdurmak icin bu pencerede Ctrl+C basin veya pencereyi kapatin.
echo.
"%VENV_PY%" -m streamlit run app.py --server.headless false --server.showEmailPrompt false
if errorlevel 1 goto failed
goto end

:no_python
echo HATA: Python 3.11 veya ustu bulunamadi.
echo https://www.python.org/downloads/ adresinden kurun ve "Add python.exe to PATH" kutusunu isaretleyin.
pause
exit /b 1

:broken_venv
echo HATA: .venv klasoru bu bilgisayarda calismiyor.
echo .venv klasorunu silip bu dosyayi tekrar calistirin.
pause
exit /b 1

:failed
echo.
echo HATA: Islem tamamlanamadi. Yukaridaki mesaji kontrol edin.
echo Kurulumda "No such file or directory" yaziyorsa proje klasorunu kisa bir yola tasiyin, ornek: C:\Searchentic
pause
exit /b 1

:end
endlocal
