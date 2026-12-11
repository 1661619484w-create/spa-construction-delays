@echo off
chcp 65001 >nul
cd /d "%~dp0"
title СПА - запуск приложения

if exist ".venv\Scripts\python.exe" goto run

echo.
echo === Первый запуск: создаю окружение и ставлю библиотеки. Это 5-15 минут, нужен интернет ===
set "PY=py -3.12"
%PY% -c "import sys" >nul 2>&1
if errorlevel 1 set "PY=py -3.13"
%PY% -c "import sys" >nul 2>&1
if errorlevel 1 set "PY=python"
%PY% -c "import sys; sys.exit(0 if sys.version_info[:2] in ((3,12),(3,13)) else 1)" >nul 2>&1
if errorlevel 1 goto nopython

%PY% -m venv .venv
if errorlevel 1 goto fail
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto fail

:run
echo.
echo === Запускаю приложение. Браузер откроется сам, адрес: http://localhost:8501 ===
echo === Чтобы остановить: закройте это окно ===
".venv\Scripts\python.exe" -m streamlit run app.py
pause
exit /b 0

:nopython
echo.
echo Не найден Python 3.12 или 3.13. Установите его по инструкции docs\HOW_TO_RUN.md, шаг 1.
pause
exit /b 1

:fail
echo.
echo Ошибка установки. Удалите папку .venv и запустите файл ещё раз. Подробности: docs\HOW_TO_RUN.md
pause
exit /b 1
