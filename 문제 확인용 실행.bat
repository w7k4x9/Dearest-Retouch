@echo off
chcp 65001 >nul
cd /d "%~dp0프로그램"
echo 창이 안 뜨거나 이상할 때 이걸로 실행하면 아래에 오류 내용이 보여요. 캡처해서 보내주세요.
".venv\Scripts\python.exe" app.py
pause
