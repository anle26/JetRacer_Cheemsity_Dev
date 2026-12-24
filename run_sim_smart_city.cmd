@echo off
cd /d "%~dp0"
echo Dang khoi dong JetRacer Smart City Dual-Model Simulator (Lane + YOLO SEE)...
echo Mo trinh duyet tai: http://127.0.0.1:8768
start "" /b cmd /c "timeout /t 2 /nobreak >nul & start http://127.0.0.1:8768"
python 04_SIMULATOR\sim_sc_app.py --port 8768
pause
