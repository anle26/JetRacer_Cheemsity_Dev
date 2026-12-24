@echo off
cd /d "%~dp0\.."
echo Dang mo 2D LiDAR Simulator & Real Replay (http://127.0.0.1:8769) ...
start "" http://127.0.0.1:8769
python 02_SENSE\sim\sim_sense_app.py --port 8769
pause
