@echo off
REM ---- Build InfaTrackVision (không console) ----
pyinstaller ^
  main.py ^
  --name InfaTrackVision ^
  --noconfirm ^
  --clean ^
  --collect-all pypylon ^
  --collect-all PyQt6 ^
  --icon gui\icon.ico ^
  --add-data "gui;gui" ^
  --noconsole
pause
