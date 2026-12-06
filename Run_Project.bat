@echo off
title Smart Botanical ML Classifier - MET Computer Science
cd /d "%~dp0"

if exist "C:\Users\Hp\AppData\Local\Programs\Python\Python313\pythonw.exe" (
    start "" "C:\Users\Hp\AppData\Local\Programs\Python\Python313\pythonw.exe" "%~dp0ml_gui.py"
) else (
    py -3.13 "%~dp0ml_gui.py"
)
exit
