@echo off
chcp 65001 >nul
title Diem Danh AI - Link Online Public
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" run_online.py
) else (
    python run_online.py
)
pause
