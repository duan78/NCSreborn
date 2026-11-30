@echo off
rem NCSreborn : ouvre une console avec l'environnement de travail active (apres setup.cmd), dans le depot.
rem Sans la cle ni Docker, ajouter avant :  set NCS1_MOCK=1   (onnxruntime joue la cle).
cd /d "%~dp0"
if not exist ".venv\Scripts\activate.bat" echo Lancez setup.cmd d'abord.& pause& exit /b 1
call ".venv\Scripts\activate.bat"
cmd /k
