@echo off
rem NCSreborn : installe l'environnement de travail a partir de rien, une seule fois.
rem Prerequis : Python 3.12 lance par "py -3.12" (3.10 ou plus convient), Docker Desktop lance, la cle branchee.
rem Chaque etape est sautee si son resultat existe deja : le script peut etre relance.
setlocal
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" goto paquets
echo [1/4] creation de l'environnement virtuel Python
py -3.12 -m venv .venv || exit /b 1

:paquets
call ".venv\Scripts\activate.bat"
echo [2/4] installation du paquet ncs1 : numpy, onnx, onnxruntime, opencv
python -m pip install -q --upgrade pip
python -m pip install -q -e ".[convert,demo]" || exit /b 1

echo [3/4] image Docker du moteur (0,5 Go a telecharger une fois)
docker info >nul 2>nul
if errorlevel 1 (
    echo    Docker Desktop ne repond pas : le lancer, puis taper "python -m ncs1 build".
) else (
    python -m ncs1 build || exit /b 1
)

echo [4/4] etat de la cle, puis autotest
python -m ncs1 status
python -m ncs1 selftest
if errorlevel 1 (
    echo    Sans la cle, ou sans Docker : le meme autotest sur la cle simulee ^(onnxruntime joue la cle^).
    set NCS1_MOCK=1
    python -m ncs1 selftest --device MOCK
)

echo.
echo Termine. Ouvrir une console avec env.cmd, puis taper les commandes du README.
exit /b 0
