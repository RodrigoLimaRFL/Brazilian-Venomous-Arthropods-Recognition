@echo off
rem Inicia o Label Studio (ambiente .venv-ls) servindo as imagens locais do projeto.
rem Os dados do Label Studio (banco, usuários, projetos) ficam em data\label-studio.
cd /d "%~dp0.."
set LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED=true
set LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT=%CD%
set LABEL_STUDIO_BASE_DATA_DIR=%CD%\data\label-studio
if "%PORT%"=="" set PORT=8080
.venv-ls\Scripts\label-studio.exe start --port %PORT% --no-browser
