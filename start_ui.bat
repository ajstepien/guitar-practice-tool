@echo off
cd /d "%~dp0"
set QT_PLUGIN_PATH=%~dp0.venv\Lib\site-packages\PySide6\plugins
set QTWEBENGINEPROCESS_PATH=%~dp0.venv\Lib\site-packages\PySide6\QtWebEngineProcess.exe
set QTWEBENGINE_RESOURCES_PATH=%~dp0.venv\Lib\site-packages\PySide6\resources
set QTWEBENGINE_LOCALES_PATH=%~dp0.venv\Lib\site-packages\PySide6\translations\qtwebengine_locales
".venv\Scripts\python.exe" -m ui.app %*
