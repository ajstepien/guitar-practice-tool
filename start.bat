@echo off
call "%~dp0.venv\Scripts\activate.bat"
echo.
echo Guitar Practice Tool - venv activated.
echo.
python "%~dp0cli.py" --help
echo.
cmd /k
