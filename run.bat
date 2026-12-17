@echo off
REM Convenience launcher for Windows.
REM
REM   run             -> interactive chat
REM   run ask "..."   -> one question
REM   run wells       -> list the wells
REM   run tools       -> list the tools
REM   run test        -> run the test suite
REM
REM Calls the environment's python directly rather than going through
REM `conda activate`. Several conda installations can coexist on one machine
REM (Anaconda in C:\ProgramData, mambaforge in D:\Users), and `conda activate
REM petroagent` only works from the one that owns the environment. Calling the
REM interpreter by path sidesteps that entirely.

setlocal

REM Look for the environment in the usual places, newest first.
set "PYEXE="
for %%P in (
  "D:\Users\asade\mambaforge\envs\petroagent\python.exe"
  "%USERPROFILE%\mambaforge\envs\petroagent\python.exe"
  "%USERPROFILE%\miniforge3\envs\petroagent\python.exe"
  "%USERPROFILE%\.conda\envs\petroagent\python.exe"
  "C:\ProgramData\anaconda3\envs\petroagent\python.exe"
) do if exist %%P set "PYEXE=%%~P"

if "%PYEXE%"=="" (
  echo Could not find the petroagent environment.
  echo Create it with:  conda env create -f environment.yml
  echo Or set PYEXE by hand at the top of this file.
  exit /b 1
)

cd /d "%~dp0"

if "%1"=="test" (
  "%PYEXE%" -m pytest -q
  exit /b %ERRORLEVEL%
)

if "%1"=="" (
  "%PYEXE%" -m petroagent.cli chat
  exit /b %ERRORLEVEL%
)

"%PYEXE%" -m petroagent.cli %*
exit /b %ERRORLEVEL%
