@echo off
REM AI Model Serving - Demo Runner for Windows

setlocal enabledelayedexpansion

echo.
echo ============================================================================
echo   AI Model Serving API - Demo 실행
echo ============================================================================
echo.
echo 모드 선택:
echo   1) Demo 프로그램만 실행 (unit test)
echo   2) 서버 실행 (백그라운드)
echo   3) 서버 실행 후 REST API 테스트
echo   4) 종료
echo.

set /p choice="선택하세요 (1-4): "

if "%choice%"=="1" (
    echo.
    echo 📊 Demo 프로그램 실행 중...
    echo.
    call .venv\Scripts\python.exe demo.py
    goto end
)

if "%choice%"=="2" (
    echo.
    echo 🚀 서버 시작 중...
    echo    URL: http://127.0.0.1:8000
    echo    API 문서: http://127.0.0.1:8000/docs
    echo.
    call .venv\Scripts\python.exe run.py
    goto end
)

if "%choice%"=="3" (
    echo.
    echo 🚀 서버를 백그라운드에서 시작 중...
    
    REM 포트 8000이 사용 중인지 확인
    netstat -ano | findstr :8000 >nul
    if errorlevel 1 (
        echo 🔄 서버 시작...
        start "AI Model Serving API" cmd /k ".venv\Scripts\python.exe run.py"
        timeout /t 3 /nobreak
    ) else (
        echo ✓ 서버가 이미 실행 중입니다.
    )
    
    echo.
    echo 🧪 REST API 테스트 시작...
    echo.
    call .venv\Scripts\python.exe test_api.py
    goto end
)

if "%choice%"=="4" (
    echo 종료합니다.
    goto end
)

echo 잘못된 선택입니다.

:end
echo.
pause
