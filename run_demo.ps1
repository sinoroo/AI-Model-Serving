# AI Model Serving - Demo Runner for PowerShell

Write-Host "`n"
Write-Host "="*80 -ForegroundColor Cyan
Write-Host "  AI Model Serving API - Demo 실행 (PowerShell)" -ForegroundColor Cyan
Write-Host "="*80 -ForegroundColor Cyan
Write-Host "`n"

Write-Host "모드 선택:" -ForegroundColor Yellow
Write-Host "  1) Demo 프로그램만 실행 (unit test)"
Write-Host "  2) 서버 실행 (인터랙티브)"
Write-Host "  3) 서버 실행 후 REST API 테스트"
Write-Host "  4) 종료"
Write-Host "`n"

$choice = Read-Host "선택하세요 (1-4)"

switch ($choice) {
    "1" {
        Write-Host "`n"
        Write-Host "📊 Demo 프로그램 실행 중..." -ForegroundColor Green
        Write-Host "`n"
        & '.\.venv\Scripts\python.exe' demo.py
        break
    }
    
    "2" {
        Write-Host "`n"
        Write-Host "🚀 서버 시작 중..." -ForegroundColor Green
        Write-Host "   URL: http://127.0.0.1:8000" -ForegroundColor Gray
        Write-Host "   API 문서: http://127.0.0.1:8000/docs" -ForegroundColor Gray
        Write-Host "   ReDoc: http://127.0.0.1:8000/redoc" -ForegroundColor Gray
        Write-Host "`n"
        & '.\.venv\Scripts\python.exe' run.py
        break
    }
    
    "3" {
        Write-Host "`n"
        Write-Host "🚀 서버를 백그라운드에서 시작 중..." -ForegroundColor Green
        
        # 포트 8000 확인
        $port = Get-NetTCPConnection -LocalPort 8000 -ErrorAction SilentlyContinue
        
        if ($port) {
            Write-Host "✓ 서버가 이미 실행 중입니다." -ForegroundColor Yellow
        } else {
            Write-Host "🔄 새로운 서버 시작..." -ForegroundColor Gray
            Start-Process -FilePath ".\.venv\Scripts\python.exe" -ArgumentList "run.py" -WindowStyle Normal
            Start-Sleep -Seconds 3
        }
        
        Write-Host "`n"
        Write-Host "🧪 REST API 테스트 시작..." -ForegroundColor Green
        Write-Host "`n"
        & '.\.venv\Scripts\python.exe' test_api.py
        break
    }
    
    "4" {
        Write-Host "종료합니다." -ForegroundColor Yellow
        break
    }
    
    default {
        Write-Host "잘못된 선택입니다." -ForegroundColor Red
    }
}

Write-Host "`n"
