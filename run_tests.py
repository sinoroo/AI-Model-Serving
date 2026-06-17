#!/usr/bin/env python
"""
Integrated test runner: starts server and runs tests
"""
import subprocess
import time
import os
import sys

os.chdir("c:\\workspace\\python\\AI-Model-Serving")
os.environ["PYTHONIOENCODING"] = "UTF-8"

# Start server in background
print("🚀 서버 시작 중...")
server_process = subprocess.Popen(
    [sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "8000"],
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE,
)

# Wait for server to start
print("⏳ 서버 부팅 대기 중... (3초)")
time.sleep(3)

try:
    # Run tests
    print("\n🧪 테스트 실행 중...\n")
    subprocess.run([sys.executable, "test_api.py"], check=False)
finally:
    # Stop server
    print("\n🛑 서버 중지 중...")
    server_process.terminate()
    server_process.wait(timeout=5)
    print("✅ 완료")
