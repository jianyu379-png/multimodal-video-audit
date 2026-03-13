@echo off
chcp 65001 >nul 2>&1
echo ============================================================
echo   基于多模态特征融合的AI魔改短视频内容监测与合规审查系统
echo   Demo v0.1
echo ============================================================
echo.
echo 使用conda环境: mingli (Python 3.10)
echo.
echo 启动后端服务...
echo 访问地址: http://localhost:5000
echo 按 Ctrl+C 停止服务
echo.
cd /d "%~dp0backend"
D:\Anaconda3\envs\mingli\python.exe run.py
pause
