@echo off
chcp 65001 >nul 2>&1
echo ============================================================
echo   安装项目依赖
echo ============================================================
echo.

echo [1/3] 安装Python依赖...
cd /d "%~dp0backend"
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

echo.
echo [2/3] 检查FFmpeg...
ffmpeg -version >nul 2>&1
if errorlevel 1 (
    echo [警告] 未检测到FFmpeg，请手动安装:
    echo   下载地址: https://www.gyan.dev/ffmpeg/builds/
    echo   将ffmpeg.exe所在目录添加到系统PATH环境变量
) else (
    echo FFmpeg 已安装
)

echo.
echo [3/3] 安装完成!
echo.
echo 运行 start.bat 启动系统
pause
