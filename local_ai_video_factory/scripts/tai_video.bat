@echo off
chcp 65001 >nul
rem Bam dup: tai video tu GitHub Actions -> giai nen video + anh vao thu muc theo ngay tai -> xoa zip. Rot mang: tu thu lai + tai tiep.
rem Thu muc luu: %USERPROFILE%\Videos\VideoFactory  (doi: them --out D:\Video vao dong python ben duoi)
set "ARGS=%*"
if "%ARGS%"=="" (
  echo Dan run id hoac link run ^(nhieu cai cach nhau dau cach^).
  set /p "ARGS=Enter de trong = tai tat ca lan chay moi chua tai: "
)
python "%~dp0tai_video.py" --open %ARGS%
echo.
pause
