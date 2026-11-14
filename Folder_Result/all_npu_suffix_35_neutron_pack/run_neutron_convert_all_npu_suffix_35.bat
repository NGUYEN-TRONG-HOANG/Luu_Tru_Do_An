@echo off
chcp 65001 > nul
setlocal enabledelayedexpansion

REM ============================================================
REM Convert ALL-NPU suffix 35 models
REM Includes ADD models that were previously CPU.
REM ============================================================

set "NEUTRON_BIN=D:\NXP\eiq-neutron-sdk-windows-3.1.1\bin"
set "WORKDIR=%~dp0"
set "LOGDIR=%WORKDIR%logs"

if not exist "%LOGDIR%" mkdir "%LOGDIR%"

echo ============================================================
echo Convert ALL-NPU suffix 35 models
echo WORKDIR=%WORKDIR%
echo NEUTRON_BIN=%NEUTRON_BIN%
echo ============================================================

if not exist "%NEUTRON_BIN%\neutron-converter.exe" (
  echo ERROR: neutron-converter.exe not found.
  echo Current NEUTRON_BIN=%NEUTRON_BIN%
  pause
  exit /b 1
)

echo.
echo ===== Convert 00: G00_s21_to_p1 =====
echo Input : G00_s21_to_p1_int8.tflite
echo Output: G00_s21_to_p1_int8_npu.tflite
echo Log   : logs\G00_s21_to_p1_int8_neutron.log
"%NEUTRON_BIN%\neutron-converter.exe" --dump-header-file-output --dump-header-file-input --target mcxn94x --input "%WORKDIR%G00_s21_to_p1_int8.tflite" --output "%WORKDIR%G00_s21_to_p1_int8_npu.tflite" > "%LOGDIR%G00_s21_to_p1_int8_neutron.log" 2>&1
if errorlevel 1 (
  echo FAILED: G00_s21_to_p1
  echo   See log: logs\G00_s21_to_p1_int8_neutron.log
) else (
  echo OK: G00_s21_to_p1
)

echo.
echo ===== Convert 01: seg01_s21_to_s30dw =====
echo Input : seg01_s21_to_s30dw_int8.tflite
echo Output: seg01_s21_to_s30dw_int8_npu.tflite
echo Log   : logs\seg01_s21_to_s30dw_int8_neutron.log
"%NEUTRON_BIN%\neutron-converter.exe" --dump-header-file-output --dump-header-file-input --target mcxn94x --input "%WORKDIR%seg01_s21_to_s30dw_int8.tflite" --output "%WORKDIR%seg01_s21_to_s30dw_int8_npu.tflite" > "%LOGDIR%seg01_s21_to_s30dw_int8_neutron.log" 2>&1
if errorlevel 1 (
  echo FAILED: seg01_s21_to_s30dw
  echo   See log: logs\seg01_s21_to_s30dw_int8_neutron.log
) else (
  echo OK: seg01_s21_to_s30dw
)

echo.
echo ===== Convert 02: seg02_s30dw_to_s30 =====
echo Input : seg02_s30dw_to_s30_int8.tflite
echo Output: seg02_s30dw_to_s30_int8_npu.tflite
echo Log   : logs\seg02_s30dw_to_s30_int8_neutron.log
"%NEUTRON_BIN%\neutron-converter.exe" --dump-header-file-output --dump-header-file-input --target mcxn94x --input "%WORKDIR%seg02_s30dw_to_s30_int8.tflite" --output "%WORKDIR%seg02_s30dw_to_s30_int8_npu.tflite" > "%LOGDIR%seg02_s30dw_to_s30_int8_neutron.log" 2>&1
if errorlevel 1 (
  echo FAILED: seg02_s30dw_to_s30
  echo   See log: logs\seg02_s30dw_to_s30_int8_neutron.log
) else (
  echo OK: seg02_s30dw_to_s30
)

echo.
echo ===== Convert 03: seg03_s30_to_s31dw =====
echo Input : seg03_s30_to_s31dw_int8.tflite
echo Output: seg03_s30_to_s31dw_int8_npu.tflite
echo Log   : logs\seg03_s30_to_s31dw_int8_neutron.log
"%NEUTRON_BIN%\neutron-converter.exe" --dump-header-file-output --dump-header-file-input --target mcxn94x --input "%WORKDIR%seg03_s30_to_s31dw_int8.tflite" --output "%WORKDIR%seg03_s30_to_s31dw_int8_npu.tflite" > "%LOGDIR%seg03_s30_to_s31dw_int8_neutron.log" 2>&1
if errorlevel 1 (
  echo FAILED: seg03_s30_to_s31dw
  echo   See log: logs\seg03_s30_to_s31dw_int8_neutron.log
) else (
  echo OK: seg03_s30_to_s31dw
)

echo.
echo ===== Convert 04: seg04_s31dw_to_s31 =====
echo Input : seg04_s31dw_to_s31_int8.tflite
echo Output: seg04_s31dw_to_s31_int8_npu.tflite
echo Log   : logs\seg04_s31dw_to_s31_int8_neutron.log
"%NEUTRON_BIN%\neutron-converter.exe" --dump-header-file-output --dump-header-file-input --target mcxn94x --input "%WORKDIR%seg04_s31dw_to_s31_int8.tflite" --output "%WORKDIR%seg04_s31dw_to_s31_int8_npu.tflite" > "%LOGDIR%seg04_s31dw_to_s31_int8_neutron.log" 2>&1
if errorlevel 1 (
  echo FAILED: seg04_s31dw_to_s31
  echo   See log: logs\seg04_s31dw_to_s31_int8_neutron.log
) else (
  echo OK: seg04_s31dw_to_s31
)

echo.
echo ===== Convert 05: seg05_s31_to_s32dw =====
echo Input : seg05_s31_to_s32dw_int8.tflite
echo Output: seg05_s31_to_s32dw_int8_npu.tflite
echo Log   : logs\seg05_s31_to_s32dw_int8_neutron.log
"%NEUTRON_BIN%\neutron-converter.exe" --dump-header-file-output --dump-header-file-input --target mcxn94x --input "%WORKDIR%seg05_s31_to_s32dw_int8.tflite" --output "%WORKDIR%seg05_s31_to_s32dw_int8_npu.tflite" > "%LOGDIR%seg05_s31_to_s32dw_int8_neutron.log" 2>&1
if errorlevel 1 (
  echo FAILED: seg05_s31_to_s32dw
  echo   See log: logs\seg05_s31_to_s32dw_int8_neutron.log
) else (
  echo OK: seg05_s31_to_s32dw
)

echo.
echo ===== Convert 06: seg06_s32dw_to_s32 =====
echo Input : seg06_s32dw_to_s32_int8.tflite
echo Output: seg06_s32dw_to_s32_int8_npu.tflite
echo Log   : logs\seg06_s32dw_to_s32_int8_neutron.log
"%NEUTRON_BIN%\neutron-converter.exe" --dump-header-file-output --dump-header-file-input --target mcxn94x --input "%WORKDIR%seg06_s32dw_to_s32_int8.tflite" --output "%WORKDIR%seg06_s32dw_to_s32_int8_npu.tflite" > "%LOGDIR%seg06_s32dw_to_s32_int8_neutron.log" 2>&1
if errorlevel 1 (
  echo FAILED: seg06_s32dw_to_s32
  echo   See log: logs\seg06_s32dw_to_s32_int8_neutron.log
) else (
  echo OK: seg06_s32dw_to_s32
)

echo.
echo ===== Convert 07: G02_s32_to_p2 =====
echo Input : G02_s32_to_p2_int8.tflite
echo Output: G02_s32_to_p2_int8_npu.tflite
echo Log   : logs\G02_s32_to_p2_int8_neutron.log
"%NEUTRON_BIN%\neutron-converter.exe" --dump-header-file-output --dump-header-file-input --target mcxn94x --input "%WORKDIR%G02_s32_to_p2_int8.tflite" --output "%WORKDIR%G02_s32_to_p2_int8_npu.tflite" > "%LOGDIR%G02_s32_to_p2_int8_neutron.log" 2>&1
if errorlevel 1 (
  echo FAILED: G02_s32_to_p2
  echo   See log: logs\G02_s32_to_p2_int8_neutron.log
) else (
  echo OK: G02_s32_to_p2
)

echo.
echo ===== Convert 08: A13_p1_p2_to_add12 =====
echo Input : A13_p1_p2_to_add12_int8.tflite
echo Output: A13_p1_p2_to_add12_int8_npu.tflite
echo Log   : logs\A13_p1_p2_to_add12_int8_neutron.log
"%NEUTRON_BIN%\neutron-converter.exe" --dump-header-file-output --dump-header-file-input --target mcxn94x --input "%WORKDIR%A13_p1_p2_to_add12_int8.tflite" --output "%WORKDIR%A13_p1_p2_to_add12_int8_npu.tflite" > "%LOGDIR%A13_p1_p2_to_add12_int8_neutron.log" 2>&1
if errorlevel 1 (
  echo FAILED: A13_p1_p2_to_add12
  echo   See log: logs\A13_p1_p2_to_add12_int8_neutron.log
) else (
  echo OK: A13_p1_p2_to_add12
)

echo.
echo ===== Convert 09: seg08_s32_to_s40dw =====
echo Input : seg08_s32_to_s40dw_int8.tflite
echo Output: seg08_s32_to_s40dw_int8_npu.tflite
echo Log   : logs\seg08_s32_to_s40dw_int8_neutron.log
"%NEUTRON_BIN%\neutron-converter.exe" --dump-header-file-output --dump-header-file-input --target mcxn94x --input "%WORKDIR%seg08_s32_to_s40dw_int8.tflite" --output "%WORKDIR%seg08_s32_to_s40dw_int8_npu.tflite" > "%LOGDIR%seg08_s32_to_s40dw_int8_neutron.log" 2>&1
if errorlevel 1 (
  echo FAILED: seg08_s32_to_s40dw
  echo   See log: logs\seg08_s32_to_s40dw_int8_neutron.log
) else (
  echo OK: seg08_s32_to_s40dw
)

echo.
echo ===== Convert 10: seg09_s40dw_to_s40 =====
echo Input : seg09_s40dw_to_s40_int8.tflite
echo Output: seg09_s40dw_to_s40_int8_npu.tflite
echo Log   : logs\seg09_s40dw_to_s40_int8_neutron.log
"%NEUTRON_BIN%\neutron-converter.exe" --dump-header-file-output --dump-header-file-input --target mcxn94x --input "%WORKDIR%seg09_s40dw_to_s40_int8.tflite" --output "%WORKDIR%seg09_s40dw_to_s40_int8_npu.tflite" > "%LOGDIR%seg09_s40dw_to_s40_int8_neutron.log" 2>&1
if errorlevel 1 (
  echo FAILED: seg09_s40dw_to_s40
  echo   See log: logs\seg09_s40dw_to_s40_int8_neutron.log
) else (
  echo OK: seg09_s40dw_to_s40
)

echo.
echo ===== Convert 11: seg10_s40_to_s41dw =====
echo Input : seg10_s40_to_s41dw_int8.tflite
echo Output: seg10_s40_to_s41dw_int8_npu.tflite
echo Log   : logs\seg10_s40_to_s41dw_int8_neutron.log
"%NEUTRON_BIN%\neutron-converter.exe" --dump-header-file-output --dump-header-file-input --target mcxn94x --input "%WORKDIR%seg10_s40_to_s41dw_int8.tflite" --output "%WORKDIR%seg10_s40_to_s41dw_int8_npu.tflite" > "%LOGDIR%seg10_s40_to_s41dw_int8_neutron.log" 2>&1
if errorlevel 1 (
  echo FAILED: seg10_s40_to_s41dw
  echo   See log: logs\seg10_s40_to_s41dw_int8_neutron.log
) else (
  echo OK: seg10_s40_to_s41dw
)

echo.
echo ===== Convert 12: seg11_s41dw_to_s41 =====
echo Input : seg11_s41dw_to_s41_int8.tflite
echo Output: seg11_s41dw_to_s41_int8_npu.tflite
echo Log   : logs\seg11_s41dw_to_s41_int8_neutron.log
"%NEUTRON_BIN%\neutron-converter.exe" --dump-header-file-output --dump-header-file-input --target mcxn94x --input "%WORKDIR%seg11_s41dw_to_s41_int8.tflite" --output "%WORKDIR%seg11_s41dw_to_s41_int8_npu.tflite" > "%LOGDIR%seg11_s41dw_to_s41_int8_neutron.log" 2>&1
if errorlevel 1 (
  echo FAILED: seg11_s41dw_to_s41
  echo   See log: logs\seg11_s41dw_to_s41_int8_neutron.log
) else (
  echo OK: seg11_s41dw_to_s41
)

echo.
echo ===== Convert 13: G04_s41_to_p3 =====
echo Input : G04_s41_to_p3_int8.tflite
echo Output: G04_s41_to_p3_int8_npu.tflite
echo Log   : logs\G04_s41_to_p3_int8_neutron.log
"%NEUTRON_BIN%\neutron-converter.exe" --dump-header-file-output --dump-header-file-input --target mcxn94x --input "%WORKDIR%G04_s41_to_p3_int8.tflite" --output "%WORKDIR%G04_s41_to_p3_int8_npu.tflite" > "%LOGDIR%G04_s41_to_p3_int8_neutron.log" 2>&1
if errorlevel 1 (
  echo FAILED: G04_s41_to_p3
  echo   See log: logs\G04_s41_to_p3_int8_neutron.log
) else (
  echo OK: G04_s41_to_p3
)

echo.
echo ===== Convert 14: A14_add12_p3_to_add123 =====
echo Input : A14_add12_p3_to_add123_int8.tflite
echo Output: A14_add12_p3_to_add123_int8_npu.tflite
echo Log   : logs\A14_add12_p3_to_add123_int8_neutron.log
"%NEUTRON_BIN%\neutron-converter.exe" --dump-header-file-output --dump-header-file-input --target mcxn94x --input "%WORKDIR%A14_add12_p3_to_add123_int8.tflite" --output "%WORKDIR%A14_add12_p3_to_add123_int8_npu.tflite" > "%LOGDIR%A14_add12_p3_to_add123_int8_neutron.log" 2>&1
if errorlevel 1 (
  echo FAILED: A14_add12_p3_to_add123
  echo   See log: logs\A14_add12_p3_to_add123_int8_neutron.log
) else (
  echo OK: A14_add12_p3_to_add123
)

echo.
echo ===== Convert 15: G05_add123_to_red =====
echo Input : G05_add123_to_red_int8.tflite
echo Output: G05_add123_to_red_int8_npu.tflite
echo Log   : logs\G05_add123_to_red_int8_neutron.log
"%NEUTRON_BIN%\neutron-converter.exe" --dump-header-file-output --dump-header-file-input --target mcxn94x --input "%WORKDIR%G05_add123_to_red_int8.tflite" --output "%WORKDIR%G05_add123_to_red_int8_npu.tflite" > "%LOGDIR%G05_add123_to_red_int8_neutron.log" 2>&1
if errorlevel 1 (
  echo FAILED: G05_add123_to_red
  echo   See log: logs\G05_add123_to_red_int8_neutron.log
) else (
  echo OK: G05_add123_to_red
)

echo.
echo ===== Convert 16: seg16_red_to_s1dw =====
echo Input : seg16_red_to_s1dw_int8.tflite
echo Output: seg16_red_to_s1dw_int8_npu.tflite
echo Log   : logs\seg16_red_to_s1dw_int8_neutron.log
"%NEUTRON_BIN%\neutron-converter.exe" --dump-header-file-output --dump-header-file-input --target mcxn94x --input "%WORKDIR%seg16_red_to_s1dw_int8.tflite" --output "%WORKDIR%seg16_red_to_s1dw_int8_npu.tflite" > "%LOGDIR%seg16_red_to_s1dw_int8_neutron.log" 2>&1
if errorlevel 1 (
  echo FAILED: seg16_red_to_s1dw
  echo   See log: logs\seg16_red_to_s1dw_int8_neutron.log
) else (
  echo OK: seg16_red_to_s1dw
)

echo.
echo ===== Convert 17: seg17_s1dw_to_s1 =====
echo Input : seg17_s1dw_to_s1_int8.tflite
echo Output: seg17_s1dw_to_s1_int8_npu.tflite
echo Log   : logs\seg17_s1dw_to_s1_int8_neutron.log
"%NEUTRON_BIN%\neutron-converter.exe" --dump-header-file-output --dump-header-file-input --target mcxn94x --input "%WORKDIR%seg17_s1dw_to_s1_int8.tflite" --output "%WORKDIR%seg17_s1dw_to_s1_int8_npu.tflite" > "%LOGDIR%seg17_s1dw_to_s1_int8_neutron.log" 2>&1
if errorlevel 1 (
  echo FAILED: seg17_s1dw_to_s1
  echo   See log: logs\seg17_s1dw_to_s1_int8_neutron.log
) else (
  echo OK: seg17_s1dw_to_s1
)

echo.
echo ===== Convert 18: seg18_s1_to_o1 =====
echo Input : seg18_s1_to_o1_int8.tflite
echo Output: seg18_s1_to_o1_int8_npu.tflite
echo Log   : logs\seg18_s1_to_o1_int8_neutron.log
"%NEUTRON_BIN%\neutron-converter.exe" --dump-header-file-output --dump-header-file-input --target mcxn94x --input "%WORKDIR%seg18_s1_to_o1_int8.tflite" --output "%WORKDIR%seg18_s1_to_o1_int8_npu.tflite" > "%LOGDIR%seg18_s1_to_o1_int8_neutron.log" 2>&1
if errorlevel 1 (
  echo FAILED: seg18_s1_to_o1
  echo   See log: logs\seg18_s1_to_o1_int8_neutron.log
) else (
  echo OK: seg18_s1_to_o1
)

echo.
echo ===== Convert 19: seg19_red_to_s2adw =====
echo Input : seg19_red_to_s2adw_int8.tflite
echo Output: seg19_red_to_s2adw_int8_npu.tflite
echo Log   : logs\seg19_red_to_s2adw_int8_neutron.log
"%NEUTRON_BIN%\neutron-converter.exe" --dump-header-file-output --dump-header-file-input --target mcxn94x --input "%WORKDIR%seg19_red_to_s2adw_int8.tflite" --output "%WORKDIR%seg19_red_to_s2adw_int8_npu.tflite" > "%LOGDIR%seg19_red_to_s2adw_int8_neutron.log" 2>&1
if errorlevel 1 (
  echo FAILED: seg19_red_to_s2adw
  echo   See log: logs\seg19_red_to_s2adw_int8_neutron.log
) else (
  echo OK: seg19_red_to_s2adw
)

echo.
echo ===== Convert 20: seg20_s2adw_to_s2a =====
echo Input : seg20_s2adw_to_s2a_int8.tflite
echo Output: seg20_s2adw_to_s2a_int8_npu.tflite
echo Log   : logs\seg20_s2adw_to_s2a_int8_neutron.log
"%NEUTRON_BIN%\neutron-converter.exe" --dump-header-file-output --dump-header-file-input --target mcxn94x --input "%WORKDIR%seg20_s2adw_to_s2a_int8.tflite" --output "%WORKDIR%seg20_s2adw_to_s2a_int8_npu.tflite" > "%LOGDIR%seg20_s2adw_to_s2a_int8_neutron.log" 2>&1
if errorlevel 1 (
  echo FAILED: seg20_s2adw_to_s2a
  echo   See log: logs\seg20_s2adw_to_s2a_int8_neutron.log
) else (
  echo OK: seg20_s2adw_to_s2a
)

echo.
echo ===== Convert 21: seg21_s2a_to_s2bdw =====
echo Input : seg21_s2a_to_s2bdw_int8.tflite
echo Output: seg21_s2a_to_s2bdw_int8_npu.tflite
echo Log   : logs\seg21_s2a_to_s2bdw_int8_neutron.log
"%NEUTRON_BIN%\neutron-converter.exe" --dump-header-file-output --dump-header-file-input --target mcxn94x --input "%WORKDIR%seg21_s2a_to_s2bdw_int8.tflite" --output "%WORKDIR%seg21_s2a_to_s2bdw_int8_npu.tflite" > "%LOGDIR%seg21_s2a_to_s2bdw_int8_neutron.log" 2>&1
if errorlevel 1 (
  echo FAILED: seg21_s2a_to_s2bdw
  echo   See log: logs\seg21_s2a_to_s2bdw_int8_neutron.log
) else (
  echo OK: seg21_s2a_to_s2bdw
)

echo.
echo ===== Convert 22: seg22_s2bdw_to_s2b =====
echo Input : seg22_s2bdw_to_s2b_int8.tflite
echo Output: seg22_s2bdw_to_s2b_int8_npu.tflite
echo Log   : logs\seg22_s2bdw_to_s2b_int8_neutron.log
"%NEUTRON_BIN%\neutron-converter.exe" --dump-header-file-output --dump-header-file-input --target mcxn94x --input "%WORKDIR%seg22_s2bdw_to_s2b_int8.tflite" --output "%WORKDIR%seg22_s2bdw_to_s2b_int8_npu.tflite" > "%LOGDIR%seg22_s2bdw_to_s2b_int8_neutron.log" 2>&1
if errorlevel 1 (
  echo FAILED: seg22_s2bdw_to_s2b
  echo   See log: logs\seg22_s2bdw_to_s2b_int8_neutron.log
) else (
  echo OK: seg22_s2bdw_to_s2b
)

echo.
echo ===== Convert 23: seg23_s2b_to_o2 =====
echo Input : seg23_s2b_to_o2_int8.tflite
echo Output: seg23_s2b_to_o2_int8_npu.tflite
echo Log   : logs\seg23_s2b_to_o2_int8_neutron.log
"%NEUTRON_BIN%\neutron-converter.exe" --dump-header-file-output --dump-header-file-input --target mcxn94x --input "%WORKDIR%seg23_s2b_to_o2_int8.tflite" --output "%WORKDIR%seg23_s2b_to_o2_int8_npu.tflite" > "%LOGDIR%seg23_s2b_to_o2_int8_neutron.log" 2>&1
if errorlevel 1 (
  echo FAILED: seg23_s2b_to_o2
  echo   See log: logs\seg23_s2b_to_o2_int8_neutron.log
) else (
  echo OK: seg23_s2b_to_o2
)

echo.
echo ===== Convert 24: A31_o1_o2_to_sum12 =====
echo Input : A31_o1_o2_to_sum12_int8.tflite
echo Output: A31_o1_o2_to_sum12_int8_npu.tflite
echo Log   : logs\A31_o1_o2_to_sum12_int8_neutron.log
"%NEUTRON_BIN%\neutron-converter.exe" --dump-header-file-output --dump-header-file-input --target mcxn94x --input "%WORKDIR%A31_o1_o2_to_sum12_int8.tflite" --output "%WORKDIR%A31_o1_o2_to_sum12_int8_npu.tflite" > "%LOGDIR%A31_o1_o2_to_sum12_int8_neutron.log" 2>&1
if errorlevel 1 (
  echo FAILED: A31_o1_o2_to_sum12
  echo   See log: logs\A31_o1_o2_to_sum12_int8_neutron.log
) else (
  echo OK: A31_o1_o2_to_sum12
)

echo.
echo ===== Convert 25: seg24_red_to_s3adw =====
echo Input : seg24_red_to_s3adw_int8.tflite
echo Output: seg24_red_to_s3adw_int8_npu.tflite
echo Log   : logs\seg24_red_to_s3adw_int8_neutron.log
"%NEUTRON_BIN%\neutron-converter.exe" --dump-header-file-output --dump-header-file-input --target mcxn94x --input "%WORKDIR%seg24_red_to_s3adw_int8.tflite" --output "%WORKDIR%seg24_red_to_s3adw_int8_npu.tflite" > "%LOGDIR%seg24_red_to_s3adw_int8_neutron.log" 2>&1
if errorlevel 1 (
  echo FAILED: seg24_red_to_s3adw
  echo   See log: logs\seg24_red_to_s3adw_int8_neutron.log
) else (
  echo OK: seg24_red_to_s3adw
)

echo.
echo ===== Convert 26: seg25_s3adw_to_s3a =====
echo Input : seg25_s3adw_to_s3a_int8.tflite
echo Output: seg25_s3adw_to_s3a_int8_npu.tflite
echo Log   : logs\seg25_s3adw_to_s3a_int8_neutron.log
"%NEUTRON_BIN%\neutron-converter.exe" --dump-header-file-output --dump-header-file-input --target mcxn94x --input "%WORKDIR%seg25_s3adw_to_s3a_int8.tflite" --output "%WORKDIR%seg25_s3adw_to_s3a_int8_npu.tflite" > "%LOGDIR%seg25_s3adw_to_s3a_int8_neutron.log" 2>&1
if errorlevel 1 (
  echo FAILED: seg25_s3adw_to_s3a
  echo   See log: logs\seg25_s3adw_to_s3a_int8_neutron.log
) else (
  echo OK: seg25_s3adw_to_s3a
)

echo.
echo ===== Convert 27: seg26_s3a_to_s3bdw =====
echo Input : seg26_s3a_to_s3bdw_int8.tflite
echo Output: seg26_s3a_to_s3bdw_int8_npu.tflite
echo Log   : logs\seg26_s3a_to_s3bdw_int8_neutron.log
"%NEUTRON_BIN%\neutron-converter.exe" --dump-header-file-output --dump-header-file-input --target mcxn94x --input "%WORKDIR%seg26_s3a_to_s3bdw_int8.tflite" --output "%WORKDIR%seg26_s3a_to_s3bdw_int8_npu.tflite" > "%LOGDIR%seg26_s3a_to_s3bdw_int8_neutron.log" 2>&1
if errorlevel 1 (
  echo FAILED: seg26_s3a_to_s3bdw
  echo   See log: logs\seg26_s3a_to_s3bdw_int8_neutron.log
) else (
  echo OK: seg26_s3a_to_s3bdw
)

echo.
echo ===== Convert 28: seg27_s3bdw_to_s3b =====
echo Input : seg27_s3bdw_to_s3b_int8.tflite
echo Output: seg27_s3bdw_to_s3b_int8_npu.tflite
echo Log   : logs\seg27_s3bdw_to_s3b_int8_neutron.log
"%NEUTRON_BIN%\neutron-converter.exe" --dump-header-file-output --dump-header-file-input --target mcxn94x --input "%WORKDIR%seg27_s3bdw_to_s3b_int8.tflite" --output "%WORKDIR%seg27_s3bdw_to_s3b_int8_npu.tflite" > "%LOGDIR%seg27_s3bdw_to_s3b_int8_neutron.log" 2>&1
if errorlevel 1 (
  echo FAILED: seg27_s3bdw_to_s3b
  echo   See log: logs\seg27_s3bdw_to_s3b_int8_neutron.log
) else (
  echo OK: seg27_s3bdw_to_s3b
)

echo.
echo ===== Convert 29: seg28_s3b_to_s3cdw =====
echo Input : seg28_s3b_to_s3cdw_int8.tflite
echo Output: seg28_s3b_to_s3cdw_int8_npu.tflite
echo Log   : logs\seg28_s3b_to_s3cdw_int8_neutron.log
"%NEUTRON_BIN%\neutron-converter.exe" --dump-header-file-output --dump-header-file-input --target mcxn94x --input "%WORKDIR%seg28_s3b_to_s3cdw_int8.tflite" --output "%WORKDIR%seg28_s3b_to_s3cdw_int8_npu.tflite" > "%LOGDIR%seg28_s3b_to_s3cdw_int8_neutron.log" 2>&1
if errorlevel 1 (
  echo FAILED: seg28_s3b_to_s3cdw
  echo   See log: logs\seg28_s3b_to_s3cdw_int8_neutron.log
) else (
  echo OK: seg28_s3b_to_s3cdw
)

echo.
echo ===== Convert 30: seg29_s3cdw_to_s3c =====
echo Input : seg29_s3cdw_to_s3c_int8.tflite
echo Output: seg29_s3cdw_to_s3c_int8_npu.tflite
echo Log   : logs\seg29_s3cdw_to_s3c_int8_neutron.log
"%NEUTRON_BIN%\neutron-converter.exe" --dump-header-file-output --dump-header-file-input --target mcxn94x --input "%WORKDIR%seg29_s3cdw_to_s3c_int8.tflite" --output "%WORKDIR%seg29_s3cdw_to_s3c_int8_npu.tflite" > "%LOGDIR%seg29_s3cdw_to_s3c_int8_neutron.log" 2>&1
if errorlevel 1 (
  echo FAILED: seg29_s3cdw_to_s3c
  echo   See log: logs\seg29_s3cdw_to_s3c_int8_neutron.log
) else (
  echo OK: seg29_s3cdw_to_s3c
)

echo.
echo ===== Convert 31: seg30_s3c_to_o3 =====
echo Input : seg30_s3c_to_o3_int8.tflite
echo Output: seg30_s3c_to_o3_int8_npu.tflite
echo Log   : logs\seg30_s3c_to_o3_int8_neutron.log
"%NEUTRON_BIN%\neutron-converter.exe" --dump-header-file-output --dump-header-file-input --target mcxn94x --input "%WORKDIR%seg30_s3c_to_o3_int8.tflite" --output "%WORKDIR%seg30_s3c_to_o3_int8_npu.tflite" > "%LOGDIR%seg30_s3c_to_o3_int8_neutron.log" 2>&1
if errorlevel 1 (
  echo FAILED: seg30_s3c_to_o3
  echo   See log: logs\seg30_s3c_to_o3_int8_neutron.log
) else (
  echo OK: seg30_s3c_to_o3
)

echo.
echo ===== Convert 32: A32_sum12_o3_to_sum123 =====
echo Input : A32_sum12_o3_to_sum123_int8.tflite
echo Output: A32_sum12_o3_to_sum123_int8_npu.tflite
echo Log   : logs\A32_sum12_o3_to_sum123_int8_neutron.log
"%NEUTRON_BIN%\neutron-converter.exe" --dump-header-file-output --dump-header-file-input --target mcxn94x --input "%WORKDIR%A32_sum12_o3_to_sum123_int8.tflite" --output "%WORKDIR%A32_sum12_o3_to_sum123_int8_npu.tflite" > "%LOGDIR%A32_sum12_o3_to_sum123_int8_neutron.log" 2>&1
if errorlevel 1 (
  echo FAILED: A32_sum12_o3_to_sum123
  echo   See log: logs\A32_sum12_o3_to_sum123_int8_neutron.log
) else (
  echo OK: A32_sum12_o3_to_sum123
)

echo.
echo ===== Convert 33: A33_red_sum123_to_sppadd =====
echo Input : A33_red_sum123_to_sppadd_int8.tflite
echo Output: A33_red_sum123_to_sppadd_int8_npu.tflite
echo Log   : logs\A33_red_sum123_to_sppadd_int8_neutron.log
"%NEUTRON_BIN%\neutron-converter.exe" --dump-header-file-output --dump-header-file-input --target mcxn94x --input "%WORKDIR%A33_red_sum123_to_sppadd_int8.tflite" --output "%WORKDIR%A33_red_sum123_to_sppadd_int8_npu.tflite" > "%LOGDIR%A33_red_sum123_to_sppadd_int8_neutron.log" 2>&1
if errorlevel 1 (
  echo FAILED: A33_red_sum123_to_sppadd
  echo   See log: logs\A33_red_sum123_to_sppadd_int8_neutron.log
) else (
  echo OK: A33_red_sum123_to_sppadd
)

echo.
echo ===== Convert 34: G09_sppadd_to_out =====
echo Input : G09_sppadd_to_out_int8.tflite
echo Output: G09_sppadd_to_out_int8_npu.tflite
echo Log   : logs\G09_sppadd_to_out_int8_neutron.log
"%NEUTRON_BIN%\neutron-converter.exe" --dump-header-file-output --dump-header-file-input --target mcxn94x --input "%WORKDIR%G09_sppadd_to_out_int8.tflite" --output "%WORKDIR%G09_sppadd_to_out_int8_npu.tflite" > "%LOGDIR%G09_sppadd_to_out_int8_neutron.log" 2>&1
if errorlevel 1 (
  echo FAILED: G09_sppadd_to_out
  echo   See log: logs\G09_sppadd_to_out_int8_neutron.log
) else (
  echo OK: G09_sppadd_to_out
)

echo.
echo ============================================================
echo Done.
echo Zip the whole folder after conversion and upload back to Colab.
echo ============================================================
pause