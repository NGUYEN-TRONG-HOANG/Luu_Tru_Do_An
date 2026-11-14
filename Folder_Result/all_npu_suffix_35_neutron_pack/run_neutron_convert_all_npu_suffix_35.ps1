$ErrorActionPreference = "Continue"
$NEUTRON_BIN = "D:\NXP\eiq-neutron-sdk-windows-3.1.1\bin"
$WORKDIR = Split-Path -Parent $MyInvocation.MyCommand.Path
$LOGDIR = Join-Path $WORKDIR "logs"
New-Item -ItemType Directory -Force -Path $LOGDIR | Out-Null
$CONVERTER = Join-Path $NEUTRON_BIN "neutron-converter.exe"
if (!(Test-Path $CONVERTER)) {
    Write-Host "ERROR: neutron-converter.exe not found."
    Write-Host "Current NEUTRON_BIN=$NEUTRON_BIN"
    Read-Host "Press Enter to exit"
    exit 1
}

Write-Host "===== Convert 00: G00_s21_to_p1 ====="
$INPUT = Join-Path $WORKDIR "G00_s21_to_p1_int8.tflite"
$OUTPUT = Join-Path $WORKDIR "G00_s21_to_p1_int8_npu.tflite"
$LOG = Join-Path $LOGDIR "G00_s21_to_p1_int8_neutron.log"
& $CONVERTER --dump-header-file-output --dump-header-file-input --target mcxn94x --input $INPUT --output $OUTPUT *> $LOG
if ($LASTEXITCODE -eq 0) {
    Write-Host "OK: G00_s21_to_p1"
} else {
    Write-Host "FAILED: G00_s21_to_p1"
}

Write-Host "===== Convert 01: seg01_s21_to_s30dw ====="
$INPUT = Join-Path $WORKDIR "seg01_s21_to_s30dw_int8.tflite"
$OUTPUT = Join-Path $WORKDIR "seg01_s21_to_s30dw_int8_npu.tflite"
$LOG = Join-Path $LOGDIR "seg01_s21_to_s30dw_int8_neutron.log"
& $CONVERTER --dump-header-file-output --dump-header-file-input --target mcxn94x --input $INPUT --output $OUTPUT *> $LOG
if ($LASTEXITCODE -eq 0) {
    Write-Host "OK: seg01_s21_to_s30dw"
} else {
    Write-Host "FAILED: seg01_s21_to_s30dw"
}

Write-Host "===== Convert 02: seg02_s30dw_to_s30 ====="
$INPUT = Join-Path $WORKDIR "seg02_s30dw_to_s30_int8.tflite"
$OUTPUT = Join-Path $WORKDIR "seg02_s30dw_to_s30_int8_npu.tflite"
$LOG = Join-Path $LOGDIR "seg02_s30dw_to_s30_int8_neutron.log"
& $CONVERTER --dump-header-file-output --dump-header-file-input --target mcxn94x --input $INPUT --output $OUTPUT *> $LOG
if ($LASTEXITCODE -eq 0) {
    Write-Host "OK: seg02_s30dw_to_s30"
} else {
    Write-Host "FAILED: seg02_s30dw_to_s30"
}

Write-Host "===== Convert 03: seg03_s30_to_s31dw ====="
$INPUT = Join-Path $WORKDIR "seg03_s30_to_s31dw_int8.tflite"
$OUTPUT = Join-Path $WORKDIR "seg03_s30_to_s31dw_int8_npu.tflite"
$LOG = Join-Path $LOGDIR "seg03_s30_to_s31dw_int8_neutron.log"
& $CONVERTER --dump-header-file-output --dump-header-file-input --target mcxn94x --input $INPUT --output $OUTPUT *> $LOG
if ($LASTEXITCODE -eq 0) {
    Write-Host "OK: seg03_s30_to_s31dw"
} else {
    Write-Host "FAILED: seg03_s30_to_s31dw"
}

Write-Host "===== Convert 04: seg04_s31dw_to_s31 ====="
$INPUT = Join-Path $WORKDIR "seg04_s31dw_to_s31_int8.tflite"
$OUTPUT = Join-Path $WORKDIR "seg04_s31dw_to_s31_int8_npu.tflite"
$LOG = Join-Path $LOGDIR "seg04_s31dw_to_s31_int8_neutron.log"
& $CONVERTER --dump-header-file-output --dump-header-file-input --target mcxn94x --input $INPUT --output $OUTPUT *> $LOG
if ($LASTEXITCODE -eq 0) {
    Write-Host "OK: seg04_s31dw_to_s31"
} else {
    Write-Host "FAILED: seg04_s31dw_to_s31"
}

Write-Host "===== Convert 05: seg05_s31_to_s32dw ====="
$INPUT = Join-Path $WORKDIR "seg05_s31_to_s32dw_int8.tflite"
$OUTPUT = Join-Path $WORKDIR "seg05_s31_to_s32dw_int8_npu.tflite"
$LOG = Join-Path $LOGDIR "seg05_s31_to_s32dw_int8_neutron.log"
& $CONVERTER --dump-header-file-output --dump-header-file-input --target mcxn94x --input $INPUT --output $OUTPUT *> $LOG
if ($LASTEXITCODE -eq 0) {
    Write-Host "OK: seg05_s31_to_s32dw"
} else {
    Write-Host "FAILED: seg05_s31_to_s32dw"
}

Write-Host "===== Convert 06: seg06_s32dw_to_s32 ====="
$INPUT = Join-Path $WORKDIR "seg06_s32dw_to_s32_int8.tflite"
$OUTPUT = Join-Path $WORKDIR "seg06_s32dw_to_s32_int8_npu.tflite"
$LOG = Join-Path $LOGDIR "seg06_s32dw_to_s32_int8_neutron.log"
& $CONVERTER --dump-header-file-output --dump-header-file-input --target mcxn94x --input $INPUT --output $OUTPUT *> $LOG
if ($LASTEXITCODE -eq 0) {
    Write-Host "OK: seg06_s32dw_to_s32"
} else {
    Write-Host "FAILED: seg06_s32dw_to_s32"
}

Write-Host "===== Convert 07: G02_s32_to_p2 ====="
$INPUT = Join-Path $WORKDIR "G02_s32_to_p2_int8.tflite"
$OUTPUT = Join-Path $WORKDIR "G02_s32_to_p2_int8_npu.tflite"
$LOG = Join-Path $LOGDIR "G02_s32_to_p2_int8_neutron.log"
& $CONVERTER --dump-header-file-output --dump-header-file-input --target mcxn94x --input $INPUT --output $OUTPUT *> $LOG
if ($LASTEXITCODE -eq 0) {
    Write-Host "OK: G02_s32_to_p2"
} else {
    Write-Host "FAILED: G02_s32_to_p2"
}

Write-Host "===== Convert 08: A13_p1_p2_to_add12 ====="
$INPUT = Join-Path $WORKDIR "A13_p1_p2_to_add12_int8.tflite"
$OUTPUT = Join-Path $WORKDIR "A13_p1_p2_to_add12_int8_npu.tflite"
$LOG = Join-Path $LOGDIR "A13_p1_p2_to_add12_int8_neutron.log"
& $CONVERTER --dump-header-file-output --dump-header-file-input --target mcxn94x --input $INPUT --output $OUTPUT *> $LOG
if ($LASTEXITCODE -eq 0) {
    Write-Host "OK: A13_p1_p2_to_add12"
} else {
    Write-Host "FAILED: A13_p1_p2_to_add12"
}

Write-Host "===== Convert 09: seg08_s32_to_s40dw ====="
$INPUT = Join-Path $WORKDIR "seg08_s32_to_s40dw_int8.tflite"
$OUTPUT = Join-Path $WORKDIR "seg08_s32_to_s40dw_int8_npu.tflite"
$LOG = Join-Path $LOGDIR "seg08_s32_to_s40dw_int8_neutron.log"
& $CONVERTER --dump-header-file-output --dump-header-file-input --target mcxn94x --input $INPUT --output $OUTPUT *> $LOG
if ($LASTEXITCODE -eq 0) {
    Write-Host "OK: seg08_s32_to_s40dw"
} else {
    Write-Host "FAILED: seg08_s32_to_s40dw"
}

Write-Host "===== Convert 10: seg09_s40dw_to_s40 ====="
$INPUT = Join-Path $WORKDIR "seg09_s40dw_to_s40_int8.tflite"
$OUTPUT = Join-Path $WORKDIR "seg09_s40dw_to_s40_int8_npu.tflite"
$LOG = Join-Path $LOGDIR "seg09_s40dw_to_s40_int8_neutron.log"
& $CONVERTER --dump-header-file-output --dump-header-file-input --target mcxn94x --input $INPUT --output $OUTPUT *> $LOG
if ($LASTEXITCODE -eq 0) {
    Write-Host "OK: seg09_s40dw_to_s40"
} else {
    Write-Host "FAILED: seg09_s40dw_to_s40"
}

Write-Host "===== Convert 11: seg10_s40_to_s41dw ====="
$INPUT = Join-Path $WORKDIR "seg10_s40_to_s41dw_int8.tflite"
$OUTPUT = Join-Path $WORKDIR "seg10_s40_to_s41dw_int8_npu.tflite"
$LOG = Join-Path $LOGDIR "seg10_s40_to_s41dw_int8_neutron.log"
& $CONVERTER --dump-header-file-output --dump-header-file-input --target mcxn94x --input $INPUT --output $OUTPUT *> $LOG
if ($LASTEXITCODE -eq 0) {
    Write-Host "OK: seg10_s40_to_s41dw"
} else {
    Write-Host "FAILED: seg10_s40_to_s41dw"
}

Write-Host "===== Convert 12: seg11_s41dw_to_s41 ====="
$INPUT = Join-Path $WORKDIR "seg11_s41dw_to_s41_int8.tflite"
$OUTPUT = Join-Path $WORKDIR "seg11_s41dw_to_s41_int8_npu.tflite"
$LOG = Join-Path $LOGDIR "seg11_s41dw_to_s41_int8_neutron.log"
& $CONVERTER --dump-header-file-output --dump-header-file-input --target mcxn94x --input $INPUT --output $OUTPUT *> $LOG
if ($LASTEXITCODE -eq 0) {
    Write-Host "OK: seg11_s41dw_to_s41"
} else {
    Write-Host "FAILED: seg11_s41dw_to_s41"
}

Write-Host "===== Convert 13: G04_s41_to_p3 ====="
$INPUT = Join-Path $WORKDIR "G04_s41_to_p3_int8.tflite"
$OUTPUT = Join-Path $WORKDIR "G04_s41_to_p3_int8_npu.tflite"
$LOG = Join-Path $LOGDIR "G04_s41_to_p3_int8_neutron.log"
& $CONVERTER --dump-header-file-output --dump-header-file-input --target mcxn94x --input $INPUT --output $OUTPUT *> $LOG
if ($LASTEXITCODE -eq 0) {
    Write-Host "OK: G04_s41_to_p3"
} else {
    Write-Host "FAILED: G04_s41_to_p3"
}

Write-Host "===== Convert 14: A14_add12_p3_to_add123 ====="
$INPUT = Join-Path $WORKDIR "A14_add12_p3_to_add123_int8.tflite"
$OUTPUT = Join-Path $WORKDIR "A14_add12_p3_to_add123_int8_npu.tflite"
$LOG = Join-Path $LOGDIR "A14_add12_p3_to_add123_int8_neutron.log"
& $CONVERTER --dump-header-file-output --dump-header-file-input --target mcxn94x --input $INPUT --output $OUTPUT *> $LOG
if ($LASTEXITCODE -eq 0) {
    Write-Host "OK: A14_add12_p3_to_add123"
} else {
    Write-Host "FAILED: A14_add12_p3_to_add123"
}

Write-Host "===== Convert 15: G05_add123_to_red ====="
$INPUT = Join-Path $WORKDIR "G05_add123_to_red_int8.tflite"
$OUTPUT = Join-Path $WORKDIR "G05_add123_to_red_int8_npu.tflite"
$LOG = Join-Path $LOGDIR "G05_add123_to_red_int8_neutron.log"
& $CONVERTER --dump-header-file-output --dump-header-file-input --target mcxn94x --input $INPUT --output $OUTPUT *> $LOG
if ($LASTEXITCODE -eq 0) {
    Write-Host "OK: G05_add123_to_red"
} else {
    Write-Host "FAILED: G05_add123_to_red"
}

Write-Host "===== Convert 16: seg16_red_to_s1dw ====="
$INPUT = Join-Path $WORKDIR "seg16_red_to_s1dw_int8.tflite"
$OUTPUT = Join-Path $WORKDIR "seg16_red_to_s1dw_int8_npu.tflite"
$LOG = Join-Path $LOGDIR "seg16_red_to_s1dw_int8_neutron.log"
& $CONVERTER --dump-header-file-output --dump-header-file-input --target mcxn94x --input $INPUT --output $OUTPUT *> $LOG
if ($LASTEXITCODE -eq 0) {
    Write-Host "OK: seg16_red_to_s1dw"
} else {
    Write-Host "FAILED: seg16_red_to_s1dw"
}

Write-Host "===== Convert 17: seg17_s1dw_to_s1 ====="
$INPUT = Join-Path $WORKDIR "seg17_s1dw_to_s1_int8.tflite"
$OUTPUT = Join-Path $WORKDIR "seg17_s1dw_to_s1_int8_npu.tflite"
$LOG = Join-Path $LOGDIR "seg17_s1dw_to_s1_int8_neutron.log"
& $CONVERTER --dump-header-file-output --dump-header-file-input --target mcxn94x --input $INPUT --output $OUTPUT *> $LOG
if ($LASTEXITCODE -eq 0) {
    Write-Host "OK: seg17_s1dw_to_s1"
} else {
    Write-Host "FAILED: seg17_s1dw_to_s1"
}

Write-Host "===== Convert 18: seg18_s1_to_o1 ====="
$INPUT = Join-Path $WORKDIR "seg18_s1_to_o1_int8.tflite"
$OUTPUT = Join-Path $WORKDIR "seg18_s1_to_o1_int8_npu.tflite"
$LOG = Join-Path $LOGDIR "seg18_s1_to_o1_int8_neutron.log"
& $CONVERTER --dump-header-file-output --dump-header-file-input --target mcxn94x --input $INPUT --output $OUTPUT *> $LOG
if ($LASTEXITCODE -eq 0) {
    Write-Host "OK: seg18_s1_to_o1"
} else {
    Write-Host "FAILED: seg18_s1_to_o1"
}

Write-Host "===== Convert 19: seg19_red_to_s2adw ====="
$INPUT = Join-Path $WORKDIR "seg19_red_to_s2adw_int8.tflite"
$OUTPUT = Join-Path $WORKDIR "seg19_red_to_s2adw_int8_npu.tflite"
$LOG = Join-Path $LOGDIR "seg19_red_to_s2adw_int8_neutron.log"
& $CONVERTER --dump-header-file-output --dump-header-file-input --target mcxn94x --input $INPUT --output $OUTPUT *> $LOG
if ($LASTEXITCODE -eq 0) {
    Write-Host "OK: seg19_red_to_s2adw"
} else {
    Write-Host "FAILED: seg19_red_to_s2adw"
}

Write-Host "===== Convert 20: seg20_s2adw_to_s2a ====="
$INPUT = Join-Path $WORKDIR "seg20_s2adw_to_s2a_int8.tflite"
$OUTPUT = Join-Path $WORKDIR "seg20_s2adw_to_s2a_int8_npu.tflite"
$LOG = Join-Path $LOGDIR "seg20_s2adw_to_s2a_int8_neutron.log"
& $CONVERTER --dump-header-file-output --dump-header-file-input --target mcxn94x --input $INPUT --output $OUTPUT *> $LOG
if ($LASTEXITCODE -eq 0) {
    Write-Host "OK: seg20_s2adw_to_s2a"
} else {
    Write-Host "FAILED: seg20_s2adw_to_s2a"
}

Write-Host "===== Convert 21: seg21_s2a_to_s2bdw ====="
$INPUT = Join-Path $WORKDIR "seg21_s2a_to_s2bdw_int8.tflite"
$OUTPUT = Join-Path $WORKDIR "seg21_s2a_to_s2bdw_int8_npu.tflite"
$LOG = Join-Path $LOGDIR "seg21_s2a_to_s2bdw_int8_neutron.log"
& $CONVERTER --dump-header-file-output --dump-header-file-input --target mcxn94x --input $INPUT --output $OUTPUT *> $LOG
if ($LASTEXITCODE -eq 0) {
    Write-Host "OK: seg21_s2a_to_s2bdw"
} else {
    Write-Host "FAILED: seg21_s2a_to_s2bdw"
}

Write-Host "===== Convert 22: seg22_s2bdw_to_s2b ====="
$INPUT = Join-Path $WORKDIR "seg22_s2bdw_to_s2b_int8.tflite"
$OUTPUT = Join-Path $WORKDIR "seg22_s2bdw_to_s2b_int8_npu.tflite"
$LOG = Join-Path $LOGDIR "seg22_s2bdw_to_s2b_int8_neutron.log"
& $CONVERTER --dump-header-file-output --dump-header-file-input --target mcxn94x --input $INPUT --output $OUTPUT *> $LOG
if ($LASTEXITCODE -eq 0) {
    Write-Host "OK: seg22_s2bdw_to_s2b"
} else {
    Write-Host "FAILED: seg22_s2bdw_to_s2b"
}

Write-Host "===== Convert 23: seg23_s2b_to_o2 ====="
$INPUT = Join-Path $WORKDIR "seg23_s2b_to_o2_int8.tflite"
$OUTPUT = Join-Path $WORKDIR "seg23_s2b_to_o2_int8_npu.tflite"
$LOG = Join-Path $LOGDIR "seg23_s2b_to_o2_int8_neutron.log"
& $CONVERTER --dump-header-file-output --dump-header-file-input --target mcxn94x --input $INPUT --output $OUTPUT *> $LOG
if ($LASTEXITCODE -eq 0) {
    Write-Host "OK: seg23_s2b_to_o2"
} else {
    Write-Host "FAILED: seg23_s2b_to_o2"
}

Write-Host "===== Convert 24: A31_o1_o2_to_sum12 ====="
$INPUT = Join-Path $WORKDIR "A31_o1_o2_to_sum12_int8.tflite"
$OUTPUT = Join-Path $WORKDIR "A31_o1_o2_to_sum12_int8_npu.tflite"
$LOG = Join-Path $LOGDIR "A31_o1_o2_to_sum12_int8_neutron.log"
& $CONVERTER --dump-header-file-output --dump-header-file-input --target mcxn94x --input $INPUT --output $OUTPUT *> $LOG
if ($LASTEXITCODE -eq 0) {
    Write-Host "OK: A31_o1_o2_to_sum12"
} else {
    Write-Host "FAILED: A31_o1_o2_to_sum12"
}

Write-Host "===== Convert 25: seg24_red_to_s3adw ====="
$INPUT = Join-Path $WORKDIR "seg24_red_to_s3adw_int8.tflite"
$OUTPUT = Join-Path $WORKDIR "seg24_red_to_s3adw_int8_npu.tflite"
$LOG = Join-Path $LOGDIR "seg24_red_to_s3adw_int8_neutron.log"
& $CONVERTER --dump-header-file-output --dump-header-file-input --target mcxn94x --input $INPUT --output $OUTPUT *> $LOG
if ($LASTEXITCODE -eq 0) {
    Write-Host "OK: seg24_red_to_s3adw"
} else {
    Write-Host "FAILED: seg24_red_to_s3adw"
}

Write-Host "===== Convert 26: seg25_s3adw_to_s3a ====="
$INPUT = Join-Path $WORKDIR "seg25_s3adw_to_s3a_int8.tflite"
$OUTPUT = Join-Path $WORKDIR "seg25_s3adw_to_s3a_int8_npu.tflite"
$LOG = Join-Path $LOGDIR "seg25_s3adw_to_s3a_int8_neutron.log"
& $CONVERTER --dump-header-file-output --dump-header-file-input --target mcxn94x --input $INPUT --output $OUTPUT *> $LOG
if ($LASTEXITCODE -eq 0) {
    Write-Host "OK: seg25_s3adw_to_s3a"
} else {
    Write-Host "FAILED: seg25_s3adw_to_s3a"
}

Write-Host "===== Convert 27: seg26_s3a_to_s3bdw ====="
$INPUT = Join-Path $WORKDIR "seg26_s3a_to_s3bdw_int8.tflite"
$OUTPUT = Join-Path $WORKDIR "seg26_s3a_to_s3bdw_int8_npu.tflite"
$LOG = Join-Path $LOGDIR "seg26_s3a_to_s3bdw_int8_neutron.log"
& $CONVERTER --dump-header-file-output --dump-header-file-input --target mcxn94x --input $INPUT --output $OUTPUT *> $LOG
if ($LASTEXITCODE -eq 0) {
    Write-Host "OK: seg26_s3a_to_s3bdw"
} else {
    Write-Host "FAILED: seg26_s3a_to_s3bdw"
}

Write-Host "===== Convert 28: seg27_s3bdw_to_s3b ====="
$INPUT = Join-Path $WORKDIR "seg27_s3bdw_to_s3b_int8.tflite"
$OUTPUT = Join-Path $WORKDIR "seg27_s3bdw_to_s3b_int8_npu.tflite"
$LOG = Join-Path $LOGDIR "seg27_s3bdw_to_s3b_int8_neutron.log"
& $CONVERTER --dump-header-file-output --dump-header-file-input --target mcxn94x --input $INPUT --output $OUTPUT *> $LOG
if ($LASTEXITCODE -eq 0) {
    Write-Host "OK: seg27_s3bdw_to_s3b"
} else {
    Write-Host "FAILED: seg27_s3bdw_to_s3b"
}

Write-Host "===== Convert 29: seg28_s3b_to_s3cdw ====="
$INPUT = Join-Path $WORKDIR "seg28_s3b_to_s3cdw_int8.tflite"
$OUTPUT = Join-Path $WORKDIR "seg28_s3b_to_s3cdw_int8_npu.tflite"
$LOG = Join-Path $LOGDIR "seg28_s3b_to_s3cdw_int8_neutron.log"
& $CONVERTER --dump-header-file-output --dump-header-file-input --target mcxn94x --input $INPUT --output $OUTPUT *> $LOG
if ($LASTEXITCODE -eq 0) {
    Write-Host "OK: seg28_s3b_to_s3cdw"
} else {
    Write-Host "FAILED: seg28_s3b_to_s3cdw"
}

Write-Host "===== Convert 30: seg29_s3cdw_to_s3c ====="
$INPUT = Join-Path $WORKDIR "seg29_s3cdw_to_s3c_int8.tflite"
$OUTPUT = Join-Path $WORKDIR "seg29_s3cdw_to_s3c_int8_npu.tflite"
$LOG = Join-Path $LOGDIR "seg29_s3cdw_to_s3c_int8_neutron.log"
& $CONVERTER --dump-header-file-output --dump-header-file-input --target mcxn94x --input $INPUT --output $OUTPUT *> $LOG
if ($LASTEXITCODE -eq 0) {
    Write-Host "OK: seg29_s3cdw_to_s3c"
} else {
    Write-Host "FAILED: seg29_s3cdw_to_s3c"
}

Write-Host "===== Convert 31: seg30_s3c_to_o3 ====="
$INPUT = Join-Path $WORKDIR "seg30_s3c_to_o3_int8.tflite"
$OUTPUT = Join-Path $WORKDIR "seg30_s3c_to_o3_int8_npu.tflite"
$LOG = Join-Path $LOGDIR "seg30_s3c_to_o3_int8_neutron.log"
& $CONVERTER --dump-header-file-output --dump-header-file-input --target mcxn94x --input $INPUT --output $OUTPUT *> $LOG
if ($LASTEXITCODE -eq 0) {
    Write-Host "OK: seg30_s3c_to_o3"
} else {
    Write-Host "FAILED: seg30_s3c_to_o3"
}

Write-Host "===== Convert 32: A32_sum12_o3_to_sum123 ====="
$INPUT = Join-Path $WORKDIR "A32_sum12_o3_to_sum123_int8.tflite"
$OUTPUT = Join-Path $WORKDIR "A32_sum12_o3_to_sum123_int8_npu.tflite"
$LOG = Join-Path $LOGDIR "A32_sum12_o3_to_sum123_int8_neutron.log"
& $CONVERTER --dump-header-file-output --dump-header-file-input --target mcxn94x --input $INPUT --output $OUTPUT *> $LOG
if ($LASTEXITCODE -eq 0) {
    Write-Host "OK: A32_sum12_o3_to_sum123"
} else {
    Write-Host "FAILED: A32_sum12_o3_to_sum123"
}

Write-Host "===== Convert 33: A33_red_sum123_to_sppadd ====="
$INPUT = Join-Path $WORKDIR "A33_red_sum123_to_sppadd_int8.tflite"
$OUTPUT = Join-Path $WORKDIR "A33_red_sum123_to_sppadd_int8_npu.tflite"
$LOG = Join-Path $LOGDIR "A33_red_sum123_to_sppadd_int8_neutron.log"
& $CONVERTER --dump-header-file-output --dump-header-file-input --target mcxn94x --input $INPUT --output $OUTPUT *> $LOG
if ($LASTEXITCODE -eq 0) {
    Write-Host "OK: A33_red_sum123_to_sppadd"
} else {
    Write-Host "FAILED: A33_red_sum123_to_sppadd"
}

Write-Host "===== Convert 34: G09_sppadd_to_out ====="
$INPUT = Join-Path $WORKDIR "G09_sppadd_to_out_int8.tflite"
$OUTPUT = Join-Path $WORKDIR "G09_sppadd_to_out_int8_npu.tflite"
$LOG = Join-Path $LOGDIR "G09_sppadd_to_out_int8_neutron.log"
& $CONVERTER --dump-header-file-output --dump-header-file-input --target mcxn94x --input $INPUT --output $OUTPUT *> $LOG
if ($LASTEXITCODE -eq 0) {
    Write-Host "OK: G09_sppadd_to_out"
} else {
    Write-Host "FAILED: G09_sppadd_to_out"
}

Write-Host "Done. Zip the whole folder and upload back to Colab."
Read-Host "Press Enter to exit"