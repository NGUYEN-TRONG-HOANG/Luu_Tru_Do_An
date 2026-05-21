#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
run_frdm_mcxn947_dataset_eval.py

Host-side script for FRDM-MCXN947 static-image dataset evaluation.

Pipeline:
  Laptop:
    - Read manifest.csv
    - Read prepared input tensor .bin files:
        input_int8_bgr_160x128/*.bin
        shape = [128,160,3]
        dtype = int8
        size  = 61440 bytes
    - Send each input tensor to FRDM-MCXN947 over USB CDC

  FRDM-MCXN947:
    - Receive input tensor
    - Copy directly into TFLM input tensor
    - Invoke Neutron NPU model
    - Return raw output tensor:
        shape = [16,20,8]
        dtype = int8
        size  = 2560 bytes

  Laptop:
    - Save raw board outputs to:
        board_outputs_frdm_mcxn947/raw_outputs_int8_16x20x8/*.bin
    - Save board_output_stats.csv
    - Save board_run_info.json
    - Create board_outputs_frdm_mcxn947.zip for upload to Colab

Expected firmware protocol:
  Request header, little-endian:
    <IIII
    magic       = 0x3158434D  # "MCX1"
    image_id    = uint32
    input_len   = 61440
    input_crc32 = crc32(input_payload)

  ACK header, little-endian:
    <II
    magic  = 0x4B43414D  # "MACK"
    status = 0 if OK

  Response header, little-endian:
    <IIIIIII
    magic        = 0x5258434D  # "MCXR"
    image_id     = uint32
    status       = uint32
    invoke_us    = uint32
    output_len   = 2560 if OK
    output_crc32 = crc32(output_payload)
    arena_used   = uint32

Usage examples:

  Test 1 image:
    python run_frdm_mcxn947_dataset_eval.py --port COM9 --eval-root "D:\\MCX_Eval\\voc_person_eval_1000_easy_medium_160x128" --max-images 1

  Test 5 images:
    python run_frdm_mcxn947_dataset_eval.py --port COM9 --eval-root "D:\\MCX_Eval\\voc_person_eval_1000_easy_medium_160x128" --max-images 5

  Run all 1000 images:
    python run_frdm_mcxn947_dataset_eval.py --port COM9 --eval-root "D:\\MCX_Eval\\voc_person_eval_1000_easy_medium_160x128"
"""

import argparse
import json
import struct
import sys
import time
import zlib
import zipfile
from pathlib import Path

import pandas as pd
import serial
from tqdm import tqdm


# ============================================================
# Protocol constants
# ============================================================

MCX_REQ_MAGIC = 0x3158434D  # little-endian bytes: M C X 1
MCX_ACK_MAGIC = 0x4B43414D  # little-endian bytes: M A C K
MCX_RSP_MAGIC = 0x5258434D  # little-endian bytes: M C X R

STATUS = {
    0: "OK",
    1: "BAD_MAGIC",
    2: "BAD_INPUT_SIZE",
    3: "BAD_INPUT_CRC",
    4: "INVOKE_FAIL",
    5: "BAD_TENSOR",
}

INPUT_H = 128
INPUT_W = 160
INPUT_C = 3

OUTPUT_H = 16
OUTPUT_W = 20
OUTPUT_C = 8

INPUT_BYTES = INPUT_H * INPUT_W * INPUT_C       # 61440
OUTPUT_BYTES = OUTPUT_H * OUTPUT_W * OUTPUT_C   # 2560

REQ_STRUCT = struct.Struct("<IIII")
ACK_STRUCT = struct.Struct("<II")
RSP_STRUCT = struct.Struct("<IIIIIII")


# ============================================================
# Utility functions
# ============================================================

def crc32_u32(data: bytes) -> int:
    return zlib.crc32(data) & 0xFFFFFFFF


def crc32_hex(data: bytes) -> str:
    return f"{crc32_u32(data):08x}"


def read_exact(ser: serial.Serial, n: int, timeout_s: float = 20.0) -> bytes:
    """
    Read exactly n bytes from serial port.
    Raise TimeoutError if not enough data arrives.
    """
    deadline = time.time() + timeout_s
    chunks = []
    total = 0

    while total < n:
        if time.time() > deadline:
            raise TimeoutError(f"Timeout reading {n} bytes, got {total}")

        chunk = ser.read(n - total)

        if chunk:
            chunks.append(chunk)
            total += len(chunk)

    return b"".join(chunks)


def write_all_chunked(
    ser: serial.Serial,
    data: bytes,
    chunk_size: int = 4096,
    tiny_delay_s: float = 0.0,
) -> None:
    """
    Write all bytes to serial port in chunks.
    Chunking is safer for USB CDC than one huge write on some systems.
    """
    offset = 0
    total = len(data)

    while offset < total:
        chunk = data[offset:offset + chunk_size]
        written = ser.write(chunk)
        ser.flush()

        if written is None:
            written = len(chunk)

        if written <= 0:
            raise RuntimeError("Serial write returned 0 bytes.")

        offset += written

        if tiny_delay_s > 0:
            time.sleep(tiny_delay_s)


def wait_ack(ser: serial.Serial, timeout_s: float = 10.0) -> int:
    """
    Wait for ACK packet.
    Return status.
    """
    raw = read_exact(ser, ACK_STRUCT.size, timeout_s=timeout_s)
    magic, status = ACK_STRUCT.unpack(raw)

    if magic != MCX_ACK_MAGIC:
        raw_hex = raw.hex(" ")
        raise RuntimeError(
            f"Bad ACK magic: 0x{magic:08X}, raw={raw_hex}"
        )

    return status


def ensure_eval_dataset(eval_root: Path) -> pd.DataFrame:
    """
    Validate eval dataset folder and load manifest.
    """
    manifest_path = eval_root / "manifest.csv"
    input_dir = eval_root / "input_int8_bgr_160x128"

    if not eval_root.exists():
        raise FileNotFoundError(f"Eval root not found: {eval_root}")

    if not manifest_path.exists():
        raise FileNotFoundError(f"manifest.csv not found: {manifest_path}")

    if not input_dir.exists():
        raise FileNotFoundError(
            f"Input tensor folder not found: {input_dir}\n"
            "Expected folder: input_int8_bgr_160x128/*.bin"
        )

    manifest = pd.read_csv(manifest_path)

    required_cols = ["out_stem"]
    for col in required_cols:
        if col not in manifest.columns:
            raise RuntimeError(f"manifest.csv missing column: {col}")

    if "eval_index" not in manifest.columns:
        print("[WARN] manifest.csv has no eval_index column. Using row index.")
        manifest["eval_index"] = list(range(len(manifest)))

    print("===== Dataset check =====")
    print("Eval root :", eval_root)
    print("Manifest  :", manifest_path)
    print("Rows      :", len(manifest))
    print("Input dir :", input_dir)

    bin_count = len(list(input_dir.glob("*.bin")))
    print("Input .bin count:", bin_count)

    if bin_count == 0:
        raise RuntimeError("No input .bin files found.")

    return manifest


def resolve_input_bin(eval_root: Path, row) -> Path:
    """
    Resolve input .bin path.

    The manifest may contain Colab absolute paths that do not exist on Windows.
    Therefore we use:
      1. row.input_bin if it exists
      2. eval_root/input_int8_bgr_160x128/{out_stem}.bin
    """
    out_stem = str(row.out_stem)

    if hasattr(row, "input_bin"):
        p = Path(str(row.input_bin))
        if p.exists():
            return p

    fallback = eval_root / "input_int8_bgr_160x128" / f"{out_stem}.bin"

    if fallback.exists():
        return fallback

    raise FileNotFoundError(
        f"Cannot find input bin for {out_stem}\n"
        f"Fallback path: {fallback}"
    )


def send_one_image(
    ser: serial.Serial,
    image_id: int,
    input_path: Path,
    serial_timeout_s: float = 30.0,
    write_chunk_size: int = 4096,
) -> dict:
    """
    Send one input tensor to board and receive raw output tensor.
    """
    payload = input_path.read_bytes()

    if len(payload) != INPUT_BYTES:
        raise ValueError(
            f"Wrong input size: {input_path}\n"
            f"Expected {INPUT_BYTES} bytes, got {len(payload)} bytes"
        )

    input_crc = crc32_u32(payload)

    req = REQ_STRUCT.pack(
        MCX_REQ_MAGIC,
        int(image_id),
        INPUT_BYTES,
        input_crc,
    )

    # 1. Send request header first
    write_all_chunked(
        ser,
        req,
        chunk_size=len(req),
    )

    # 2. Wait board ACK before sending payload.
    # This prevents header and payload from being merged into one unreadable stream.
    ack_status = wait_ack(ser, timeout_s=serial_timeout_s)

    if ack_status != 0:
        return {
            "image_id": int(image_id),
            "status": int(ack_status),
            "status_name": STATUS.get(int(ack_status), "UNKNOWN_ACK_ERROR"),
            "invoke_us": 0,
            "output_len": 0,
            "input_crc32": f"{input_crc:08x}",
            "output_crc32": "00000000",
            "arena_used": 0,
            "output_bytes": b"",
            "error": f"Board rejected header with ACK status {ack_status}",
        }

    # 3. Send input payload
    write_all_chunked(
        ser,
        payload,
        chunk_size=write_chunk_size,
    )

    # 4. Receive response header
    rsp_raw = read_exact(
        ser,
        RSP_STRUCT.size,
        timeout_s=serial_timeout_s,
    )

    magic, rsp_image_id, status, invoke_us, output_len, output_crc, arena_used = RSP_STRUCT.unpack(rsp_raw)

    if magic != MCX_RSP_MAGIC:
        raw_hex = rsp_raw.hex(" ")
        raise RuntimeError(
            f"Bad response magic: 0x{magic:08X}, raw={raw_hex}"
        )

    if int(rsp_image_id) != int(image_id):
        raise RuntimeError(
            f"Image ID mismatch: sent={image_id}, got={rsp_image_id}"
        )

    output = b""

    if status == 0:
        if output_len != OUTPUT_BYTES:
            raise RuntimeError(
                f"Wrong output len for image_id={image_id}: "
                f"expected {OUTPUT_BYTES}, got {output_len}"
            )

        # 5. Receive output payload
        output = read_exact(
            ser,
            output_len,
            timeout_s=serial_timeout_s,
        )

        got_crc = crc32_u32(output)

        if got_crc != output_crc:
            raise RuntimeError(
                f"Output CRC mismatch for image_id={image_id}: "
                f"board=0x{output_crc:08X}, host=0x{got_crc:08X}"
            )

    return {
        "image_id": int(image_id),
        "status": int(status),
        "status_name": STATUS.get(int(status), "UNKNOWN"),
        "invoke_us": int(invoke_us),
        "output_len": int(output_len),
        "input_crc32": f"{input_crc:08x}",
        "output_crc32": f"{int(output_crc):08x}",
        "arena_used": int(arena_used),
        "output_bytes": output,
        "error": "",
    }


def create_zip_from_folder(source_folder: Path, zip_path: Path, arc_root: Path) -> None:
    """
    Zip source_folder recursively.
    Store paths relative to arc_root.
    """
    if zip_path.exists():
        zip_path.unlink()

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in source_folder.rglob("*"):
            if p.is_file():
                zf.write(p, p.relative_to(arc_root))


def print_stats_summary(stats_df: pd.DataFrame) -> None:
    print("\n===== Status counts =====")
    if "status_name" in stats_df.columns:
        print(stats_df["status_name"].value_counts())
    else:
        print("No status_name column.")

    ok_df = stats_df[stats_df["status"] == 0] if "status" in stats_df.columns else pd.DataFrame()

    if len(ok_df) > 0:
        print("\n===== Invoke time ms =====")
        print(ok_df["invoke_ms"].describe())

        print("\n===== Output length =====")
        print(ok_df["output_len"].value_counts())

        if "arena_used" in ok_df.columns:
            print("\n===== Arena used =====")
            print(ok_df["arena_used"].value_counts().head())

    else:
        print("\nNo OK result.")


# ============================================================
# Main
# ============================================================

def main() -> int:
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--port",
        required=True,
        help="USB CDC COM port, for example COM9 or /dev/ttyACM0",
    )

    ap.add_argument(
        "--baud",
        type=int,
        default=115200,
        help="Baudrate. USB CDC ignores it mostly, but pyserial needs a value.",
    )

    ap.add_argument(
        "--eval-root",
        required=True,
        help="Path to voc_person_eval_1000_easy_medium_160x128 folder.",
    )

    ap.add_argument(
        "--max-images",
        type=int,
        default=0,
        help="Run only first N images. 0 means run all images.",
    )

    ap.add_argument(
        "--start-index",
        type=int,
        default=0,
        help="Start from this row index in manifest after optional slicing.",
    )

    ap.add_argument(
        "--timeout",
        type=float,
        default=30.0,
        help="Serial read timeout per packet in seconds.",
    )

    ap.add_argument(
        "--write-chunk-size",
        type=int,
        default=4096,
        help="Serial write chunk size in bytes.",
    )

    ap.add_argument(
        "--clean-output",
        action="store_true",
        help="Delete previous board_outputs_frdm_mcxn947 folder before run.",
    )

    ap.add_argument(
        "--no-zip",
        action="store_true",
        help="Do not create board_outputs_frdm_mcxn947.zip after run.",
    )

    args = ap.parse_args()

    eval_root = Path(args.eval_root)
    manifest = ensure_eval_dataset(eval_root)

    if args.start_index < 0:
        raise ValueError("--start-index must be >= 0")

    if args.start_index > 0:
        manifest = manifest.iloc[args.start_index:].copy()

    if args.max_images > 0:
        manifest = manifest.iloc[:args.max_images].copy()

    if len(manifest) == 0:
        raise RuntimeError("No images selected to run.")

    out_root = eval_root / "board_outputs_frdm_mcxn947"
    raw_dir = out_root / "raw_outputs_int8_16x20x8"

    if args.clean_output and out_root.exists():
        print(f"[INFO] Removing old output folder: {out_root}")
        import shutil
        shutil.rmtree(out_root)

    out_root.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)

    print("\n===== Run config =====")
    print("Port             :", args.port)
    print("Baud             :", args.baud)
    print("Selected images  :", len(manifest))
    print("Output root      :", out_root)
    print("Raw output dir   :", raw_dir)
    print("Input bytes/img  :", INPUT_BYTES)
    print("Output bytes/img :", OUTPUT_BYTES)
    print("Timeout s        :", args.timeout)
    print("Write chunk size :", args.write_chunk_size)

    run_info = {
        "port": args.port,
        "baud": args.baud,
        "eval_root": str(eval_root),
        "num_selected_images": int(len(manifest)),
        "max_images_arg": int(args.max_images),
        "start_index_arg": int(args.start_index),
        "input_shape": [1, INPUT_H, INPUT_W, INPUT_C],
        "input_dtype": "int8",
        "input_bytes": INPUT_BYTES,
        "output_shape": [1, OUTPUT_H, OUTPUT_W, OUTPUT_C],
        "output_dtype": "int8",
        "output_bytes": OUTPUT_BYTES,
        "protocol": {
            "request": "<IIII: magic, image_id, input_len, input_crc32",
            "ack": "<II: magic, status",
            "response": "<IIIIIII: magic, image_id, status, invoke_us, output_len, output_crc32, arena_used",
            "req_magic": f"0x{MCX_REQ_MAGIC:08X}",
            "ack_magic": f"0x{MCX_ACK_MAGIC:08X}",
            "rsp_magic": f"0x{MCX_RSP_MAGIC:08X}",
        },
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    stats = []
    t_all0 = time.time()

    print("\n[OPEN SERIAL]", args.port)

    try:
        with serial.Serial(
            port=args.port,
            baudrate=args.baud,
            timeout=0.05,
            write_timeout=args.timeout,
        ) as ser:
            # Give USB CDC time after opening port.
            time.sleep(2.0)

            ser.reset_input_buffer()
            ser.reset_output_buffer()

            for row in tqdm(
                manifest.itertuples(index=False),
                total=len(manifest),
                desc="FRDM-MCXN947 inference",
            ):
                image_id = int(row.eval_index)
                out_stem = str(row.out_stem)
                input_path = resolve_input_bin(eval_root, row)

                t0 = time.time()

                result = send_one_image(
                    ser=ser,
                    image_id=image_id,
                    input_path=input_path,
                    serial_timeout_s=args.timeout,
                    write_chunk_size=args.write_chunk_size,
                )

                t1 = time.time()

                out_path = raw_dir / f"{out_stem}.bin"

                if result["status"] == 0:
                    out_path.write_bytes(result["output_bytes"])

                    if out_path.stat().st_size != OUTPUT_BYTES:
                        raise RuntimeError(
                            f"Bad written output size: {out_path}, "
                            f"size={out_path.stat().st_size}"
                        )

                stats.append({
                    "eval_index": image_id,
                    "out_stem": out_stem,
                    "input_bin": str(input_path),
                    "raw_output_bin": str(out_path) if result["status"] == 0 else "",
                    "status": int(result["status"]),
                    "status_name": result["status_name"],
                    "invoke_us": int(result["invoke_us"]),
                    "invoke_ms": float(result["invoke_us"]) / 1000.0,
                    "roundtrip_ms": float((t1 - t0) * 1000.0),
                    "output_len": int(result["output_len"]),
                    "input_crc32": result["input_crc32"],
                    "output_crc32": result["output_crc32"],
                    "arena_used": int(result["arena_used"]),
                    "error": result.get("error", ""),
                })

                if result["status"] != 0:
                    print(
                        f"\n[WARN] image_id={image_id}, stem={out_stem}, "
                        f"status={result['status']} {result['status_name']}, "
                        f"error={result.get('error', '')}"
                    )

    except KeyboardInterrupt:
        print("\n[INTERRUPTED] User stopped the run.")
    except Exception as e:
        print("\n[ERROR]", repr(e))
        if len(stats) > 0:
            print("[INFO] Saving partial results before exit...")
        else:
            raise

    t_all1 = time.time()

    stats_df = pd.DataFrame(stats)

    stats_csv = out_root / "board_output_stats.csv"
    stats_df.to_csv(stats_csv, index=False)

    run_info["elapsed_sec"] = float(t_all1 - t_all0)
    run_info["num_completed_records"] = int(len(stats_df))
    run_info["num_ok"] = int((stats_df["status"] == 0).sum()) if len(stats_df) else 0
    run_info["num_failed"] = int((stats_df["status"] != 0).sum()) if len(stats_df) else 0

    run_info_path = out_root / "board_run_info.json"
    run_info_path.write_text(
        json.dumps(run_info, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n===== Saved files =====")
    print("Stats CSV :", stats_csv)
    print("Run info  :", run_info_path)
    print("Raw dir   :", raw_dir)

    if len(stats_df) > 0:
        print_stats_summary(stats_df)

    # Create zip for Colab upload
    if not args.no_zip:
        zip_path = eval_root / "board_outputs_frdm_mcxn947.zip"
        create_zip_from_folder(out_root, zip_path, eval_root)

        print("\nZIP:", zip_path)
        print("ZIP size MB:", zip_path.stat().st_size / 1024 / 1024)

    # Final sanity check
    ok_outputs = list(raw_dir.glob("*.bin"))
    print("\n===== Output files =====")
    print("Raw output .bin count:", len(ok_outputs))

    if len(ok_outputs) > 0:
        sizes = {}
        for p in ok_outputs[:20]:
            sizes[p.stat().st_size] = sizes.get(p.stat().st_size, 0) + 1

        print("First 20 output size distribution:", sizes)

    print("\n[DONE]")

    return 0


if __name__ == "__main__":
    sys.exit(main())