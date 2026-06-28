"""m4_demo.py — M4 end-to-end detection demo.

Workflow:
  1. Auto-detect ESP32-S3 native USB CDC port (VID=0x303A).
  2. Generate synthetic 96×96 grayscale frames (Gaussian blob at random positions).
  3. Send each frame to ESP32-S3 with framing protocol.
  4. Receive (cx, cy, conf) result, display with OpenCV.

Protocol (PC → ESP):
  [0xA5][0x5A][0x01][ROI_ID 1B][LEN 4B LE][PAYLOAD 9216 B][CRC16 2B LE]

Protocol (ESP → PC):
  [0xA5][0x5A][0x02][ROI_ID 1B][cx 2B LE][cy 2B LE][conf 1B][CRC16 2B LE]

Usage:
  python host/m4_demo.py [--port COMx] [--fps 5] [--frames 30] [--no-gui]
"""

import argparse
import struct
import time
import math
import random

from typing import Optional, Tuple
import numpy as np
import serial
import serial.tools.list_ports

# ── CRC-16/CCITT-FALSE ────────────────────────────────────────────────────────

def crc16_ccitt(data: bytes) -> int:
    crc = 0xFFFF
    for b in data:
        crc ^= b << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
    return crc

# ── framing ───────────────────────────────────────────────────────────────────

def build_frame(roi_id: int, payload: bytes) -> bytes:
    hdr = bytes([0xA5, 0x5A, 0x01, roi_id]) + struct.pack("<I", len(payload))
    crc = crc16_ccitt(hdr + payload)
    return hdr + payload + struct.pack("<H", crc)

def parse_result(pkt: bytes):
    """Parse an 11-byte TYPE=0x02 result packet; returns (roi_id, cx, cy, conf)."""
    if len(pkt) < 11 or pkt[0] != 0xA5 or pkt[1] != 0x5A or pkt[2] != 0x02:
        return None
    exp_crc = crc16_ccitt(pkt[:9])
    got_crc  = struct.unpack_from("<H", pkt, 9)[0]
    if exp_crc != got_crc:
        return None
    roi_id = pkt[3]
    cx     = struct.unpack_from("<h", pkt, 4)[0]
    cy     = struct.unpack_from("<h", pkt, 6)[0]
    conf   = struct.unpack_from("b",  pkt, 8)[0]
    return roi_id, cx, cy, conf

def recv_result(ser: serial.Serial, timeout_s=2.0) -> Optional[Tuple]:
    """Read bytes until we find a valid result packet or timeout."""
    buf = bytearray()
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        chunk = ser.read(64)
        if chunk:
            buf.extend(chunk)
        # scan for MAGIC + TYPE=0x02
        while len(buf) >= 11:
            i = buf.find(b'\xa5\x5a\x02')
            if i < 0:
                buf = buf[-2:]  # keep tail in case magic spans chunks
                break
            if i + 11 <= len(buf):
                r = parse_result(bytes(buf[i:i+11]))
                buf = buf[i+11:]
                if r is not None:
                    return r
                buf = buf[1:]   # bad CRC — skip one byte
            else:
                break  # wait for more data
    return None

# ── synthetic image generation ────────────────────────────────────────────────

W, H = 384, 128  # detector input dimensions

def make_frame(cx_true: float, cy_true: float, noise_std=20) -> np.ndarray:
    """384×128 uint8 Gaussian blob at (cx_true, cy_true), converted to int8."""
    xs = np.arange(W, dtype=np.float32)
    ys = np.arange(H, dtype=np.float32)
    xx, yy = np.meshgrid(xs, ys)
    blob = np.exp(-((xx - cx_true)**2 + (yy - cy_true)**2) / (2 * 20.0**2))
    img = blob * 200 + np.random.normal(0, noise_std, (H, W))
    img = np.clip(img, 0, 255).astype(np.uint8)
    # Centre around 0 so the int8 representation is in [-128, 127]
    return (img.astype(np.int16) - 128).astype(np.int8)

# ── port auto-detection ───────────────────────────────────────────────────────

ESP32S3_VID = 0x303A  # Espressif native USB (TinyUSB)

def find_esp_port() -> Optional[str]:
    for p in serial.tools.list_ports.comports():
        if p.vid == ESP32S3_VID:
            return p.device
    return None

# ── heartbeat handshake ───────────────────────────────────────────────────────

def wait_for_device(ser: serial.Serial, timeout_s=10.0):
    hb = bytes([0xA5, 0x5A, 0x00, 0x00])
    hb += struct.pack("<H", crc16_ccitt(hb))
    print("Waiting for ESP32-S3 heartbeat...", end="", flush=True)
    deadline = time.monotonic() + timeout_s
    buf = bytearray()
    while time.monotonic() < deadline:
        ser.write(hb)
        chunk = ser.read(32)
        if chunk:
            buf.extend(chunk)
        i = buf.find(b'\xa5\x5a\x00')
        if i >= 0 and i + 6 <= len(buf):
            print(" connected!")
            return True
        time.sleep(0.1)
    print(" timeout.")
    return False

# ── GUI display ───────────────────────────────────────────────────────────────

def show_frame(img_int8: np.ndarray, cx_true: float, cy_true: float,
               cx_esp: int, cy_esp: int, conf: int, fps: float):
    try:
        import cv2
    except ImportError:
        return

    # Convert int8 → uint8 for display; upscale 2× for visibility
    img_u8 = (img_int8.astype(np.int16) + 128).astype(np.uint8)
    disp = cv2.cvtColor(img_u8, cv2.COLOR_GRAY2BGR)
    disp = cv2.resize(disp, (W * 2, H * 2), interpolation=cv2.INTER_NEAREST)
    sx, sy = 2.0, 2.0  # display scale factors

    # Ground-truth blob centre (green circle)
    cv2.circle(disp, (int(cx_true * sx), int(cy_true * sy)), 14, (0, 200, 0), 2)
    # ESP detection (red cross)
    ex, ey = int(cx_esp * sx), int(cy_esp * sy)
    cv2.drawMarker(disp, (ex, ey), (0, 0, 220), cv2.MARKER_CROSS, 24, 2)
    cv2.putText(disp, f"ESP: ({cx_esp},{cy_esp}) conf={conf}  {fps:.1f}fps",
                (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 220, 0), 1)
    cv2.putText(disp, "green=truth  red=ESP  input=384x128",
                (6, H * 2 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1)
    cv2.imshow("M4b — 384x128 embedded detection demo", disp)
    cv2.waitKey(1)

# ── main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port",   default=None,  help="Serial port (auto-detect if omitted)")
    ap.add_argument("--fps",    type=float, default=4.0, help="Target frame rate")
    ap.add_argument("--frames", type=int,   default=50,  help="Number of frames to send")
    ap.add_argument("--no-gui", action="store_true",     help="Disable OpenCV window")
    args = ap.parse_args()

    port = args.port or find_esp_port()
    if port is None:
        print("ESP32-S3 native USB port not found. Connect the device or use --port COMx")
        return

    print(f"Opening {port} ...")
    ser = serial.Serial(port, baudrate=115200, timeout=0.05)

    if not wait_for_device(ser):
        print("Device not responding. Is M4 firmware flashed?")
        ser.close()
        return

    rng = random.Random(0)
    period = 1.0 / args.fps
    ok_count = 0

    for frame_id in range(args.frames):
        # Moving blob: figure-8 trajectory
        t = frame_id / max(args.frames - 1, 1) * 2 * math.pi
        cx_true = W / 2 + (W / 2 - 30) * 0.7 * math.sin(t)      # full width sweep
        cy_true = H / 2 + (H / 2 - 20) * 0.7 * math.sin(2 * t)  # figure-8 in height

        img = make_frame(cx_true, cy_true)
        pkt = build_frame(frame_id & 0xFF, img.tobytes())

        t0 = time.monotonic()
        ser.write(pkt)
        result = recv_result(ser)
        elapsed = time.monotonic() - t0

        if result is None:
            print(f"frame {frame_id:03d}: NO RESPONSE")
            continue

        roi_id, cx_esp, cy_esp, conf = result
        ok_count += 1
        fps_est = 1.0 / elapsed if elapsed > 0 else 0
        print(f"frame {frame_id:03d}: truth=({cx_true:.0f},{cy_true:.0f})  "
              f"ESP=({cx_esp},{cy_esp})  conf={conf}  {elapsed*1000:.0f}ms")

        if not args.no_gui:
            show_frame(img, cx_true, cy_true, cx_esp, cy_esp, conf, fps_est)

        # Pace to target FPS
        wait = period - elapsed
        if wait > 0:
            time.sleep(wait)

    ser.close()
    print(f"\nDone: {ok_count}/{args.frames} frames received  "
          f"({ok_count/args.frames*100:.0f}% success rate)")
    try:
        import cv2
        cv2.destroyAllWindows()
    except ImportError:
        pass

if __name__ == "__main__":
    main()
