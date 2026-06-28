"""Measure USB CDC throughput against the ESP32-S3 bench firmware.

Usage: python usb_throughput.py [PORT] [MB]
  PORT defaults to COM8 (the native-USB CDC port).
  MB   total transfer size per direction (default 2).

Reports both directions; the device-side number (measured with micros()) is
authoritative. RX (PC->device) is the one that gates ROI update rate.
"""
import struct
import sys
import time

import serial

port = sys.argv[1] if len(sys.argv) > 1 else "COM8"
N = int(float(sys.argv[2]) * 1024 * 1024) if len(sys.argv) > 2 else 2 * 1024 * 1024

s = serial.Serial(port, timeout=10)  # baud is irrelevant over USB CDC
time.sleep(0.5)
s.reset_input_buffer()
s.reset_output_buffer()


def parse_dev(line):
    # "RES RX 2097152 2100000" -> (n, us)
    p = line.split()
    if len(p) == 4 and p[0] == "RES":
        return int(p[2]), int(p[3])
    return None, None


def bench_tx():
    s.reset_input_buffer()
    s.write(b"T" + struct.pack("<I", N))
    s.flush()
    got = 0
    first = None
    while got < N:
        chunk = s.read(min(65536, N - got))
        if not chunk:
            break
        if first is None:
            first = time.time()
        got += len(chunk)
    t1 = time.time()
    line = s.readline().decode("ascii", "replace").strip()
    n, us = parse_dev(line)
    host = got / (t1 - first) / 1e6 if first else 0
    dev = (n / us) if us else 0  # bytes/us == MB/s
    print(f"[TX dev->PC] host {got}B {host:5.2f} MB/s | dev {dev:5.2f} MB/s  ({line})")


def bench_rx():
    s.reset_input_buffer()
    payload = bytes((i & 0xFF) for i in range(65536))
    s.write(b"R" + struct.pack("<I", N))
    s.flush()
    sent = 0
    t0 = time.time()
    while sent < N:
        chunk = min(len(payload), N - sent)
        s.write(payload[:chunk])
        sent += chunk
    s.flush()
    t1 = time.time()
    line = s.readline().decode("ascii", "replace").strip()
    n, us = parse_dev(line)
    host = sent / (t1 - t0) / 1e6
    dev = (n / us) if us else 0
    print(f"[RX PC->dev] host {sent}B {host:5.2f} MB/s | dev {dev:5.2f} MB/s  ({line})")


print(f"Port {port}, {N} bytes per direction")
bench_tx()
time.sleep(0.3)
bench_rx()
s.close()
