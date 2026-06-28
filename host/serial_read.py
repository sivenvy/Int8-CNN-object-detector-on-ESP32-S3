"""Read serial output from the ESP32-S3 for a few seconds, then exit.

Usage: python serial_read.py [PORT] [SECONDS]
Toggles DTR/RTS to reset the board so we capture the boot banner.
"""
import sys
import time
import serial

port = sys.argv[1] if len(sys.argv) > 1 else "COM4"
secs = float(sys.argv[2]) if len(sys.argv) > 2 else 6.0

s = serial.Serial(port, 115200, timeout=1)
time.sleep(0.2)
# Pulse reset (EN) via RTS so we see setup() output.
s.setDTR(False)
s.setRTS(True)
time.sleep(0.12)
s.setRTS(False)
time.sleep(0.3)

deadline = time.time() + secs
while time.time() < deadline:
    line = s.readline().decode("utf-8", "replace").rstrip()
    if line:
        print(line)
s.close()
