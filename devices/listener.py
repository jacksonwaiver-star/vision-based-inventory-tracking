#!/usr/bin/env python3
"""Listen for Shelly BLU Button Tough 1 ZB presses using Bluetooth LE."""

import argparse
import asyncio
import re
import sys
import time
from pathlib import Path

BTHOME_UUID = "0000fcd2-0000-1000-8000-00805f9b34fb"
SINGLE_PRESS = 0x01

# BTHome v2 object IDs and the length of their values in bytes.
OBJECT_LENGTHS = {0x00: 1, 0x01: 1, 0x3A: 1, 0xF0: 2, 0xF1: 4, 0xF2: 3}


def decode_button(data):
    """Return (packet_id, event), or None for unsupported/no-event data."""
    if not data or (data[0] >> 5) != 2 or (data[0] & 1):
        return None  # Unsupported version or encrypted packet.

    packet_id = None
    event = None
    i = 1
    while i < len(data):
        object_id = data[i]
        size = OBJECT_LENGTHS.get(object_id)
        i += 1
        if size is None or i + size > len(data):
            return None  # Unknown object or truncated data.
        if object_id == 0x00:
            packet_id = data[i]
        elif object_id == 0x3A:
            event = data[i]
        i += size

    # A packet ID is optional in BTHome.
    return (packet_id, event) if event is not None else None


class PressFilter:
    """Ignore repeat advertisements for the same physical button press."""

    def __init__(self):
        self.recent_packets = {}
        self.last_event = None
        self.last_time = float("-inf")

    def is_new(self, packet_id, event, now):
        if packet_id is not None:
            # Repeated broadcasts can arrive after a different press.
            # The one-byte packet ID eventually wraps or resets.
            if now - self.recent_packets.get(packet_id, float("-inf")) < 30:
                return False
            self.recent_packets[packet_id] = now
        elif event == self.last_event and now - self.last_time < 1.6:
            # Fallback for devices that omit the optional packet ID.
            # Shelly advertises a button event for about 1.5 seconds.
            return False

        self.last_event = event
        self.last_time = now
        return True


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--discover", action="store_true", help="Display nearby BTHome devices and packets")
    modes.add_argument("--test", action="store_true", help="Print single presses without starting the camera")
    parser.add_argument("--address", help="Shelly button MAC address, e.g. AA:BB:CC:DD:EE:FF")
    parser.add_argument("--camera", type=Path, default=Path(__file__).resolve().with_name("camera.py"),
                        help="Path to the camera script")
    args = parser.parse_args()
    if not args.discover and not args.address:
        parser.error("Supply --address AA:BB:CC:DD:EE:FF or use --discover")
    if args.address and not re.fullmatch(r"(?:[0-9a-fA-F]{2}:){5}[0-9a-fA-F]{2}", args.address):
        parser.error("Use a Bluetooth MAC address in AA:BB:CC:DD:EE:FF format")
    if args.address:
        args.address = args.address.upper()
    args.camera = args.camera.expanduser().resolve()
    if not (args.discover or args.test) and not args.camera.is_file():
        parser.error(f"Camera script not found: {args.camera}")
    return args


async def main(args):
    from bleak import BleakScanner

    press_filter = PressFilter()
    pending = asyncio.Queue(maxsize=10)

    async def take_picture():
        print("Single press detected. Starting camera...", flush=True)
        try:
            process = await asyncio.create_subprocess_exec(
                sys.executable, str(args.camera), cwd=str(args.camera.parent)
            )
            exit_code = await process.wait()
            if exit_code == 0:
                print("Camera script completed.", flush=True)
            else:
                print(f"Camera script failed (exit {exit_code}).", flush=True)
        except Exception as exc:
            print(f"Could not run camera script: {exc}", flush=True)

    def on_advertisement(device, advertisement):
        if args.address and device.address.upper() != args.address:
            return

        data = advertisement.service_data.get(BTHOME_UUID)
        if not data:
            return

        decoded = decode_button(data)
        encrypted = (data[0] >> 5) == 2 and bool(data[0] & 1)

        if args.discover:
            name = advertisement.local_name or device.name or "(unnamed)"
            detail = f"decoded={decoded}" if not encrypted else "encrypted"
            print(f"{device.address} {name} data={data.hex()} {detail}", flush=True)
            return

        if encrypted:
            return  # Test/camera modes accept only unencrypted button data.

        if decoded is None:
            return

        packet_id, event = decoded
        if not press_filter.is_new(packet_id, event, time.monotonic()):
            return
        if event != SINGLE_PRESS:
            return

        if args.test:
            print("Single press detected (test mode).", flush=True)
            return

        try:
            pending.put_nowait(packet_id)
        except asyncio.QueueFull:
            print("Camera queue full, skipping press.", flush=True)

    if args.discover:
        print("Discovering BTHome devices. Press your Shelly button.", flush=True)
    elif args.test:
        print(f"Testing {args.address}. Camera is disabled in test mode.", flush=True)
    else:
        print(f"Listening for single presses from {args.address}.", flush=True)

    async with BleakScanner(detection_callback=on_advertisement):
        while True:
            await pending.get()
            await take_picture()
            pending.task_done()


if __name__ == "__main__":
    try:
        asyncio.run(main(parse_args()))
    except KeyboardInterrupt:
        pass
