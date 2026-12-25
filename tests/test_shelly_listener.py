import asyncio
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from devices import listener


class ButtonTests(unittest.IsolatedAsyncioTestCase):
    def test_packet_reuse(self):
        presses = listener.PressFilter()
        self.assertTrue(presses.is_new(0, 1, 0))
        self.assertTrue(presses.is_new(1, 1, 1))
        self.assertFalse(presses.is_new(0, 1, 2))
        self.assertTrue(presses.is_new(0, 1, 31))

    async def test_burst(self):
        args = SimpleNamespace(address="AA:BB:CC:DD:EE:FF", camera=Path("camera.py"),
                               discover=False, test=False)
        finished = asyncio.Event()
        calls = []

        class Scanner:
            def __init__(self, detection_callback):
                self.receive = detection_callback

            async def __aenter__(self):
                for payload in ("44004d01643a01", "44004e01643a01", "44004d01643a01",
                                "44004f01643a02", "45005001643a01", "4400513a"):
                    ad = SimpleNamespace(service_data={listener.BTHOME_UUID: bytes.fromhex(payload)})
                    self.receive(args, ad)

            async def __aexit__(self, *exc):
                pass

        async def wait():
            calls.append(1)
            if len(calls) == 2:
                finished.set()
            return 0

        with patch.dict(sys.modules, bleak=SimpleNamespace(BleakScanner=Scanner)), \
                patch.object(asyncio, "create_subprocess_exec", new_callable=AsyncMock,
                             return_value=SimpleNamespace(wait=wait)):
            task = asyncio.create_task(listener.main(args))
            try:
                await asyncio.wait_for(finished.wait(), 2)
                self.assertEqual(len(calls), 2)
            finally:
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
