"""Camera + counted-pulse Pico controller (main_led_grid.cpp).

Run on the host, not on the Pico. The Sample 1 path is replayed one
waypoint at a time: the firmware's native `1` command has no per-point
serial acknowledgement and cannot wait for the host camera.
"""
import glob
import os
import queue
import re
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import serial

# SETTINGS
MOTOR_PORT = "/dev/cu.usbmodem101"  # Change if your Pico uses a different port.
BAUD_RATE = 115200
CAMERA_INDEX = 0
CAMERA_SETTLE_SECONDS = 1.0
CAMERA_FLUSH_FRAMES = 8
STARTUP_TIMEOUT = 300
MOVE_TIMEOUT = 120
LED_TIMEOUT = 10
STITCH_OUTPUT_FOLDER = "camera_test_output"
CAPTURE_ONLY_FOLDER = "captures_only"

# Match the actual constants in main_led_grid.cpp, not its old log text.
SAMPLE_1_START = (500, 500, 0)
SAMPLE_1_INCREMENT = 106
SAMPLE_1_X_INCREMENTS = 10
SAMPLE_1_Y_INCREMENTS = 10
SAMPLE_1_SECOND_GRID_X_OFFSET = -240

POSITION_PATTERN = re.compile(r"([XYZ])\s*=\s*(-?\d+)\s+pulses,\s*maximum\s*=\s*(\d+)")
PROMPT_END = "X moves first, then Y, then Z."
MOVE_COMPLETE = "Movement complete."


def choose_mode():
    print("Select capture mode:")
    print("  1 = capture + stitch")
    print("  2 = capture only (save images, no stitching)")
    while True:
        choice = input("Enter 1 or 2 (Q to quit): ").strip().lower()
        if choice in ("1", "2"):
            return choice == "1"
        if choice == "q":
            return None
        print("Invalid choice.")


def select_port():
    if os.path.exists(MOTOR_PORT):
        return MOTOR_PORT
    candidates = sorted(glob.glob("/dev/cu.usbmodem*"))
    if len(candidates) == 1:
        print(f"Configured port unavailable; using {candidates[0]}.")
        return candidates[0]
    raise RuntimeError(f"Pico port {MOTOR_PORT} not found. Available USB modem ports: "
                       f"{candidates}. Set MOTOR_PORT to the correct port.")


class MotorController:
    """Talk directly to the new firmware, in driver pulses (not ms)."""

    def __init__(self, port):
        self.position = None
        self.limits = None
        self._buffer = b""
        self.pico = serial.Serial(port, BAUD_RATE, timeout=0.2, write_timeout=2)
        try:
            time.sleep(1)
            self.pico.reset_input_buffer()
            print("Waiting for firmware calibration / synchronization...")
            # Zero relative move: safe handshake, does NOT physically home.
            self._command((0, 0, 0), timeout=STARTUP_TIMEOUT)
            print("Pico ready. Reported position:", self.position)
            print("Calibrated maximum pulses: X={}, Y={}, Z={}".format(*self.limits))
        except BaseException:
            self.close()
            raise

    def _read_line(self):
        # Keep incomplete serial lines across read timeouts.
        if b"\n" not in self._buffer:
            self._buffer += self.pico.readline()
        if b"\n" not in self._buffer:
            return None
        line, self._buffer = self._buffer.split(b"\n", 1)
        # Firmware leaves a non-newline '> ' before its next command echo.
        return line.decode("utf-8", errors="replace").strip().lstrip("> ")

    def _command(self, delta, timeout=MOVE_TIMEOUT):
        if any(abs(v) > 2147483647 for v in delta):
            raise ValueError("Pulse count exceeds firmware integer range.")
        command = ",".join(str(v) for v in delta)
        print("Sending relative pulses:", command, flush=True)
        self.pico.write((command + "\n").encode("ascii"))
        self.pico.flush()
        # No next command or camera capture until successful acknowledgement
        # and a complete, fresh position report from printPrompt().
        deadline = time.monotonic() + timeout
        completed = False
        report = {}
        while time.monotonic() < deadline:
            line = self._read_line()
            if not line:
                continue
            if line.startswith(("ERROR:", "STOP:", "Interrupted.", "Invalid format", "Invalid input")):
                raise RuntimeError(f"Pico: {line}. Scan stopped; verify position before restarting.")
            if line == MOVE_COMPLETE:
                completed = True
                report.clear()
                print("[PICO]", line, flush=True)
                continue
            if not completed:
                if "Homing" in line or "calibration" in line.lower() or "full travel" in line:
                    print("[PICO]", line, flush=True)
                continue
            match = POSITION_PATTERN.fullmatch(line)
            if match:
                axis, current, maximum = match.groups()
                report[axis] = (int(current), int(maximum))
            if line == PROMPT_END:
                if set(report) != set("XYZ"):
                    raise RuntimeError("Incomplete Pico position report; no image captured.")
                position = tuple(report[a][0] for a in "XYZ")
                limits = tuple(report[a][1] for a in "XYZ")
                if any(m <= 0 or p < 0 or p > m for p, m in zip(position, limits)):
                    raise RuntimeError("Invalid calibrated position/limits; no image captured.")
                self.position, self.limits = position, limits
                return position
        raise TimeoutError("No complete movement acknowledgement/position report from Pico. "
                           "Scan stopped. Closing serial does not stop a movement already executing.")

    def validate(self, target):
        for axis, value, maximum in zip("XYZ", target, self.limits):
            if not 0 <= value <= maximum:
                raise ValueError(f"{axis}={value} outside calibrated range 0..{maximum} pulses.")

    def move_to(self, target):
        self.validate(target)
        delta = tuple(t - p for t, p in zip(target, self.position))
        actual = self._command(delta)
        if actual != target:
            raise RuntimeError(f"Pico reports {actual}, expected {target}; no image captured.")
        return actual

    def flash_capture_led(self):
        """Flash the Pico indicator and wait until it is off again."""
        self.pico.write(b"LED\n")
        self.pico.flush()
        deadline = time.monotonic() + LED_TIMEOUT
        while time.monotonic() < deadline:
            line = self._read_line()
            if not line:
                continue
            if line == "LED complete.":
                print("[PICO] LED flash complete.", flush=True)
                return
            if line.startswith(("ERROR:", "STOP:", "Interrupted.", "Invalid format", "Invalid input")):
                raise RuntimeError(f"Pico: {line}. Image saved; LED acknowledgement failed.")
        raise TimeoutError("Image saved, but Pico did not acknowledge LED. "
                           "Check that the updated firmware is uploaded.")

    def close(self):
        self.pico.close()


def parse_target(text, limits):
    parts = text.strip().split(",")
    if len(parts) != 3:
        raise ValueError("Enter X,Y,Z in absolute pulses, or 1 for Sample 1.")
    try:
        return tuple(m if v.strip().lower() == "max" else int(v.strip())
                     for v, m in zip(parts, limits))
    except ValueError:
        raise ValueError("Each coordinate must be an integer or 'max'.") from None


def sample1_waypoints():
    """Mirror runSample1() and runSample1Grid() in the supplied firmware."""
    x, y, z = SAMPLE_1_START
    yield ("Sample 1 start", (x, y, z))
    for grid in (1, 2):
        if grid == 2:
            y = SAMPLE_1_START[1]
            yield ("Return Y to start line", (x, y, z))
            x += SAMPLE_1_SECOND_GRID_X_OFFSET
            yield ("Shift X for second grid", (x, y, z))
        for row in range(1, SAMPLE_1_Y_INCREMENTS + 1):
            dx = SAMPLE_1_INCREMENT if row % 2 else -SAMPLE_1_INCREMENT
            for col in range(1, SAMPLE_1_X_INCREMENTS + 1):
                x += dx
                yield (f"Grid {grid}, row {row}, X move {col}", (x, y, z))
            y += SAMPLE_1_INCREMENT
            yield (f"Grid {grid}, row {row}, Y move", (x, y, z))


class ImageRecorder:
    def __init__(self, stitch_enabled):
        self.stitch_enabled = stitch_enabled
        self.count = 0
        self.stitch_errors = 0
        self.worker = None
        self.images = None
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        root = STITCH_OUTPUT_FOLDER if stitch_enabled else CAPTURE_ONLY_FOLDER
        self.folder = Path(root) / stamp
        self.folder.mkdir(parents=True, exist_ok=False)
        if stitch_enabled:
            # Capture-only does not import or initialize stitch.py at all.
            from stitch import process_image, finish_stitching
            self.process_image = process_image
            self.finish_stitching = finish_stitching
            self.images = queue.Queue()
            self.worker = threading.Thread(target=self._stitch_worker)
            self.worker.start()
        print("Saving images to:", self.folder)

    def _stitch_worker(self):
        while True:
            item = self.images.get()
            try:
                if item is None:
                    return
                frame, x, y, path = item
                self.process_image(frame, x, y, path)
            except Exception as exc:
                self.stitch_errors += 1
                print("Image saved, but stitching failed:", exc, flush=True)
            finally:
                self.images.task_done()

    def capture(self, camera, position, after_save=None):
        x, y, z = position
        # Camera frames are retrieved only when the motor has stopped.
        deadline = time.monotonic() + CAMERA_SETTLE_SECONDS
        for _ in range(CAMERA_FLUSH_FRAMES):
            if not camera.grab():
                raise RuntimeError("Could not clear buffered camera frames.")
        while time.monotonic() < deadline:
            ok, frame = camera.read()
            if not ok:
                raise RuntimeError("Camera frame read failed.")
            self._preview(frame, position, "Settling - automatic capture")
        ok, frame = camera.read()
        if not ok:
            raise RuntimeError("Could not capture image.")
        path = self.folder / f"capture_{self.count + 1:03d}_x{x}_y{y}_z{z}.jpg"
        if not cv2.imwrite(str(path), frame):
            raise RuntimeError(f"Could not save image: {path}")
        self.count += 1
        print("Saved:", path, flush=True)
        if self.stitch_enabled:
            self.images.put((frame.copy(), x, y, str(path)))
        if after_save is not None:
            after_save()
        self._preview(frame, position, "Captured - Q to finish")

    @staticmethod
    def _preview(frame, position, message):
        preview = frame.copy()
        cv2.putText(preview, f"Position: {position} pulses", (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(preview, message, (20, 60), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 255, 255), 2)
        cv2.imshow("Camera Preview", preview)
        if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
            raise KeyboardInterrupt

    def close(self):
        if self.worker is not None:
            self.images.put(None)
            self.images.join()
            self.worker.join()
            if self.count and self.stitch_errors < self.count:
                self.finish_stitching()
        print("Images saved:", self.count)
        if self.stitch_enabled:
            print("Stitching exceptions:", self.stitch_errors)
        print("Image folder:", self.folder)


def main():
    motor = camera = recorder = None
    try:
        stitch_enabled = choose_mode()
        if stitch_enabled is None:
            return
        # Check camera and stitch dependency before asking for motor moves.
        camera = cv2.VideoCapture(CAMERA_INDEX)
        if not camera.isOpened():
            raise RuntimeError("Could not connect to camera.")
        recorder = ImageRecorder(stitch_enabled)
        motor = MotorController(select_port())
        print("\nEnter absolute X,Y,Z coordinates in driver pulses.")
        print("  1 = Sample 1 (two serpentine grids)")
        print("  Q = finish scan")
        print("  'max' = calibrated maximum for an individual axis")
        print("Images are captured automatically after verified movement.")
        while True:
            text = input(f"\nCurrent {motor.position}; enter X,Y,Z, 1, or Q: ").strip().lower()
            if text in ("q", "quit", "exit"):
                break
            if text == "1":
                waypoints = list(sample1_waypoints())
                try:
                    for _, target in waypoints:
                        motor.validate(target)
                except ValueError as exc:
                    print("Sample 1 rejected before moving:", exc)
                    continue
                print(f"Sample 1 contains {len(waypoints)} capture positions.")
                print("Grid is replayed by Python; LED flashes after each saved image.")
                if input("Run Sample 1? [y/N]: ").strip().lower() != "y":
                    continue
            else:
                try:
                    target = parse_target(text, motor.limits)
                    motor.validate(target)
                except ValueError as exc:
                    print("Invalid coordinate:", exc)
                    continue
                waypoints = [("Manual target", target)]
            for index, (label, target) in enumerate(waypoints, 1):
                print(f"\n[{index}/{len(waypoints)}] {label}: {target}", flush=True)
                actual = motor.move_to(target)
                recorder.capture(camera, actual, after_save=motor.flash_capture_led)
            print("Sequence complete.")
    except (KeyboardInterrupt, EOFError):
        print("\nScan cancelled. If a move was in progress, it may still finish on the Pico.")
    except (RuntimeError, TimeoutError, OSError, serial.SerialException) as exc:
        print("\nScan stopped:", exc)
    finally:
        if motor is not None:
            motor.close()
        if camera is not None:
            camera.release()
        cv2.destroyAllWindows()
        if recorder is not None:
            recorder.close()


if __name__ == "__main__":
    main()
