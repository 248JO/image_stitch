import serial
import time


# =====================================================
# Configuration
# =====================================================

MOTOR_PORT = "/dev/cu.usbmodem1101"
BAUD_RATE = 115200


# =====================================================
# Wait for Pico response
# =====================================================

def wait_for_done(pico, timeout=180):

    start_time = time.time()

    while time.time() - start_time < timeout:

        line = pico.readline().decode(
            "utf-8",
            errors="ignore"
        ).strip()

        if not line:
            continue

        # Print everything the Pico sends so we can debug.
        print("[PICO]", line)

        # Motor firmware reported a problem.
        if line.startswith("ERROR:"):
            raise RuntimeError(line)

        # This is the only message that tells Python
        # the movement has finished.
        if line == "DONE":
            return

    raise TimeoutError(
        "Timed out waiting for DONE from Pico."
    )


# =====================================================
# Connect
# =====================================================

print("Opening Pico serial connection...")

pico = serial.Serial(
    port=MOTOR_PORT,
    baudrate=BAUD_RATE,
    timeout=0.1,
    write_timeout=2
)

print("Serial connection opened.")

# Give USB serial a moment to initialize.
time.sleep(1)


# =====================================================
# Synchronize with Pico
# =====================================================

print()
print("Waiting for Pico to finish startup/calibration...")

# Clear old startup text.
pico.reset_input_buffer()

# Send a do-nothing command.
#
# The Pico cannot process this until setup/calibration has
# completed and loop() is running.
#
# Therefore, receiving DONE proves that the Pico is ready.
pico.write(b"0,0,0\n")
pico.flush()

wait_for_done(
    pico,
    timeout=180
)

print()
print("Pico is ready for movement commands.")


# =====================================================
# User command loop
# =====================================================

try:

    while True:

        print()
        print("----------------------------------")

        user_input = input(
            "Enter X,Y,Z movement in milliseconds "
            "(example 1000,1000,1000), or q to quit: "
        ).strip()

        if user_input.lower() in (
            "q",
            "quit",
            "exit"
        ):
            break


        # ---------------------------------------------
        # Validate input
        # ---------------------------------------------

        parts = user_input.split(",")

        if len(parts) != 3:

            print(
                "Invalid format."
            )

            print(
                "Use: X,Y,Z"
            )

            print(
                "Example: 1000,1000,1000"
            )

            continue


        try:

            x = int(parts[0].strip())
            y = int(parts[1].strip())
            z = int(parts[2].strip())

        except ValueError:

            print(
                "All three values must be whole numbers."
            )

            continue


        # ---------------------------------------------
        # Build command
        # ---------------------------------------------

        command = f"{x},{y},{z}\n"


        # Remove any old prompts/messages before
        # starting this new command.
        pico.reset_input_buffer()


        print()
        print(
            "Sending:",
            command.strip()
        )


        # ---------------------------------------------
        # Send movement command
        # ---------------------------------------------

        pico.write(
            command.encode("utf-8")
        )

        pico.flush()


        print(
            "Waiting for motors to finish..."
        )


        # ---------------------------------------------
        # WAIT HERE
        # ---------------------------------------------

        wait_for_done(
            pico,
            timeout=180
        )


        # Python CANNOT reach this line until the Pico
        # sends the exact message DONE.
        print()
        print("DONE")


finally:

    pico.close()

    print()
    print("Serial connection closed.")