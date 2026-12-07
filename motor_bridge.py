import re
import serial
import time


class MotorController:

    def __init__(
        self,
        port,
        baud_rate=115200,
        x_ms_per_step=2.0,
        y_ms_per_step=2.0,
        z_ms_per_step=2.0,
        home_on_start=True
    ):

        self.x_ms_per_step = x_ms_per_step
        self.y_ms_per_step = y_ms_per_step
        self.z_ms_per_step = z_ms_per_step

        self.current_x_ms = 0
        self.current_y_ms = 0
        self.current_z_ms = 0

        self.max_x_ms = None
        self.max_y_ms = None
        self.max_z_ms = None

        print("Opening Pico serial connection...")

        self.pico = serial.Serial(
            port=port,
            baudrate=baud_rate,
            timeout=0.1,
            write_timeout=2
        )

        print("Serial connection opened.")

        time.sleep(1)

        # ---------------------------------------------
        # Synchronize
        # ---------------------------------------------

        print()
        print("Waiting for Pico...")

        self.pico.reset_input_buffer()

        self.pico.write(b"0,0,0\n")
        self.pico.flush()

        self._wait_for_done(
            timeout=180
        )

        self._read_position_status()

        print()
        print("Pico connected.")

        self.print_limits()

        # ---------------------------------------------
        # Physically home every time Python starts
        # ---------------------------------------------

        if home_on_start:

            print()
            print("Homing motors before scan...")

            self.home()


    # =================================================
    # Wait for DONE
    # =================================================

    def _wait_for_done(
        self,
        timeout=180
    ):

        start_time = time.time()

        while time.time() - start_time < timeout:

            line = self.pico.readline().decode(
                "utf-8",
                errors="ignore"
            ).strip()

            if not line:
                continue

            print("[PICO]", line)

            if line.startswith("ERROR:"):
                raise RuntimeError(line)

            if line == "DONE":
                return

        raise TimeoutError(
            "Timed out waiting for DONE from Pico."
        )


    # =================================================
    # Read Pico position/status
    # =================================================

    def _read_position_status(
        self,
        timeout=1.0
    ):

        start_time = time.time()

        pattern = re.compile(
            r"([XYZ])\s*=\s*(-?\d+)\s*ms,"
            r"\s*maximum\s*=\s*(\d+)\s*ms"
        )

        while time.time() - start_time < timeout:

            line = self.pico.readline().decode(
                "utf-8",
                errors="ignore"
            ).strip()

            if not line:
                continue

            print("[PICO]", line)

            match = pattern.search(line)

            if not match:
                continue

            axis = match.group(1)

            current = int(
                match.group(2)
            )

            maximum = int(
                match.group(3)
            )

            if axis == "X":

                self.current_x_ms = current
                self.max_x_ms = maximum

            elif axis == "Y":

                self.current_y_ms = current
                self.max_y_ms = maximum

            elif axis == "Z":

                self.current_z_ms = current
                self.max_z_ms = maximum


    # =================================================
    # Homing
    # =================================================

    def home(self):

        self.pico.reset_input_buffer()

        print()
        print("Sending HOME command...")

        self.pico.write(
            b"HOME\n"
        )

        self.pico.flush()

        self._wait_for_done(
            timeout=180
        )

        self._read_position_status()

        # Explicitly reset our logical position.
        self.current_x_ms = 0
        self.current_y_ms = 0
        self.current_z_ms = 0

        print()
        print(
            "All axes homed at (0, 0, 0)."
        )


    # =================================================
    # Display limits
    # =================================================

    def print_limits(self):

        print()
        print("====================================")
        print("Motor coordinate limits")
        print("====================================")

        if self.max_x_ms is not None:

            print(
                f"X: 0 to "
                f"{round(self.max_x_ms / self.x_ms_per_step)} steps "
                f"({self.max_x_ms} ms)"
            )

        if self.max_y_ms is not None:

            print(
                f"Y: 0 to "
                f"{round(self.max_y_ms / self.y_ms_per_step)} steps "
                f"({self.max_y_ms} ms)"
            )

        if self.max_z_ms is not None:

            print(
                f"Z: 0 to "
                f"{round(self.max_z_ms / self.z_ms_per_step)} steps "
                f"({self.max_z_ms} ms)"
            )

        print("====================================")


    # =================================================
    # Convert absolute coordinate to ms
    # =================================================

    def _coordinate_to_ms(
        self,
        value,
        axis
    ):

        # ---------------------------------------------
        # Axis configuration
        # ---------------------------------------------

        if axis == "x":

            maximum = self.max_x_ms
            conversion = self.x_ms_per_step

        elif axis == "y":

            maximum = self.max_y_ms
            conversion = self.y_ms_per_step

        elif axis == "z":

            maximum = self.max_z_ms
            conversion = self.z_ms_per_step

        else:

            raise ValueError(
                f"Unknown axis: {axis}"
            )


        # ---------------------------------------------
        # MAX keyword
        # ---------------------------------------------

        if (
            isinstance(value, str)
            and value.lower() == "max"
        ):

            return maximum


        # ---------------------------------------------
        # Numerical coordinate
        # ---------------------------------------------

        try:

            coordinate = int(value)

        except (TypeError, ValueError):

            raise ValueError(
                f"Invalid {axis.upper()} coordinate: {value}"
            )


        if coordinate < 0:

            raise ValueError(
                f"{axis.upper()} coordinate cannot be negative."
            )


        target_ms = round(
            coordinate
            * conversion
        )


        if target_ms > maximum:

            max_steps = round(
                maximum
                / conversion
            )

            raise ValueError(
                f"{axis.upper()} coordinate {coordinate} "
                f"is outside the travel range. "
                f"Maximum is approximately {max_steps} steps."
            )


        return target_ms


    # =================================================
    # RAW relative millisecond movement
    # =================================================

    def move_ms(
        self,
        x_ms=0,
        y_ms=0,
        z_ms=0
    ):

        command = (
            f"{int(x_ms)},"
            f"{int(y_ms)},"
            f"{int(z_ms)}\n"
        )

        self.pico.reset_input_buffer()

        print()
        print(
            "Sending Pico command:",
            command.strip()
        )

        self.pico.write(
            command.encode("utf-8")
        )

        self.pico.flush()

        print(
            "Waiting for motors..."
        )

        self._wait_for_done(
            timeout=180
        )

        self._read_position_status()

        print(
            "Movement complete."
        )


    # =================================================
    # ABSOLUTE coordinate movement
    # =================================================

    def move_to(
        self,
        x,
        y,
        z
    ):

        # ---------------------------------------------
        # Convert desired absolute coordinates
        # ---------------------------------------------

        target_x_ms = self._coordinate_to_ms(
            x,
            "x"
        )

        target_y_ms = self._coordinate_to_ms(
            y,
            "y"
        )

        target_z_ms = self._coordinate_to_ms(
            z,
            "z"
        )


        # ---------------------------------------------
        # Find RELATIVE movement required
        # ---------------------------------------------

        move_x_ms = (
            target_x_ms
            - self.current_x_ms
        )

        move_y_ms = (
            target_y_ms
            - self.current_y_ms
        )

        move_z_ms = (
            target_z_ms
            - self.current_z_ms
        )


        print()
        print("Absolute target:")
        print(
            f"X = {x}, Y = {y}, Z = {z}"
        )

        print("Current Pico position:")
        print(
            f"X = {self.current_x_ms} ms, "
            f"Y = {self.current_y_ms} ms, "
            f"Z = {self.current_z_ms} ms"
        )

        print("Required relative movement:")
        print(
            f"X = {move_x_ms} ms, "
            f"Y = {move_y_ms} ms, "
            f"Z = {move_z_ms} ms"
        )


        # ---------------------------------------------
        # Send relative movement
        # ---------------------------------------------

        self.move_ms(
            x_ms=move_x_ms,
            y_ms=move_y_ms,
            z_ms=move_z_ms
        )


        # Pico should now be at exactly these logical
        # coordinates.
        self.current_x_ms = target_x_ms
        self.current_y_ms = target_y_ms
        self.current_z_ms = target_z_ms


        return self.get_position_steps()


    # =================================================
    # Current coordinate in logical steps
    # =================================================

    def get_position_steps(self):

        return (
            round(
                self.current_x_ms
                / self.x_ms_per_step
            ),

            round(
                self.current_y_ms
                / self.y_ms_per_step
            ),

            round(
                self.current_z_ms
                / self.z_ms_per_step
            )
        )


    # =================================================
    # Close
    # =================================================

    def close(self):

        if self.pico.is_open:

            self.pico.close()

        print(
            "Motor serial connection closed."
        )