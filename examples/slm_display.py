"""Display random binary patterns on an SLM and time each refresh.

Needs a monitor for the SLM and the `slm` extra (opencv-python, screeninfo).
"""

import sys
import time

import numpy as np

from PhaseUtils.SLM import SLMscreen

# Substring of the SLM monitor's name, see SLMscreen
SCREEN_POSITION = 0
# Number of patterns displayed
N_FRAMES = 20
# Extra wait after each refresh in ms, see SLMscreen.update
DELAY_MS = 1
# Pixel values of the binary patterns
BINARY_LEVELS = np.array([0, 255], dtype=np.uint8)


def main() -> None:
    slm = SLMscreen(SCREEN_POSITION)
    rng = np.random.default_rng()
    times = np.zeros(N_FRAMES)
    for k in range(N_FRAMES):
        pattern = rng.choice(BINARY_LEVELS, size=(slm.resY, slm.resX))
        t0 = time.perf_counter()
        slm.update(pattern, delay=DELAY_MS)
        times[k] = time.perf_counter() - t0
        sys.stdout.write(f"\r{k + 1} : time displayed = {times[k]} s")
    slm.close()
    print(f"\nAverage display time = {np.mean(times)} ({np.std(times)}) s")


if __name__ == "__main__":
    main()
