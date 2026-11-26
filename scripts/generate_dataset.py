import os
import random

OUT_DIR = "data/input"
NUM_IMAGES = 200
WIDTH, HEIGHT = 512, 512

os.makedirs(OUT_DIR, exist_ok=True)
random.seed(42)

for idx in range(NUM_IMAGES):
  buf = bytearray([random.randint(15, 35) for _ in range(WIDTH * HEIGHT)])
  x0 = random.randint(40, 200)
  y0 = random.randint(40, 200)
  x1 = random.randint(x0 + 80, 460)
  y1 = random.randint(y0 + 80, 460)
  for y in range(y0, y1):
    row_start = y * WIDTH
    for x in range(x0, x1):
      buf[row_start + x] = random.randint(210, 245)

  path = os.path.join(OUT_DIR, f"img_{idx:03d}.pgm")
  with open(path, "wb") as f:
    f.write(f"P5\n{WIDTH} {HEIGHT}\n255\n".encode("ascii"))
    f.write(buf)

print(f"Generated {NUM_IMAGES} PGM images ({WIDTH}x{HEIGHT}) in {OUT_DIR}/")
