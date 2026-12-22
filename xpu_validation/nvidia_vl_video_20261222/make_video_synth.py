# Synthetic Video-R1-format dataset: short clips of a moving ball (direction, multiple choice) or N blinking squares (count, numerical).
import json, os, random, sys
import cv2, numpy as np
out = sys.argv[1]; vdir = os.path.join(out, "videos"); os.makedirs(vdir, exist_ok=True)
rng = random.Random(0); rows = []
dirs = {"left": (-1, 0), "right": (1, 0), "up": (0, -1), "down": (0, 1)}; letters = ["A", "B", "C", "D"]
colors = [(0, 0, 255), (0, 200, 0), (255, 0, 0), (0, 200, 255)]
for i in range(32):
    W = H = 256; fps = 8; n = 32; path = f"videos/clip_{i:03d}.mp4"
    vw = cv2.VideoWriter(os.path.join(out, path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    if i % 2 == 0:
        d = rng.choice(list(dirs)); dx, dy = dirs[d]; col = rng.choice(colors)
        for t in range(n):
            f = np.full((H, W, 3), 255, np.uint8)
            cv2.circle(f, (int(W / 2 + dx * (t - n / 2) * 3.5), int(H / 2 + dy * (t - n / 2) * 3.5)), 18, col, -1); vw.write(f)
        opts = list(dirs); rng.shuffle(opts)
        rows.append({"problem_type": "multiple choice", "modality_type": "video", "video": path,
                     "problem": "In which direction does the ball move?\nOptions:\n" + "\n".join(f"{letters[k]}. {o}" for k, o in enumerate(opts)),
                     "solution": f"<answer>{letters[opts.index(d)]}</answer>"})
    else:
        k = rng.randint(1, 5); pos = [(rng.randint(10, 200), rng.randint(10, 200)) for _ in range(k)]
        for t in range(n):
            f = np.full((H, W, 3), 255, np.uint8)
            if (t // 4) % 2 == 0:
                for (x, y) in pos: cv2.rectangle(f, (x, y), (x + 36, y + 36), (40, 40, 40), -1)
            vw.write(f)
        rows.append({"problem_type": "numerical", "modality_type": "video", "video": path,
                     "problem": "How many squares blink in the video?", "solution": f"<answer>{k}</answer>"})
    vw.release()
json.dump(rows, open(os.path.join(out, "video_synth_32.json"), "w"), indent=1)
print(len(rows), "rows")
