"""
STEP 4a (v2) - Intel RealSense D405: live view + dataset recording of crossings (tied / open).

    python step4_camera.py

Align the crossing EXACTLY on the red X in the middle (both bars through the X), camera 10-15 cm above.
The right side shows the crop box magnified, so you can see the tie wire.

Keys (click the window first):
    T  save as TIED        O  save as OPEN        S  save without label
    E  auto exposure on/off      [  ]  exposure down / up (manual mode)
    -  +  gain down / up (manual mode)
    Q  quit
Saves to dataset/<label>/<timestamp>_color.png, _depth.png (16-bit mm) and _crop.png (the box).
"""
import os
import time

import cv2
import numpy as np
import pyrealsense2 as rs

BOX = 160                     # crop size in pixels around the X
GOOD_MIN, GOOD_MAX = 90, 170  # mm, ideal camera distance to the crossing for the D405
SHARP_MIN = 60                # below this the crop is too blurry (hold still)

# ------------------------------------------------------------------ open camera
ctx = rs.context()
devs = ctx.query_devices()
if len(devs) == 0:
    raise SystemExit("No RealSense camera found. Check the USB cable / port (use USB 3).")
dv = devs[0]
usb = dv.get_info(rs.camera_info.usb_type_descriptor) if dv.supports(rs.camera_info.usb_type_descriptor) else "?"
print(f"found: {dv.get_info(rs.camera_info.name)}  USB {usb}")
if usb.startswith("2"):
    print("  WARNING: USB 2 -> max 640x480. A USB 3 port + USB 3 cable gives 1280x720 (2x more detail).")

pipe = rs.pipeline()
profile = None
for (w, h, fps, cfmt) in [(1280, 720, 15, rs.format.bgr8), (1280, 720, 5, rs.format.bgr8),
                          (848, 480, 30, rs.format.bgr8), (640, 480, 30, rs.format.bgr8),
                          (640, 480, 15, rs.format.bgr8), (848, 480, 30, rs.format.rgb8),
                          (640, 480, 30, rs.format.rgb8), (640, 480, 15, rs.format.rgb8)]:
    cfg = rs.config()
    cfg.enable_stream(rs.stream.depth, w, h, rs.format.z16, fps)
    cfg.enable_stream(rs.stream.color, w, h, cfmt, fps)
    try:
        profile = pipe.start(cfg)
    except RuntimeError:
        continue
    try:                                   # make sure frames really arrive (USB 2 can accept but not deliver)
        for _ in range(3):
            pipe.wait_for_frames(4000)
        W, H, RGB = w, h, cfmt == rs.format.rgb8
        print(f"streaming {w}x{h} @ {fps} fps")
        break
    except RuntimeError:
        print(f"  {w}x{h} @ {fps} fps accepted but no frames -> trying next")
        pipe.stop()
        profile = None
if profile is None:
    raise SystemExit("camera did not accept any colour+depth format")

sensor = profile.get_device().first_depth_sensor()     # on the D405 colour comes from this sensor too
depth_scale = sensor.get_depth_scale()


def set_opt(opt, val):
    try:
        if sensor.supports(opt):
            sensor.set_option(opt, val)
            return True
    except Exception as e:
        print("  could not set", opt, e)
    return False


def get_opt(opt):
    try:
        return sensor.get_option(opt) if sensor.supports(opt) else None
    except Exception:
        return None


# quality settings
if set_opt(rs.option.visual_preset, 3):            # 3 = "High Accuracy" on D400-series
    print("depth preset: High Accuracy")
set_opt(rs.option.enable_auto_exposure, 1)
auto_exp = True

# depth post-processing: smoother, fewer holes (only affects the saved/shown depth, not the colour)
spatial = rs.spatial_filter()
temporal = rs.temporal_filter()
holes = rs.hole_filling_filter()
align = rs.align(rs.stream.color)
colorizer = rs.colorizer()

intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
print(f"color intrinsics: fx={intr.fx:.1f} fy={intr.fy:.1f} cx={intr.ppx:.1f} cy={intr.ppy:.1f}")
BOX = min(BOX, H // 2)
cx, cy = W // 2, H // 2
x0, y0 = cx - BOX // 2, cy - BOX // 2

for lab in ("tied", "open", "unlabeled"):
    os.makedirs(os.path.join("dataset", lab), exist_ok=True)
counts = {lab: len([f for f in os.listdir(os.path.join("dataset", lab)) if f.endswith("_crop.png")])
          for lab in ("tied", "open", "unlabeled")}

msg, msg_t = "", 0
try:
    while True:
        frames = align.process(pipe.wait_for_frames(10000))
        d, c = frames.get_depth_frame(), frames.get_color_frame()
        if not d or not c:
            continue
        d = holes.process(temporal.process(spatial.process(d))).as_depth_frame()
        color = np.asanyarray(c.get_data())
        if RGB:
            color = cv2.cvtColor(color, cv2.COLOR_RGB2BGR)
        depth_mm = (np.asanyarray(d.get_data()) * depth_scale * 1000).astype(np.uint16)

        centre = depth_mm[cy - 6:cy + 6, cx - 6:cx + 6]
        valid = centre[centre > 0]
        dist = int(np.percentile(valid, 10)) if valid.size else 0   # nearest surface = top bar
        crop = color[y0:y0 + BOX, x0:x0 + BOX]
        sharp = cv2.Laplacian(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
        mm_per_px = dist / intr.fx if dist else 0

        # ---- left: live view with X and box
        view = color.copy()
        ok_dist = GOOD_MIN <= dist <= GOOD_MAX
        ok_sharp = sharp >= SHARP_MIN
        box_col = (0, 255, 0) if (ok_dist and ok_sharp) else (0, 200, 255)
        cv2.rectangle(view, (x0, y0), (x0 + BOX, y0 + BOX), box_col, 2)
        L = BOX // 2
        cv2.line(view, (cx - L, cy - L), (cx + L, cy + L), (0, 0, 255), 1)
        cv2.line(view, (cx - L, cy + L), (cx + L, cy - L), (0, 0, 255), 1)
        cv2.line(view, (cx - L, cy), (cx + L, cy), (0, 0, 255), 1)
        cv2.line(view, (cx, cy - L), (cx, cy + L), (0, 0, 255), 1)
        cv2.circle(view, (cx, cy), 6, (0, 0, 255), 2)

        def txt(s, y, col=(0, 255, 255)):
            cv2.putText(view, s, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
            cv2.putText(view, s, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)

        txt(f"distance {dist} mm  ({'OK' if ok_dist else f'aim {GOOD_MIN}-{GOOD_MAX}'})", 25,
            (0, 255, 0) if ok_dist else (0, 200, 255))
        txt(f"sharpness {sharp:.0f}  ({'OK' if ok_sharp else 'blurry - hold still / more light'})", 50,
            (0, 255, 0) if ok_sharp else (0, 200, 255))
        txt(f"{mm_per_px:.2f} mm/pixel   exposure {'AUTO' if auto_exp else int(get_opt(rs.option.exposure) or 0)}"
            f"  gain {int(get_opt(rs.option.gain) or 0)}", 75)
        txt(f"tied {counts['tied']}  open {counts['open']}   T/O/S save  E/[ ]/-+ exposure  Q quit", H - 15,
            (255, 255, 255))
        if time.time() - msg_t < 1.0:
            txt(msg, 100, (0, 0, 255))

        # ---- right: magnified crop (to see the wire) above the depth image
        zoom = cv2.resize(crop, (H // 2 * 1, H // 2 * 1), interpolation=cv2.INTER_NEAREST)
        dcol = cv2.resize(np.asanyarray(colorizer.colorize(d).get_data()), (H // 2, H // 2))
        right = np.vstack([zoom, dcol])
        right = cv2.resize(right, (H // 2, H)) if right.shape[0] != H else right
        cv2.imshow("D405  live | zoom (top) + depth (bottom)", np.hstack([view, right]))

        # ---- keys
        k = cv2.waitKey(1) & 0xFF
        if k in (ord("q"), 27):
            break
        if k == ord("e"):
            auto_exp = not auto_exp
            set_opt(rs.option.enable_auto_exposure, 1 if auto_exp else 0)
        if not auto_exp and k in (ord("["), ord("]"), ord("-"), ord("+"), ord("=")):
            if k in (ord("["), ord("]")):
                e = get_opt(rs.option.exposure) or 10000
                set_opt(rs.option.exposure, max(100, e * (0.8 if k == ord("[") else 1.25)))
            else:
                g = get_opt(rs.option.gain) or 16
                set_opt(rs.option.gain, max(16, min(248, g + (-8 if k == ord("-") else 8))))
        lab = {ord("t"): "tied", ord("o"): "open", ord("s"): "unlabeled"}.get(k)
        if lab:
            ts = time.strftime("%Y%m%d_%H%M%S") + f"_{int(time.time() * 1000) % 1000:03d}"
            base = os.path.join("dataset", lab, ts)
            cv2.imwrite(base + "_color.png", color)
            cv2.imwrite(base + "_depth.png", depth_mm)
            cv2.imwrite(base + "_crop.png", crop)
            counts[lab] += 1
            warn = "" if (ok_dist and ok_sharp) else "  (warning: distance/sharpness not OK)"
            msg, msg_t = f"saved {lab} ({dist} mm){warn}", time.time()
            print(msg, base)
finally:
    pipe.stop()
    cv2.destroyAllWindows()
