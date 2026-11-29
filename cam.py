"""Shared RealSense D405 helper: open with automatic format fallback, grab colour + depth (mm)."""
import cv2
import numpy as np
import pyrealsense2 as rs

FORMATS = [(1280, 720, 15, rs.format.bgr8), (848, 480, 30, rs.format.bgr8), (640, 480, 30, rs.format.bgr8),
           (640, 480, 15, rs.format.bgr8), (848, 480, 30, rs.format.rgb8), (640, 480, 30, rs.format.rgb8)]


class Camera:
    def __init__(self, box=160):
        if len(rs.context().query_devices()) == 0:
            raise SystemExit("No RealSense camera found (USB cable / port).")
        self.pipe = rs.pipeline()
        self.profile = None
        for (w, h, fps, cfmt) in FORMATS:
            cfg = rs.config()
            cfg.enable_stream(rs.stream.depth, w, h, rs.format.z16, fps)
            cfg.enable_stream(rs.stream.color, w, h, cfmt, fps)
            try:
                self.profile = self.pipe.start(cfg)
            except RuntimeError:
                continue
            try:
                for _ in range(3):
                    self.pipe.wait_for_frames(4000)
                self.W, self.H, self.rgb = w, h, cfmt == rs.format.rgb8
                break
            except RuntimeError:
                self.pipe.stop()
                self.profile = None
        if self.profile is None:
            raise SystemExit("camera did not deliver frames in any format")
        sensor = self.profile.get_device().first_depth_sensor()
        try:
            if sensor.supports(rs.option.visual_preset):
                sensor.set_option(rs.option.visual_preset, 3)       # High Accuracy
            if sensor.supports(rs.option.enable_auto_exposure):
                sensor.set_option(rs.option.enable_auto_exposure, 1)
        except Exception:
            pass
        self.scale = sensor.get_depth_scale()
        self.align = rs.align(rs.stream.color)
        self.spatial, self.temporal, self.holes = rs.spatial_filter(), rs.temporal_filter(), rs.hole_filling_filter()
        intr = self.profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        self.fx = intr.fx
        self.box = min(box, self.H // 2)
        self.cx, self.cy = self.W // 2, self.H // 2
        print(f"camera: {self.W}x{self.H}, fx={self.fx:.0f}")

    def grab(self, skip=0):
        """Return (colour BGR, depth in mm uint16). skip = frames to throw away first (after a move)."""
        for _ in range(skip):
            self.pipe.wait_for_frames(10000)
        f = self.align.process(self.pipe.wait_for_frames(10000))
        d = self.holes.process(self.temporal.process(self.spatial.process(f.get_depth_frame()))).as_depth_frame()
        color = np.asanyarray(f.get_color_frame().get_data())
        if self.rgb:
            color = cv2.cvtColor(color, cv2.COLOR_RGB2BGR)
        depth = (np.asanyarray(d.get_data()) * self.scale * 1000).astype(np.uint16)
        return color, depth

    def grab_sharp(self, n=3, skip=6):
        """After a robot move: let the image settle, take n frames, return the sharpest one."""
        best, best_s = None, -1.0
        for i in range(n):
            color, depth = self.grab(skip=skip if i == 0 else 1)
            g = cv2.cvtColor(color[self.H // 4:3 * self.H // 4, self.W // 4:3 * self.W // 4], cv2.COLOR_BGR2GRAY)
            s = cv2.Laplacian(g, cv2.CV_64F).var()
            if s > best_s:
                best, best_s = (color, depth), s
        return best

    def crop(self, img):
        b = self.box
        return img[self.cy - b // 2:self.cy + b // 2, self.cx - b // 2:self.cx + b // 2]

    def centre_depth(self, depth):
        c = depth[self.cy - 6:self.cy + 6, self.cx - 6:self.cx + 6]
        v = c[c > 0]
        return int(np.percentile(v, 10)) if v.size else 0

    def draw_x(self, img, colour=(0, 0, 255)):
        v = img.copy()
        b, cx, cy = self.box // 2, self.cx, self.cy
        cv2.rectangle(v, (cx - b, cy - b), (cx + b, cy + b), (0, 255, 0), 2)
        cv2.line(v, (cx - b, cy - b), (cx + b, cy + b), colour, 1)
        cv2.line(v, (cx - b, cy + b), (cx + b, cy - b), colour, 1)
        cv2.circle(v, (cx, cy), 6, colour, 2)
        return v

    def close(self):
        self.pipe.stop()
