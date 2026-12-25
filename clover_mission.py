import json
from collections import deque
from contextlib import suppress
from math import dist
from pathlib import Path
from tempfile import mkdtemp
from threading import Event
from time import monotonic, sleep
from types import SimpleNamespace

import cv2
import numpy as np
from clover2 import Clover2
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseStamped
from mavros_msgs.msg import State
from rclpy.duration import Duration
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from tf2_ros import Buffer, TransformException, TransformListener
from tf_transformations import quaternion_matrix

STEP_X, STEP_Y = 1.46, 1.0
FIELD_MAX = np.array([3 * STEP_X, 3 * STEP_Y]) + 0.05
ROUTE = (1, 2, 3, 4, 8, 7, 6, 5, 9, 10, 11, 12, 16, 15, 14, 13)
HEIGHT, HOLD_TIME = 1.0, 5.2
WHITE, ORANGE = (255, 255, 255), (255, 95, 0)
LOGO = np.float32([
    (-48, 30), (-40, 38), (-23, 20), (10, 51), (33, 51), (50, 34),
    (19, 0), (50, -32), (32, -51), (10, -51), (-23, -20), (-40, -38),
    (-48, -30), (-48, -9), (-41, 0), (-48, 9)
])

def contour_center(points):
    m = cv2.moments(np.float32(points))
    if m["m00"]:
        return np.array([m["m10"], m["m01"]]) / m["m00"]

def shape_mask(points):
    offsets = points.reshape(-1, 2) - contour_center(points)
    scale = 28 / np.linalg.norm(offsets, axis=1).max()
    pixels = np.rint(31 + offsets * scale).astype(np.int32)
    return cv2.fillPoly(np.zeros((64, 64), np.uint8), [pixels], 1)

# Поворачиваем шаблон с шагом 10°, чтобы распознавать логотип под разными углами.
TEMPLATES = np.stack([
    shape_mask(LOGO @ cv2.getRotationMatrix2D((0, 0), angle, 1)[:, :2])
    for angle in range(0, 360, 10)
])
TEMPLATE_AREAS = TEMPLATES.sum(axis=(1, 2))

def matches_logo(contour, size, min_area) -> bool:
    height, width = size
    x, y, w, h = cv2.boundingRect(contour)  # Границы объекта
    area = cv2.contourArea(contour)
    if area < min_area or min(x, y, width - x - w, height - y - h) < 2:
        return False
    small = min(w, h) < 20
    solidity = area / cv2.contourArea(cv2.convexHull(contour))  # Заполненность оболочки
    if not 0.48 < solidity < (0.97 if small else 0.93):
        return False
    candidate = shape_mask(contour)  # Сравнение масок
    overlap = (TEMPLATES & candidate).sum(axis=(1, 2))
    union = TEMPLATE_AREAS + candidate.sum() - overlap
    return (overlap / union).max() >= (0.73 if small else 0.75)  # Лучший IoU

def orange_logos(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    height, width = image.shape[:2]
    min_area = np.clip(width * height * 0.0007, 40, 90)
    thresholds = (80, 130) if width <= 320 else (80,)
    for saturation in thresholds:
        mask = cv2.inRange(hsv, (0, saturation, 65), (24, 255, 255))
        mask |= cv2.inRange(hsv, (177, saturation, 115), (179, 255, 255))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        logos = [c for c in contours if matches_logo(c, mask.shape, min_area)]
        if logos:
            return logos
    return []

def floor_center(contour, pose, matrix, distortion, bias=0.0):
    p, q = pose.translation, pose.rotation
    rotation = quaternion_matrix((q.x, q.y, q.z, q.w))[:3, :3]
    uv = cv2.undistortPoints(np.float64(contour), matrix, distortion).reshape(-1, 2)
    rays = np.column_stack((uv, np.ones(len(uv)))) @ rotation.T
    if p.z > bias and np.all(rays[:, 2] < -0.25):
        xy = [p.x, p.y] - (p.z - bias) * rays[:, :2] / rays[:, 2:3]
        return contour_center(xy)

def now(flight) -> float:
    return flight.drone.get_clock().now().nanoseconds / 1e9

def height_bias(flight) -> float:
    offsets = []
    current = now(flight)
    for msg in list(flight.heights)[::-2]:
        stamp = Time.from_msg(msg.header.stamp)
        age = current - stamp.nanoseconds / 1e9
        if not 0 <= age <= 0.7 or msg.header.frame_id.lstrip("/") != "map":
            continue
        with suppress(TransformException):
            body = flight.tf.lookup_transform("map", "base_link", stamp)
            delta = body.transform.translation.z - msg.pose.position.z
            if abs(delta) <= 0.55:
                offsets.append(delta)

    if len(offsets) >= 3:
        median = np.median(offsets)
        stable = [value for value in offsets if abs(value - median) <= 0.06]
        if len(stable) >= 3:
            flight.bias = float(np.clip(np.median(stable), -0.35, 0.35))
    return flight.bias

def read_frame(flight):
    msg = flight.camera.get_image_msg()
    stamp = Time.from_msg(msg.header.stamp)
    if flight.stamp is not None and stamp <= flight.stamp:
        return None, []
    try:
        pose = flight.tf.lookup_transform("map", msg.header.frame_id, stamp, Duration(seconds=0.15))
    except TransformException:
        return None, []
    flight.stamp = stamp
    image = flight.bridge.imgmsg_to_cv2(msg, "bgr8")
    targets = []
    bias = height_bias(flight)
    for contour in orange_logos(image):
        xy = floor_center(contour, pose.transform, flight.matrix, flight.distortion, bias)
        if xy is not None and np.all(xy >= -0.05) and np.all(xy <= FIELD_MAX):
            targets.append((xy, contour))
    return image, targets

def save_object(flight, image, contour, samples):
    number = len(flight.objects) + 1
    name = f"object_{number}.jpg"
    thickness = 1 if image.shape[1] <= 320 else 2
    cv2.drawContours(image, [contour], -1, (0, 255, 0), thickness, cv2.LINE_AA)
    if not cv2.imwrite(str(flight.folder / name), image):
        raise OSError(name)
    x, y = np.median(samples, axis=0).round(3).tolist()
    flight.objects.append(dict(id=number, color="orange", x=x, y=y, image=name))

def save_report(flight):
    end = flight.ended if flight.ended is not None else now(flight)
    seconds = round(end - flight.started) if flight.started is not None else 0
    objects = flight.objects
    report = dict(objects_count=len(objects), objects=objects, flight_time_s=max(0, seconds))
    text = json.dumps(report, indent=2, allow_nan=False)
    (flight.folder / "report.json").write_text(text + "\n", encoding="utf-8")
    print(text)


def prepare_flight():
    drone = Clover2("logo_survey")
    camera = drone.camera()
    info = camera.get_camera_info()
    flight = SimpleNamespace(
        drone=drone, camera=camera, led=drone.led(), bridge=CvBridge(), tf=Buffer(),
        matrix=np.array(info.k).reshape(3, 3), distortion=np.array(info.d), stamp=None,
        heights=deque(maxlen=24), bias=0.0, objects=[],
        started=None, ended=None, modes={"OFFBOARD"}
    )
    flight.listener = TransformListener(flight.tf, drone)
    ready = Event()

    def update(state):
        flight.state, flight.received = state, monotonic()
        running = state.connected and state.armed
        if flight.started is None and running and state.mode == "OFFBOARD":
            flight.started = now(flight)
        elif flight.started is not None and flight.ended is None:
            if not running or state.mode not in flight.modes:
                flight.ended = now(flight)
            elif state.mode == "AUTO.LAND":
                flight.modes = {"AUTO.LAND"}
        ready.set()

    drone.create_subscription(State, "/mavros/state", update, 1)
    drone.create_subscription(PoseStamped, "/aruco_tracker/pose",
                              lambda msg: flight.heights.append(msg), qos_profile_sensor_data)
    if not ready.wait(5):
        raise TimeoutError("FCU timeout")
    Path("flights").mkdir(exist_ok=True)
    flight.folder = Path(mkdtemp(prefix="", dir="flights"))
    return flight

def active(flight) -> bool:
    if flight.ended is None and (not flight.state.connected or monotonic() - flight.received > 5):
        flight.ended = now(flight)
    return flight.ended is None

def fly_to(flight, point, speed=0.70, *, scan=None, frame="map", z=HEIGHT):
    altitude = z + height_bias(flight) if frame == "map" else z
    if not active(flight):
        raise InterruptedError("Flight interrupted")
    x, y = point
    goal = flight.drone.navigate(frame, x=float(x), y=float(y), z=altitude, speed=speed)
    deadline = monotonic() + 50
    while goal.status.name in ("PENDING", "ACTIVE", "CANCELING"):
        if not active(flight):
            raise InterruptedError("Flight interrupted")
        if monotonic() >= deadline:
            goal.cancel()
            raise TimeoutError("Waypoint timeout")
        if scan is not None:
            analyze_frame(flight, scan)
        sleep(0.1)
    goal.wait(timeout=2)

def already_saved(flight, point) -> bool:
    return any(dist(point, (obj["x"], obj["y"])) < 0.20 for obj in flight.objects)

def analyze_frame(flight, sightings):
    image, targets = read_frame(flight)
    for point, contour in targets:
        x, y, w, h = cv2.boundingRect(contour)
        u, v = (x + w / 2) / image.shape[1], (y + h / 2) / image.shape[0]
        if already_saved(flight, point) or not (0.12 <= u <= 0.88 and 0.12 <= v <= 0.88):
            continue
        for samples, _ in sightings:
            if dist(point, samples[0]) < 0.16:
                samples.append(point)
                break
        else:
            with suppress(TransformException):
                pose = flight.tf.lookup_transform("map", "base_link", flight.stamp)
                p = pose.transform.translation
                sightings.append(([point], (p.x, p.y)))

def track_target(flight, target, deadline):
    last_seen = None
    while active(flight) and monotonic() < deadline:
        sleep(0.08)
        image, targets = read_frame(flight)
        current = now(flight)
        if not active(flight) or (last_seen is not None and current - last_seen > 0.6):
            return
        if targets:
            point, contour = min(targets, key=lambda hit: dist(hit[0], target))
            if dist(point, target) < 0.20:
                last_seen = current
                yield current, point, image, contour

def inspect_target(flight, target):
    fly_to(flight, target, 0.45)
    deadline = monotonic() + 32
    corrections = 0
    while active(flight) and monotonic() < deadline:
        sleep(0.7)
        samples = []
        settled = light = None
        try:
            for current, point, image, contour in track_target(flight, target, deadline):
                if already_saved(flight, point):
                    return
                body = flight.drone.get_position("map")
                offset = dist((body.x, body.y), point)
                dz = abs(body.z - flight.bias - HEIGHT)
                if offset > (0.12 if light else 0.095) or dz > 0.12:
                    if light is None and corrections < 2:
                        target = point
                        fly_to(flight, target, 0.28)
                        corrections += 1
                    break
                samples.append(point)
                settled = settled or current
                if light is None and current - settled >= 1:
                    flight.led.fill(*ORANGE)
                    light = now(flight)
                elif light is not None and current - light >= HOLD_TIME:
                    save_object(flight, image, contour, samples)
                    return
        finally:
            if light is not None and active(flight):
                flight.led.fill(*WHITE)

def scan_segment(flight, marker: int):
    row, col = divmod(marker - 1, 4)
    point = col * STEP_X, row * STEP_Y
    turn = col in (0, 3)
    sightings = []
    fly_to(flight, point, 0.45 if turn else 0.70, scan=sightings)
    visited = False
    confirmed = ((np.median(points, axis=0), pos) for points, pos in sightings if len(points) >= 2)
    for target, resume in confirmed:
        if not already_saved(flight, target):
            inspect_target(flight, target)
            fly_to(flight, resume)
            visited = True
    if turn and visited:
        fly_to(flight, point, 0.45)

def land(flight):
    if not active(flight) or not flight.state.armed or flight.state.mode != "OFFBOARD":
        return
    flight.modes = {"OFFBOARD", "POSCTL", "AUTO.LAND"}
    if not flight.drone.land():
        raise RuntimeError("Landing rejected")
    deadline = monotonic() + 45
    while flight.state.armed:
        if not active(flight) or monotonic() >= deadline:
            raise TimeoutError("Landing unconfirmed")
        sleep(0.1)

def fly():
    flight = prepare_flight()
    pose = flight.tf.lookup_transform("odom", "base_link", Time(), Duration(seconds=6))
    start = pose.transform.translation
    if flight.state.armed or not active(flight):
        raise RuntimeError("Motors armed" if flight.state.armed else "FCU offline")
    try:
        flight.led.fill(*WHITE)
        fly_to(flight, (start.x, start.y), 0.48, frame="odom", z=start.z + HEIGHT)
        for marker in ROUTE:
            scan_segment(flight, marker)
        fly_to(flight, (0, 0), 0.40)
    finally:
        try:
            land(flight)
        finally:
            save_report(flight)


fly()
