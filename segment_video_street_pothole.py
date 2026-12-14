import os
import cv2
import numpy as np
from inference import get_model
import supervision as sv
from shapely.geometry import Polygon
from shapely.ops import unary_union

# ================= CONFIG =================
MODEL_ID = "new-street-segmentation-3hunc/17"
API_KEY = os.environ["ROBOFLOW_API_KEY"]  # never hardcode the key

VIDEO_INPUT = os.environ.get("VIDEO_INPUT", "input.mp4")
VIDEO_OUTPUT = "output_demo_ai.mp4"

STREET_ID = 4
POTHOLE_ID = 3

# =========================================


# ============ LOAD MODEL ==================
model = get_model(model_id=MODEL_ID, api_key=API_KEY)

# ============ VIDEO IO ====================
cap = cv2.VideoCapture(VIDEO_INPUT)
if not cap.isOpened():
    raise RuntimeError("❌ Không mở được video")

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)
if fps == 0 or fps is None:
    fps = 30

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(VIDEO_OUTPUT, fourcc, fps, (width, height))


# ============ UTIL FUNCTIONS ===============
def mask_to_polygon(mask: np.ndarray):
    mask = (mask > 0.5).astype(np.uint8)

    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        return None

    cnt = max(contours, key=cv2.contourArea)
    if cv2.contourArea(cnt) < 150:
        return None

    epsilon = 0.002 * cv2.arcLength(cnt, True)
    cnt = cv2.approxPolyDP(cnt, epsilon, True)

    if len(cnt) < 3:
        return None

    return Polygon(cnt.squeeze())


def extract_polygons(geom):
    if geom is None or geom.is_empty:
        return []

    if geom.geom_type == "Polygon":
        return [geom]

    if geom.geom_type in ("MultiPolygon", "GeometryCollection"):
        return [g for g in geom.geoms if g.geom_type == "Polygon"]

    return []


# ============ MAIN LOOP ====================
frame_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    result = model.infer(frame)[0]
    detections = sv.Detections.from_inference(result)

    annotated = frame.copy()
    street_polys = []
    pothole_polys = []

    # ---------- Collect polygons ----------
    if detections.mask is not None:
        for i, mask in enumerate(detections.mask):
            poly = mask_to_polygon(mask)
            if poly is None:
                continue

            cls_id = detections.class_id[i]

            if cls_id == STREET_ID:
                street_polys.append(poly)
            elif cls_id == POTHOLE_ID:
                pothole_polys.append(poly)

    # ---------- Union street ----------
    road_union = unary_union(street_polys) if street_polys else None

    # ---------- Draw street ----------
    if road_union and road_union.geom_type == "Polygon":
        overlay = annotated.copy()
        road_pts = np.array(road_union.exterior.coords, np.int32)

        cv2.fillPoly(overlay, [road_pts], (40, 160, 40))
        cv2.polylines(
            overlay,
            [road_pts],
            True,
            (0, 255, 0),
            3,
            cv2.LINE_AA
        )

        annotated = cv2.addWeighted(overlay, 0.30, annotated, 0.70, 0)

    # ---------- Draw potholes ----------
    if road_union:
        for pothole in pothole_polys:
            try:
                clipped = pothole.intersection(road_union)
            except Exception:
                continue

            polygons = extract_polygons(clipped)

            for poly in polygons:
                pts = np.array(poly.exterior.coords, np.int32)

                overlay = annotated.copy()
                cv2.fillPoly(overlay, [pts], (30, 30, 220))
                annotated = cv2.addWeighted(overlay, 0.45, annotated, 0.55, 0)

                cv2.polylines(
                    annotated,
                    [pts],
                    True,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA
                )

                cx, cy = map(int, poly.centroid.coords[0])
                area = int(poly.area)

                cv2.putText(
                    annotated,
                    "POTHOLE",
                    (cx - 30, cy - 6),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA
                )

                cv2.putText(
                    annotated,
                    f"{area}px",
                    (cx - 22, cy + 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA
                )

    out.write(annotated)

    frame_count += 1
    if frame_count % 10 == 0:
        print(f"Đã xử lý {frame_count} frame")

# ============ CLEAN UP =====================
cap.release()
out.release()

print("🎉 HOÀN TẤT! Video demo AI đã lưu tại:", VIDEO_OUTPUT)
