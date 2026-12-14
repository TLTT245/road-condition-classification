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
VIDEO_OUTPUT = "output_demo_ai_multiclass3.mp4"

CLASS_NAMES = {
    0: "FLOOD",
    1: "NON_STREET",
    2: "OBSTACLE",
    3: "POTHOLE",
    4: "STREET"
}

CLASS_COLORS = {
    0: (255, 120, 0),    # flood - orange
    1: (160, 160, 160),  # non street - gray
    2: (0, 255, 255),    # obstacle - yellow
    3: (0, 0, 255),      # pothole - red
    4: (0, 180, 0),      # street - green
}
# =========================================


# ============ LOAD MODEL ==================
model = get_model(model_id=MODEL_ID, api_key=API_KEY)

# ============ VIDEO IO ====================
cap = cv2.VideoCapture(VIDEO_INPUT)
if not cap.isOpened():
    raise RuntimeError("❌ Không mở được video")

w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS) or 30

out = cv2.VideoWriter(
    VIDEO_OUTPUT,
    cv2.VideoWriter_fourcc(*'mp4v'),
    fps,
    (w, h)
)


# ============ UTIL FUNCTIONS ===============
def mask_to_polygon(mask: np.ndarray):
    mask = (mask > 0.5).astype(np.uint8)

    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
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


def draw_polygon(annotated, poly, color, label=None):
    pts = np.array(poly.exterior.coords, np.int32)

    overlay = annotated.copy()
    cv2.fillPoly(overlay, [pts], color)
    annotated = cv2.addWeighted(overlay, 0.40, annotated, 0.60, 0)

    cv2.polylines(
        annotated, [pts], True,
        (255, 255, 255), 2, cv2.LINE_AA
    )

    if label:
        cx, cy = map(int, poly.centroid.coords[0])
        cv2.putText(
            annotated,
            label,
            (cx - 40, cy),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )

    return annotated


# ============ MAIN LOOP ====================
frame_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    result = model.infer(frame)[0]
    detections = sv.Detections.from_inference(result)

    annotated = frame.copy()

    polys_by_class = {cid: [] for cid in CLASS_NAMES.keys()}

    if detections.mask is not None:
        for i, mask in enumerate(detections.mask):
            poly = mask_to_polygon(mask)
            if poly is None:
                continue

            cid = detections.class_id[i]
            if cid in polys_by_class:
                polys_by_class[cid].append(poly)

    # --------- STREET UNION (vẽ nền trước) ---------
    if polys_by_class[4]:
        road_union = unary_union(polys_by_class[4])
        if road_union and road_union.geom_type == "Polygon":
            annotated = draw_polygon(
                annotated,
                road_union,
                CLASS_COLORS[4],
                "STREET"
            )

    # --------- DRAW OTHER CLASSES ---------
    for cid, polys in polys_by_class.items():
        if cid == 4:
            continue

        for poly in polys:
            annotated = draw_polygon(
                annotated,
                poly,
                CLASS_COLORS[cid],
                CLASS_NAMES[cid]
            )

    out.write(annotated)

    frame_count += 1
    if frame_count % 10 == 0:
        print(f"Đã xử lý {frame_count} frame")

# ============ CLEAN UP =====================
cap.release()
out.release()

print("🎉 HOÀN TẤT! Video demo AI đa class đã lưu tại:", VIDEO_OUTPUT)
