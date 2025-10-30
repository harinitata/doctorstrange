import cv2
import mediapipe as mp
import numpy as np
import math

# Initialize MediaPipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.7)

# Load shield (auto handle alpha)
shield = cv2.imread("shield.png", cv2.IMREAD_UNCHANGED)
if shield is None:
    raise FileNotFoundError("shield.png not found. Make sure it's in the same folder.")

if shield.shape[2] == 3:
    b, g, r = cv2.split(shield)
    a = np.ones(b.shape, dtype=b.dtype) * 255
    shield = cv2.merge((b, g, r, a))
    print("[INFO] Shield image had no transparency. Added alpha channel.")

# Function to overlay image with alpha transparency
def overlay_image_alpha(img, img_overlay, x, y, overlay_size=None):
    if overlay_size:
        img_overlay = cv2.resize(img_overlay, overlay_size)

    b, g, r, a = cv2.split(img_overlay)
    overlay_color = cv2.merge((b, g, r))
    mask = cv2.medianBlur(a, 5)
    h, w, _ = overlay_color.shape

    if y + h > img.shape[0] or x + w > img.shape[1] or x < 0 or y < 0:
        return  # skip if out of frame

    roi = img[y:y+h, x:x+w]
    img_bg = cv2.bitwise_and(roi.copy(), roi.copy(), mask=cv2.bitwise_not(mask))
    img_fg = cv2.bitwise_and(overlay_color, overlay_color, mask=mask)
    dst = cv2.add(img_bg, img_fg)
    img[y:y+h, x:x+w] = dst

# Start webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            h, w, _ = frame.shape

            # Wrist and middle finger tip
            wrist = hand_landmarks.landmark[0]
            middle_tip = hand_landmarks.landmark[12]

            x_wrist, y_wrist = int(wrist.x * w), int(wrist.y * h)
            x_tip, y_tip = int(middle_tip.x * w), int(middle_tip.y * h)

            # Distance for depth estimation
            dist = math.hypot(x_tip - x_wrist, y_tip - y_wrist)
            size = int(np.interp(dist, [40, 150], [150, 400]))

            # Center shield on wrist
            x1 = max(0, x_wrist - size // 2)
            y1 = max(0, y_wrist - size // 2)

            if x1 + size < w and y1 + size < h:
                overlay_image_alpha(frame, shield, x1, y1, (size, size))

    cv2.imshow("Doctor Strange Dual Shields", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
