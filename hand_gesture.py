import cv2
import mediapipe as mp

# Initialize MediaPipe Hand module
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

mp_draw = mp.solutions.drawing_utils

# Start webcam
cap = cv2.VideoCapture(0)

# Fullscreen window
window_name = "Hand Gesture Recognition"
cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

# Finger tip landmarks
finger_tips = [4, 8, 12, 16, 20]

# Screen resolution
SCREEN_WIDTH = 1920
SCREEN_HEIGHT = 1080

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    frame = cv2.resize(frame, (SCREEN_WIDTH, SCREEN_HEIGHT))

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    finger_count = 0

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            lm_list = []
            h, w, _ = frame.shape

            for lm in hand_landmarks.landmark:
                lm_list.append((int(lm.x * w), int(lm.y * h)))

            # Thumb
            if lm_list[4][0] > lm_list[3][0]:
                finger_count += 1

            # Other fingers
            for tip in [8, 12, 16, 20]:
                if lm_list[tip][1] < lm_list[tip - 2][1]:
                    finger_count += 1

            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

    # ---- TOP-LEFT DISPLAY ----
    cv2.rectangle(frame, (20, 20), (420, 130), (0, 0, 0), -1)

    cv2.putText(
        frame,
        f"Fingers Count: {finger_count}",
        (40, 95),
        cv2.FONT_HERSHEY_SIMPLEX,
        2,
        (0, 255, 0),
        4
    )

    cv2.imshow(window_name, frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
