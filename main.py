import cv2
import mediapipe as mp
import pydirectinput as pyautogui

# Disable PyAutoGUI fail-safe
pyautogui.FAILSAFE = False

# MediaPipe Setup
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)

# Webcam
cap = cv2.VideoCapture(0)

# Key states
left_pressed = False
right_pressed = False
up_pressed = False
down_pressed = False


def release_all_keys():
    global left_pressed, right_pressed, up_pressed, down_pressed

    pyautogui.keyUp("left")
    pyautogui.keyUp("right")
    pyautogui.keyUp("up")
    pyautogui.keyUp("down")

    left_pressed = False
    right_pressed = False
    up_pressed = False
    down_pressed = False


while True:

    success, frame = cap.read()

    if not success:
        continue

    # Mirror image
    frame = cv2.flip(frame, 1)

    # BGR -> RGB
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Hand detection
    results = hands.process(rgb)

    hand_found = False

    if results.multi_hand_landmarks and results.multi_handedness:

        hand_found = True

        for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):

            # Detect Left/Right hand
            hand_label = (
                results.multi_handedness[idx]
                .classification[0]
                .label
            )

            # Draw skeleton
            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            landmarks = hand_landmarks.landmark

            # Palm detection
            is_palm = (
                landmarks[8].y < landmarks[6].y and
                landmarks[12].y < landmarks[10].y and
                landmarks[16].y < landmarks[14].y and
                landmarks[20].y < landmarks[18].y
            )

            # Fist detection
            is_fist = (
                landmarks[8].y > landmarks[6].y and
                landmarks[12].y > landmarks[10].y and
                landmarks[16].y > landmarks[14].y and
                landmarks[20].y > landmarks[18].y
            )

            # Display hand label
            cv2.putText(
                frame,
                hand_label,
                (20, 40 + idx * 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255, 0, 0),
                2
            )

            # LEFT HAND CONTROLS
            if hand_label == "Left":

                if is_palm:

                    cv2.putText(
                        frame,
                        "LEFT HAND -> LEFT ARROW",
                        (20, 100),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 255, 0),
                        2
                    )

                    if not left_pressed:
                        pyautogui.keyDown("left")
                        left_pressed = True

                    if right_pressed:
                        pyautogui.keyUp("right")
                        right_pressed = False

                elif is_fist:

                    cv2.putText(
                        frame,
                        "LEFT HAND -> RIGHT ARROW",
                        (20, 100),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 0, 255),
                        2
                    )

                    if not right_pressed:
                        pyautogui.keyDown("right")
                        right_pressed = True

                    if left_pressed:
                        pyautogui.keyUp("left")
                        left_pressed = False

            # RIGHT HAND CONTROLS
            elif hand_label == "Right":

                if is_palm:

                    cv2.putText(
                        frame,
                        "RIGHT HAND -> UP ARROW",
                        (20, 140),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 255, 0),
                        2
                    )

                    if not up_pressed:
                        pyautogui.keyDown("up")
                        up_pressed = True

                    if down_pressed:
                        pyautogui.keyUp("down")
                        down_pressed = False

                elif is_fist:

                    cv2.putText(
                        frame,
                        "RIGHT HAND -> DOWN ARROW",
                        (20, 140),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 0, 255),
                        2
                    )

                    if not down_pressed:
                        pyautogui.keyDown("down")
                        down_pressed = True

                    if up_pressed:
                        pyautogui.keyUp("up")
                        up_pressed = False

            # Draw landmark IDs
            for lm_id, lm in enumerate(landmarks):

                h, w, _ = frame.shape

                cx = int(lm.x * w)
                cy = int(lm.y * h)

                cv2.circle(
                    frame,
                    (cx, cy),
                    4,
                    (0, 255, 0),
                    cv2.FILLED
                )

    else:
        release_all_keys()

    cv2.imshow(
        "Hand Gesture Game Controller",
        frame
    )

    key = cv2.waitKey(1)

    if key & 0xFF == ord("q"):
        break

# Safety cleanup
release_all_keys()

cap.release()
cv2.destroyAllWindows()