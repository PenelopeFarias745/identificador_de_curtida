import cv2
import mediapipe as mp

cap = cv2.VideoCapture(0)
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode = False,
    max_num_hands = 2,
    min_detection_confidence = 0.8, 
    min_tracking_confidence = 0.5
)

tip_ids = [4, 8, 12, 16, 20]

def identificador_joia(image, hand_landmarks, hand_no=0, hand_label="Right"):
    if hand_landmarks:
        landmarks = hand_landmarks[hand_no].landmark
        print(landmarks)

        for lm_index in tip_ids:
            status = "ABERTO"

            finger_tip_x = landmarks[lm_index].x
            finger_bottom_x = landmarks[lm_index - 2].x

            thumb_tip_y = landmarks[4].y
            thumb_bottom_y = landmarks[3].y

            if finger_tip_x > finger_bottom_x:
                status = "FECHADO"
            else:
                status = "ABERTO"

            if thumb_tip_y < thumb_bottom_y:
                if status == "FECHADO":
                    text = "Curti :)"
                    pos_y = 50 + (hand_no*50)
                    cv2.putText(image, text, (50, pos_y), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
            if thumb_tip_y > thumb_bottom_y:
                if status == "FECHADO":
                    text = "Não curti :("
                    pos_y = 50 + (hand_no*50)
                    cv2.putText(image, text, (50, pos_y), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

def draw_hand_landmarks(image, hand_landmarks):
    if hand_landmarks:
        for landmarks in hand_landmarks:
            mp_drawing.draw_landmarks(image, landmarks, mp_hands.HAND_CONNECTIONS)

while True:
    success, image = cap.read()

    if not success:
        print("Não foi possível capturar a imagem na câmera.")
        break

    image = cv2.flip(image, 1)

    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    results = hands.process(image_rgb)

    hand_landmarks = results.multi_hand_landmarks

    handedness = results.multi_handedness

    draw_hand_landmarks(image, hand_landmarks)

    if hand_landmarks and handedness:
        for hand_no, hand_info in enumerate(handedness):
            hand_label = hand_info.classification[0].label
            identificador_joia(image, hand_landmarks, hand_no, hand_label)

    cv2.imshow("controlador de mídia", image)

    key = cv2.waitKey(1)
    if key == 32:
        break

hands.close()
cap.release()
cv2.destroyAllWindows()