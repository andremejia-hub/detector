import cv2
import numpy as np
from tensorflow.keras.models import load_model

model = load_model("modelo_mnist.h5")
cap = cv2.VideoCapture(0)

from collections import deque, Counter
historial = deque(maxlen=10)

while True:
    ret, frame = cap.read()
    cv2.rectangle(frame, (100, 100), (300, 300), (255, 0, 0), 2)
    roi = frame[100:300, 100:300]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    thresh = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        11, 2
    )

    kernel = np.ones((2,2), np.uint8)
    thresh = cv2.dilate(thresh, kernel, iterations=1)

    contours, _ = cv2.findContours(
        thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    if contours:
        c = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(c)
        digit = thresh[y:y+h, x:x+w]
        resized = cv2.resize(digit, (28, 28))
    else:
        resized = cv2.resize(thresh, (28, 28))

    normalized = resized / 255.0
    reshaped = normalized.reshape(1, 28, 28, 1)

    pred = model.predict(reshaped)
    numero = np.argmax(pred)
    historial.append(numero)

    if len(historial) == historial.maxlen:
        numero_estable = Counter(historial).most_common(1)[0][0]
    else:
        numero_estable = numero

    prob = np.max(pred)
    if prob > 0.8:
        texto = f"{numero_estable} ({prob:.2f})"
    else:
        texto = "..."

    cv2.putText(frame, texto, (100, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0,255,0), 2)

    cv2.imshow("Reconocimiento", frame)
    cv2.imshow("Procesado", resized)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()