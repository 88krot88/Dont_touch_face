import cv2
import numpy as np
import os
import platform
import sys
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk

try:
    import mediapipe as mp

    mp_hands = mp.solutions.hands
    mp_pose = mp.solutions.pose
    mp_drawing = mp.solutions.drawing_utils
except ModuleNotFoundError:
    print("Ошибка: mediapipe не установлен. Установите с помощью 'pip install mediapipe'.")
    sys.exit(1)

# Глобальные настройки
enable_sound = True  # Включение звукового сигнала
enable_error = True  # Включение вывода ошибок

# Функция для воспроизведения звукового сигнала
if platform.system() == "Windows":
    try:
        import winsound

        def play_beep():
            frequency = 2500  # Частота звука (Гц)
            duration = 500  # Длительность звука (мс)
            winsound.Beep(frequency, duration)

    except ModuleNotFoundError:
        print("Модуль winsound не найден, звуковой сигнал отключен.")
        def play_beep():
            pass
else:
    def play_beep():
        os.system("echo -e '\a'")  # Альтернативный сигнал для Unix/Mac


# Функция для проверки, касается ли рука лица
def is_touching_face(hand_landmarks, pose_landmarks):
    if hand_landmarks and pose_landmarks:
        nose = pose_landmarks.landmark[mp_pose.PoseLandmark.NOSE]

        # Получаем координаты кончиков пальцев
        fingertips = [
            hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_TIP],   # Большой палец
            hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP],  # Указательный
            hand_landmarks.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_TIP], # Средний
            hand_landmarks.landmark[mp_hands.HandLandmark.RING_FINGER_TIP],   # Безымянный
            hand_landmarks.landmark[mp_hands.HandLandmark.PINKY_TIP]          # Мизинец
        ]

        # Проверяем расстояние каждого пальца до носа
        for fingertip in fingertips:
            dist_x = abs(fingertip.x - nose.x)
            dist_y = abs(fingertip.y - nose.y)

            if dist_x < 0.2 and dist_y < 0.2:  # Увеличил порог чувствительности
                return True
    return False


# Класс для GUI
class App:
    def __init__(self, root):
        self.root = root
        self.root.title("Face Touch Detection")
        self.root.geometry("800x600")

        # Переменные для настроек
        self.enable_sound = tk.BooleanVar(value=enable_sound)
        self.enable_error = tk.BooleanVar(value=enable_error)

        # Создание интерфейса
        self.create_widgets()

        # Запуск камеры
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            print("Ошибка: Не удалось открыть камеру.")
            sys.exit(1)

        # Запуск обработки видео
        self.process_video()

    def create_widgets(self):
        # Панель настроек
        settings_frame = ttk.LabelFrame(self.root, text="Настройки", padding=10)
        settings_frame.pack(side=tk.LEFT, fill=tk.Y, padx=10, pady=10)

        ttk.Checkbutton(settings_frame, text="Включить звук", variable=self.enable_sound).pack(pady=5)
        ttk.Checkbutton(settings_frame, text="Включить ошибки", variable=self.enable_error).pack(pady=5)
        ttk.Button(settings_frame, text="Закрыть", command=self.root.destroy).pack(pady=10)

        # Панель видео
        self.video_frame = ttk.LabelFrame(self.root, text="Камера", padding=10)
        self.video_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=10, pady=10)

        self.video_label = ttk.Label(self.video_frame)
        self.video_label.pack(fill=tk.BOTH, expand=True)

    def process_video(self):
        ret, frame = self.cap.read()
        if ret:
            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image.flags.writeable = False

            # Обработка изображения
            with mp_hands.Hands(min_detection_confidence=0.7) as hands, \
                    mp_pose.Pose(min_detection_confidence=0.7) as pose:
                pose_results = pose.process(image)
                hand_results = hands.process(image)

                image.flags.writeable = True
                image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

                # Проверка касания лица
                if hand_results.multi_hand_landmarks and pose_results.pose_landmarks:
                    for hand_landmarks in hand_results.multi_hand_landmarks:
                        if is_touching_face(hand_landmarks, pose_results.pose_landmarks):
                            if self.enable_error.get():
                                print("Ошибка: Вы касаетесь лица!")
                            if self.enable_sound.get():
                                play_beep()

                # Отрисовка ключевых точек
                if hand_results.multi_hand_landmarks:
                    for hand_landmarks in hand_results.multi_hand_landmarks:
                        mp_drawing.draw_landmarks(image, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                if pose_results.pose_landmarks:
                    mp_drawing.draw_landmarks(image, pose_results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

            # Отображение кадра в Tkinter
            img = Image.fromarray(image)
            imgtk = ImageTk.PhotoImage(image=img)
            self.video_label.imgtk = imgtk
            self.video_label.configure(image=imgtk)

        # Повторный вызов через 10 мс
        self.root.after(10, self.process_video)

    def __del__(self):
        if self.cap.isOpened():
            self.cap.release()


if __name__ == "__main__":
    root = tk.Tk()
    app = App(root)
    root.mainloop()
