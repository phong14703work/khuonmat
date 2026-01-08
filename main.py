import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import cv2
import numpy as np
from PIL import Image, ImageTk
from mtcnn import MTCNN
from keras_facenet import FaceNet
from datetime import datetime, timedelta
import pandas as pd
import os
import pickle


class FaceAttendanceApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Face Attendance System")
        self.root.geometry("1000x1000")

        # Load FaceNet và embeddings
        self.embedder = FaceNet()
        with open('face_embeddings.pkl', 'rb') as f:
            self.known_embeddings = pickle.load(f)

        # Load class names
        with open('class_names.pkl', 'rb') as f:
            self.class_names = pickle.load(f)

        # Khởi tạo MTCNN
        self.detector = MTCNN()

        # Khởi tạo camera
        self.cap = None
        self.current_image = None
        self.image_mode = False

        # Biến theo dõi điểm danh
        self.last_attendance = {}  # {name: last_attendance_time}
        self.attendance_threshold = timedelta(seconds=5)

        self.setup_gui()
        self.update_frame()

    def setup_gui(self):
        # GUI setup
        main_frame = ttk.Frame(self.root)
        main_frame.pack(expand=True, fill='both', padx=10, pady=10)

        # Frame cho video/image
        self.video_label = ttk.Label(main_frame)
        self.video_label.pack(pady=10)

        # Frame cho các nút điều khiển nguồn
        source_frame = ttk.LabelFrame(main_frame, text="Nguồn")
        source_frame.pack(pady=5, fill='x')

        ttk.Button(source_frame, text="Mở Camera", command=self.start_camera).pack(side='left', padx=5, pady=5)
        ttk.Button(source_frame, text="Tắt Camera", command=self.stop_camera).pack(side='left', padx=5, pady=5)
        ttk.Button(source_frame, text="Chọn Ảnh", command=self.select_image).pack(side='left', padx=5, pady=5)
        ttk.Button(source_frame, text="Xử lý Ảnh", command=self.process_current_image).pack(side='left', padx=5, pady=5)

        # Frame cho danh sách điểm danh
        attendance_frame = ttk.LabelFrame(main_frame, text="Danh sách điểm danh")
        attendance_frame.pack(pady=5, fill='both', expand=True)

        self.attendance_text = tk.Text(attendance_frame, height=10, width=50)
        self.attendance_text.pack(pady=5, padx=5, fill='both', expand=True)

        # Frame cho các nút điều khiển chức năng
        control_frame = ttk.Frame(main_frame)
        control_frame.pack(pady=10)

        ttk.Button(control_frame, text="Bắt đầu Điểm Danh", command=self.start_attendance).pack(side='left', padx=5)
        ttk.Button(control_frame, text="Dừng Điểm Danh", command=self.stop_attendance).pack(side='left', padx=5)
        ttk.Button(control_frame, text="Xuất CSV", command=self.export_attendance).pack(side='left', padx=5)

        self.status_label = ttk.Label(main_frame, text="Trạng thái: Chờ...")
        self.status_label.pack(pady=5)

        self.is_running = False
        self.attendance_records = []

    def start_camera(self):
        if self.cap is None:
            self.cap = cv2.VideoCapture(0)
            if self.cap.isOpened():
                self.image_mode = False
                self.status_label.config(text="Trạng thái: Camera đang hoạt động")
            else:
                messagebox.showerror("Lỗi", "Không thể mở camera!")
                self.cap = None

    def stop_camera(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None
            self.status_label.config(text="Trạng thái: Camera đã tắt")
        self.video_label.configure(image='')

    def select_image(self):
        file_path = filedialog.askopenfilename(
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.gif *.tiff")]
        )
        if file_path:
            try:
                self.current_image = cv2.imread(file_path)
                if self.current_image is None:
                    raise Exception("Không thể đọc file ảnh")

                self.image_mode = True
                if self.cap is not None:
                    self.stop_camera()

                # Hiển thị ảnh đã chọn
                self.display_image(self.current_image)
                self.status_label.config(text="Trạng thái: Đã tải ảnh")
            except Exception as e:
                messagebox.showerror("Lỗi", f"Không thể mở ảnh: {str(e)}")

    def process_current_image(self):
        if self.current_image is not None and self.image_mode:
            processed_frame = self.detect_and_recognize_faces(self.current_image.copy())
            self.display_image(processed_frame)
        else:
            messagebox.showwarning("Cảnh báo", "Vui lòng chọn ảnh trước!")

    def display_image(self, frame):
        frame = cv2.resize(frame, (640, 480))
        photo = self.convert_frame_to_photo(frame)
        self.video_label.configure(image=photo)
        self.video_label.image = photo

    def detect_and_recognize_faces(self, frame):
        current_time = datetime.now()
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        detections = self.detector.detect_faces(rgb_frame)

        for detection in detections:
            x, y, w, h = detection['box']
            x, y = max(0, x), max(0, y)  # Đảm bảo tọa độ hợp lệ
            face_img = rgb_frame[y:y + h, x:x + w]

            # Trích xuất đặc trưng
            face_embedding = self.embedder.embeddings([face_img])[0]

            # So sánh với embeddings đã biết
            distances = np.linalg.norm(
                [face_embedding - emb for emb in self.known_embeddings], axis=1)
            min_distance = np.min(distances)
            best_match = np.argmin(distances)

            if min_distance < 0.8:  # Ngưỡng nhận diện
                name = self.class_names[best_match]
                if name not in self.last_attendance or \
                        (current_time - self.last_attendance[name]) > self.attendance_threshold:
                    self.last_attendance[name] = current_time
                    self.add_attendance_record(name)

                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(frame, f"{name} ({min_distance:.2f})",
                            (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                            (0, 255, 0), 2)
            else:
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 2)
                cv2.putText(frame, "Unknown", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX,
                            0.9, (0, 0, 255), 2)

        return frame

    def add_attendance_record(self, name):
        current_time = datetime.now()
        record = {'Name': name, 'Date': current_time.strftime('%Y-%m-%d'), 'Time': current_time.strftime('%H:%M:%S')}
        self.attendance_records.append(record)

        self.attendance_text.insert('end', f"{record['Date']} {record['Time']} - {name}\n")
        self.attendance_text.see('end')

    def convert_frame_to_photo(self, frame):
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb_frame)
        return ImageTk.PhotoImage(image=pil_image)

    def update_frame(self):
        if self.is_running and not self.image_mode and self.cap is not None and self.cap.isOpened():
            ret, frame = self.cap.read()
            if ret:
                frame = self.detect_and_recognize_faces(frame)
                frame = cv2.resize(frame, (640, 480))
                photo = self.convert_frame_to_photo(frame)
                self.video_label.configure(image=photo)
                self.video_label.image = photo

        self.root.after(10, self.update_frame)

    def start_attendance(self):
        self.is_running = True
        self.status_label.config(text="Trạng thái: Đang điểm danh...")

    def stop_attendance(self):
        self.is_running = False
        self.status_label.config(text="Trạng thái: Đã dừng điểm danh")

    def export_attendance(self):
        if not self.attendance_records:
            messagebox.showwarning("Thông báo", "Chưa có dữ liệu điểm danh!")
            return

        try:
            df = pd.DataFrame(self.attendance_records)
            filename = f"attendance_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
            df.to_csv(filename, index=False, encoding='utf-8-sig')
            messagebox.showinfo("Thành công", f"Đã xuất file {filename}")
        except Exception as e:
            messagebox.showerror("Lỗi", f"Không thể xuất file: {str(e)}")

    def __del__(self):
        if self.cap is not None and self.cap.isOpened():
            self.cap.release()


if __name__ == "__main__":
    root = tk.Tk()
    app = FaceAttendanceApp(root)
    root.mainloop()