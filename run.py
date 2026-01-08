import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import cv2
import os
from datetime import datetime
import threading
from PIL import Image, ImageTk
from mtcnn import MTCNN
import numpy as np
import pickle
from keras_facenet import FaceNet


class FaceCollectionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Thu thập và xử lý dữ liệu khuôn mặt")
        self.root.geometry("800x600")

        # Khởi tạo thư mục và mô hình
        self.FACE_FOLDER = 'faces'
        os.makedirs(self.FACE_FOLDER, exist_ok=True)

        # Khởi tạo MTCNN và FaceNet
        self.detector = MTCNN()
        self.embedder = FaceNet()

        # Biến điều khiển camera
        self.is_camera_active = False
        self.current_person = None
        self.cap = None

        self.setup_gui()
        self.update_person_list()

    def setup_gui(self):
        # Main container
        main_container = ttk.Frame(self.root)
        main_container.pack(fill='both', expand=True, padx=10, pady=10)

        # Left panel - Controls
        left_panel = ttk.Frame(main_container)
        left_panel.pack(side='left', fill='y', padx=(0, 10))

        # Person name input
        ttk.Label(left_panel, text="Tên người:").pack(pady=(0, 5))
        self.name_entry = ttk.Entry(left_panel)
        self.name_entry.pack(fill='x', pady=(0, 10))

        # Control buttons
        ttk.Button(left_panel, text="Thêm người mới", command=self.add_person).pack(fill='x', pady=5)
        ttk.Button(left_panel, text="Chọn ảnh từ máy", command=self.select_images).pack(fill='x', pady=5)
        ttk.Button(left_panel, text="Chọn thư mục ảnh", command=self.select_folder).pack(fill='x', pady=5)
        ttk.Button(left_panel, text="Tạo Embeddings", command=self.generate_embeddings).pack(fill='x', pady=5)

        # Camera controls
        self.camera_button = ttk.Button(left_panel, text="Bật camera", command=self.toggle_camera)
        self.camera_button.pack(fill='x', pady=5)
        self.capture_button = ttk.Button(left_panel, text="Chụp ảnh", command=self.capture_image, state='disabled')
        self.capture_button.pack(fill='x', pady=5)

        # Person list
        ttk.Label(left_panel, text="Danh sách người:").pack(pady=(10, 5))
        self.person_listbox = tk.Listbox(left_panel, height=10)
        self.person_listbox.pack(fill='both', expand=True)
        self.person_listbox.bind('<<ListboxSelect>>', self.on_select_person)
        ttk.Button(left_panel, text="Xóa người dùng", command=self.delete_person).pack(fill='x', pady=5)

        # Right panel - Display
        right_panel = ttk.Frame(main_container)
        right_panel.pack(side='left', fill='both', expand=True)

        # Camera/Image display
        self.display_label = ttk.Label(right_panel)
        self.display_label.pack(pady=10)

        # Status and info
        self.status_label = ttk.Label(right_panel, text="Trạng thái: Chờ...")
        self.status_label.pack(pady=5)

        # Progress info
        self.progress_label = ttk.Label(right_panel, text="")
        self.progress_label.pack(pady=5)


    def generate_embeddings(self):
        def process():
            known_embeddings = []
            class_names = []
            total_processed = 0

            # Duyệt qua từng thư mục (mỗi thư mục là một người)
            for person_name in os.listdir(self.FACE_FOLDER):
                person_path = os.path.join(self.FACE_FOLDER, person_name)
                if not os.path.isdir(person_path):
                    continue

                # Duyệt qua từng ảnh trong thư mục của người đó
                for image_name in os.listdir(person_path):
                    image_path = os.path.join(person_path, image_name)
                    image = cv2.imread(image_path)

                    if image is None:
                        print(f"Không thể đọc ảnh: {image_path}")
                        continue

                    # Phát hiện khuôn mặt
                    detections = self.detector.detect_faces(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
                    if len(detections) == 0:
                        print(f"Không phát hiện khuôn mặt trong ảnh: {image_path}")
                        continue

                    # Cắt khuôn mặt đầu tiên được phát hiện
                    x, y, w, h = detections[0]['box']
                    x, y = max(0, x), max(0, y)
                    face = image[y:y + h, x:x + w]

                    # Trích xuất đặc trưng khuôn mặt
                    embedding = self.embedder.embeddings([face])[0]
                    known_embeddings.append(embedding)
                    class_names.append(person_name)

                    total_processed += 1
                    self.progress_label.config(text=f"Đã xử lý: {total_processed} ảnh")

            # Lưu embeddings và class names vào file
            with open('face_embeddings.pkl', 'wb') as f:
                pickle.dump(known_embeddings, f)

            with open('class_names.pkl', 'wb') as f:
                pickle.dump(class_names, f)

            messagebox.showinfo("Hoàn thành", "Đã tạo xong face_embeddings.pkl và class_names.pkl!")
            self.progress_label.config(text="")

        # Chạy xử lý trong thread riêng
        thread = threading.Thread(target=process)
        thread.start()

    def add_person(self):
        # Lấy tên từ input và chuẩn hóa
        name = self.name_entry.get().strip()

        # Kiểm tra tên rỗng
        if not name:
            messagebox.showwarning("Cảnh báo", "Vui lòng nhập tên người!")
            return

        # Kiểm tra độ dài tên
        if len(name) < 2:
            messagebox.showwarning("Cảnh báo", "Tên người phải có ít nhất 2 ký tự!")
            return

        # Kiểm tra ký tự đặc biệt và số trong tên
        if not name.replace(" ", "").isalpha():
            messagebox.showwarning("Cảnh báo", "Tên người không được chứa số hoặc ký tự đặc biệt!")
            return

        # Chuyển tên về dạng chuẩn (viết hoa chữ đầu mỗi từ)
        name = " ".join(word.capitalize() for word in name.split())

        # Kiểm tra tên trùng (không phân biệt hoa thường)
        existing_names = [person.lower() for person in os.listdir(self.FACE_FOLDER)]
        if name.lower() in existing_names:
            messagebox.showwarning("Cảnh báo", f"Tên '{name}' đã tồn tại trong hệ thống!\nVui lòng chọn tên khác.")
            return

        try:
            # Tạo thư mục cho người mới
            person_dir = os.path.join(self.FACE_FOLDER, name)
            os.makedirs(person_dir)

            # Cập nhật giao diện
            self.update_person_list()
            self.name_entry.delete(0, tk.END)
            self.status_label.config(text=f"Trạng thái: Đã thêm người dùng {name}")
            messagebox.showinfo("Thành công", f"Đã thêm người dùng {name}")

        except Exception as e:
            messagebox.showerror("Lỗi", f"Không thể thêm người dùng: {str(e)}")

    def update_person_list(self):
        self.person_listbox.delete(0, tk.END)
        for person in os.listdir(self.FACE_FOLDER):
            self.person_listbox.insert(tk.END, person)

    def delete_person(self):
        # Kiểm tra xem đã chọn người dùng chưa
        if not self.current_person:
            messagebox.showwarning("Cảnh báo", "Vui lòng chọn người dùng cần xóa!")
            return

        # Hiển thị hộp thoại xác nhận
        confirm = messagebox.askyesno(
            "Xác nhận xóa",
            f"Bạn có chắc chắn muốn xóa người dùng {self.current_person} và tất cả dữ liệu liên quan không?"
        )

        if confirm:
            try:
                # Đường dẫn thư mục của người dùng
                person_path = os.path.join(self.FACE_FOLDER, self.current_person)

                # Xóa tất cả file trong thư mục
                for file in os.listdir(person_path):
                    file_path = os.path.join(person_path, file)
                    os.remove(file_path)

                # Xóa thư mục
                os.rmdir(person_path)

                # Reset current_person
                self.current_person = None

                # Cập nhật danh sách và thông báo
                self.update_person_list()
                self.status_label.config(text="Trạng thái: Chờ...")
                messagebox.showinfo("Thành công", "Đã xóa người dùng thành công!")

                # Nếu đang bật camera thì tắt đi
                if self.is_camera_active:
                    self.stop_camera()

            except Exception as e:
                messagebox.showerror("Lỗi", f"Không thể xóa người dùng: {str(e)}")

    def on_select_person(self, event):
        if self.person_listbox.curselection():
            self.current_person = self.person_listbox.get(self.person_listbox.curselection())
            self.status_label.config(text=f"Đã chọn: {self.current_person}")

    def select_images(self):
        if not self.current_person:
            messagebox.showwarning("Cảnh báo", "Vui lòng chọn người dùng trước!")
            return

        files = filedialog.askopenfilenames(
            title="Chọn ảnh",
            filetypes=[("Image files", "*.jpg *.jpeg *.png")]
        )

        if files:
            self.process_images(files)

    def select_folder(self):
        if not self.current_person:
            messagebox.showwarning("Cảnh báo", "Vui lòng chọn người dùng trước!")
            return

        folder_path = filedialog.askdirectory(title="Chọn thư mục ảnh")
        if folder_path:
            image_paths = [
                os.path.join(folder_path, f)
                for f in os.listdir(folder_path)
                if f.lower().endswith(('.jpg', '.jpeg', '.png'))
            ]
            if image_paths:
                self.process_images(image_paths)
            else:
                messagebox.showwarning("Cảnh báo", "Không tìm thấy ảnh trong thư mục đã chọn!")

    def process_images(self, image_paths):
        def process():
            total_faces = 0
            for image_path in image_paths:
                try:
                    # Đọc ảnh
                    image = cv2.imread(image_path)
                    if image is None:
                        continue

                    # Phát hiện khuôn mặt bằng MTCNN
                    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                    results = self.detector.detect_faces(rgb_image)

                    # Xử lý từng khuôn mặt
                    for idx, result in enumerate(results):
                        x, y, w, h = result['box']
                        x, y = max(0, x), max(0, y)
                        face_image = rgb_image[y:y + h, x:x + w]

                        # Lưu ảnh
                        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                        filename = f"{self.current_person}_{timestamp}_{idx + 1}.jpg"
                        output_path = os.path.join(self.FACE_FOLDER, self.current_person, filename)
                        cv2.imwrite(output_path, cv2.cvtColor(face_image, cv2.COLOR_RGB2BGR))
                        total_faces += 1

                        # Cập nhật tiến trình
                        self.progress_label.config(
                            text=f"Đã xử lý: {total_faces} khuôn mặt"
                        )

                except Exception as e:
                    print(f"Lỗi xử lý {image_path}: {str(e)}")

            messagebox.showinfo("Hoàn thành", f"Đã trích xuất {total_faces} khuôn mặt")
            self.progress_label.config(text="")

        # Chạy xử lý trong thread riêng
        thread = threading.Thread(target=process)
        thread.start()

    def toggle_camera(self):
        if not self.current_person:
            messagebox.showwarning("Cảnh báo", "Vui lòng chọn người dùng trước!")
            return

        if self.is_camera_active:
            self.stop_camera()
        else:
            self.start_camera()

    def start_camera(self):
        self.cap = cv2.VideoCapture(0)
        if self.cap.isOpened():
            self.is_camera_active = True
            self.camera_button.config(text="Tắt camera")
            self.capture_button.config(state='normal')
            self.update_camera()
        else:
            messagebox.showerror("Lỗi", "Không thể kết nối camera!")

    def stop_camera(self):
        self.is_camera_active = False
        self.camera_button.config(text="Bật camera")
        self.capture_button.config(state='disabled')
        if self.cap:
            self.cap.release()
            self.display_label.config(image='')

    def update_camera(self):
        if self.is_camera_active:
            ret, frame = self.cap.read()
            if ret:
                # Phát hiện khuôn mặt bằng MTCNN
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = self.detector.detect_faces(rgb_frame)

                # Vẽ khung cho các khuôn mặt
                for result in results:
                    x, y, w, h = result['box']
                    x, y = max(0, x), max(0, y)
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

                # Chuyển đổi màu và hiển thị
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = Image.fromarray(frame)
                photo = ImageTk.PhotoImage(image=image)
                self.display_label.config(image=photo)
                self.display_label.image = photo

                self.root.after(10, self.update_camera)

    def capture_image(self):
        if not self.is_camera_active:
            return

        ret, frame = self.cap.read()
        if ret:
            # Phát hiện và lưu khuôn mặt bằng MTCNN
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.detector.detect_faces(rgb_frame)

            faces_saved = 0
            for idx, result in enumerate(results):
                x, y, w, h = result['box']
                x, y = max(0, x), max(0, y)
                face_image = rgb_frame[y:y + h, x:x + w]

                # Lưu ảnh
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"{self.current_person}_{timestamp}_{idx + 1}.jpg"
                output_path = os.path.join(self.FACE_FOLDER, self.current_person, filename)
                cv2.imwrite(output_path, cv2.cvtColor(face_image, cv2.COLOR_RGB2BGR))
                faces_saved += 1

            if faces_saved > 0:
                self.status_label.config(text=f"Đã lưu {faces_saved} khuôn mặt")
            else:
                self.status_label.config(text="Không tìm thấy khuôn mặt!")

    def __del__(self):
        if self.cap and self.cap.isOpened():
            self.cap.release()


if __name__ == "__main__":
    root = tk.Tk()
    app = FaceCollectionApp(root)
    root.mainloop()