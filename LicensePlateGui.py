from importlib.resources import files
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from tkinter import font
from turtle import title

import cv2
from PIL import Image, ImageTk
import csv
import os
import threading
from datetime import datetime, timezone

from matplotlib import scale, text
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from matplotlib.pylab import size
from matplotlib.pylab import size
from matplotlib.pyplot import draw, show, title
from IdentifiedByPhoto import process_image
from IdentifiedViaCamera import recognize_license_plate_from_camera
from add_missing_data import interpolate_bounding_boxes
from storage import init_db, add_plate_to_list, remove_plate_from_list, get_alerts, get_list_items, query_events
from llm_query import answer_query, generate_report_text, generate_report_chat_reply
from report_data import build_report_data
from Video_recognition import main as process_video_from_file
from add_missing_data import main as add_missing_data_main
from visualize import main as visualize_main

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
THEME = {
    "bg": "#e6e6e6",
    "primary": "#4f6f86",
    "sidebar": "#1f4e6b",
    "card": "#ffffff",
    "border": "#cfd8dc",
    "text": "#263238",
    "accent": "#4c8bf5",
    "success": "#4CAF50",
    "danger": "#F44336"
}

class LicensePlateApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Hệ Thống Nhận Diện Biển Số Xe")
        self.root.geometry("1400x800")
        self.root.resizable(False, False)

# Layout dạng grid
      

        self.video_session_ts = None
        self.refresh_task_id = None  # Biến lưu ID của tác vụ after
        self.video_running = False  # Biến để theo dõi trạng thái video
        self.last_alert_id = 0
        self.list_window = None
        self.llm_window = None
        self.report_window = None
        self.report_canvas = None
        self.report_text = None
        self.report_range_var = None
        self.report_source_var = None
        self.report_data = None
        self.report_chat_history = []
        self.report_chat_display = None
        self.report_chat_entry = None
        self.report_busy = False
        init_db()

        # Tạo giao diện
        self.create_widgets()
        self.refresh_alerts()
    def create_text_icon(self, text, bg="#1f4e6b", fg="white", size=48):
        from PIL import Image, ImageDraw, ImageFont

        img = Image.new("RGBA", (size, size), bg)
        draw = ImageDraw.Draw(img)
        try:
            font = ImageFont.truetype("arial.ttf", int(size * 0.6))
        except:
            font = ImageFont.load_default()
    
        w, h = draw.textbbox((0, 0), text, font=font)[2:]
        draw.text(
        ((size - w) / 2, (size - h) / 2),
        text,
        fill=fg,
        font=font
    )

        return ImageTk.PhotoImage(img)


    def create_widgets(self):
        self.icon_monitor = self.create_text_icon("👁", size=60)
        self.create_text_icon("📊", bg="#2c3e50")

        self.icon_list = self.create_text_icon("📋")
        self.icon_stats = self.create_text_icon("📊")

        # ===== TITLE =====
        title = tk.Label(
            self.root,
            text="Hệ thống nhận diện biển số xe phát triển bởi nhóm 10",
            bg="black", fg="white",
            font=("Arial", 16, "bold")
        )
         # ===== MAIN CONTENT =====
        self.main_frame = tk.Frame(self.root, bg="white")
        self.main_frame.place(x=180, y=40, width=1220, height=760)
        title.place(x=0, y=0, relwidth=1, height=40)
        # ===== RIGHT PANEL =====
        self.right_panel = tk.Frame(self.main_frame, bg="white")
        self.right_panel.place(x=800, y=60, width=380, height=650)

        card_list = tk.Frame(self.right_panel, bg="white", bd=1, relief="solid")
        card_list.pack(fill="x", pady=10)

        tk.Label(
            card_list,
            text="Danh sách biển số",
            font=("Arial", 12, "bold"),
            bg="white"
        ).pack(pady=5)
        self.license_plate_listbox = tk.Listbox(card_list, font=("Arial", 11))
        self.license_plate_listbox.pack(padx=10, pady=5, fill="x")

        card_alert = tk.Frame(self.right_panel, bg="white", bd=1, relief="solid")
        card_alert.pack(fill="x", pady=10)

        tk.Label(
            card_alert,
            text="Cảnh báo WL / BL",
            font=("Arial", 12, "bold"),
            bg="white"
        ).pack(pady=5)

        self.alert_listbox = tk.Listbox(card_alert, font=("Arial", 10), height=4)
        self.alert_listbox.pack(padx=10, pady=5, fill="x") 

     # ===== NAV BAR =====
        self.nav_frame = tk.Frame(self.root, bg="#1f4e6b")
        self.nav_frame.place(x=0, y=40, width=180, height=760)

        tk.Label(
            self.nav_frame,
            text="NAMEAPP",
            bg="#1f4e6b", fg="white",
            font=("Arial", 12, "bold")
        ).pack(pady=20)
        def nav_btn(text, command=None):
            return tk.Button(
            self.nav_frame,
            text=text,
            anchor="w",
            bg="#1f4e6b",
            fg="white",
            bd=0,
            relief="flat",
            font=("Arial", 15, "bold"),   #
            padx=25,
            pady=20,                     #
            activebackground="#16384f",
            activeforeground="white",
            command=command
    )



        nav_btn("📷  Giám sát", command=self.process_camera)\
        .pack(fill="x", padx=10, pady=10)

        nav_btn("📋  Danh sách", command=self.show_list_window)\
            .pack(fill="x", padx=10, pady=10)

        nav_btn("📊  Thống kê", command=self.show_report_window)\
    .pack(fill="x", padx=10, pady=10)


       

        toolbar = tk.Frame(self.main_frame, bg="#e6e6e6", height=55)
        toolbar.pack(fill="x",side="top")

        toolbar_font = ("Arial", 13, "bold")

        # ===== 3 KHUNG CHIA CỘT =====
        left_box = tk.Frame(toolbar, bg="#e6e6e6")
        center_box = tk.Frame(toolbar, bg="#e6e6e6")
        right_box = tk.Frame(toolbar, bg="#e6e6e6")

        left_box.pack(side="left", expand=True)
        center_box.pack(side="left", expand=True)
        right_box.pack(side="right", expand=True)

        # ===== NÚT BÊN TRÁI (CANH TỪ GIỮA RA TRÁI) =====
        tk.Button(
            left_box,
            text="Nhận diện camera",
            font=toolbar_font,
            padx=14,
            command=self.process_camera
        ).pack(side="left", padx=10, pady=8)

        tk.Button(
            left_box,
            text="Nhận diện video",
            font=toolbar_font,
            padx=14,
            command=self.process_video
        ).pack(side="left", padx=10, pady=8)

        tk.Button(
            left_box,
            text="Nhận diện ảnh",
            font=toolbar_font,
            padx=14,
            command=self.process_image
        ).pack(side="left", padx=10, pady=8)

        # ===== NÚT BÊN PHẢI =====
        tk.Button(
            right_box,
            text="Báo cáo",
            font=toolbar_font,
            padx=18,
            command=self.show_report_window
        ).pack(side="right", padx=10, pady=8)

        # ===== IMAGE VIEW =====
        self.image_label = tk.Label(
        self.main_frame,
        text="Khu vực hiển thị kết quả",
            relief="solid",
            bg="white"
        )
        self.image_label.place(x=20, y=70, width=760, height=420)
    
       
        # ===== MANAGE LIST (GIỮA – DƯỚI ẢNH) =====
        self.manage_frame = tk.Frame(
            self.main_frame,
            bg="white",
            bd=1,
            relief="solid"
        )
        self.manage_frame.place(x=20, y=510, width=760, height=180)


        self.list_entry = tk.Entry(self.manage_frame, font=("Arial", 11))
        self.list_entry.pack(padx=10, pady=5, fill="x")

        btn_row = tk.Frame(self.manage_frame, bg="white")
        btn_row.pack(pady=8)

        tk.Button(
            btn_row,
            text="Thêm WL",
            width=12,
            command=self.add_to_whitelist
        ).pack(side="left", padx=8)

        tk.Button(
            btn_row,
            text="Thêm BL",
            width=12,
            command=self.add_to_blacklist
        ).pack(side="left", padx=8)

        tk.Button(
            self.manage_frame,
            text="🗑 Xóa",
            width=26,
            command=self.remove_from_list
        ).pack(pady=10)

        header = tk.Frame(self.manage_frame, bg="white")
        header.pack(fill="x", padx=10, pady=(8, 4))

        tk.Label(
            header,
            text="Quản lý danh sách",
            font=("Arial", 14, "bold"),
            bg="white"
        ).pack(side="left")

        tk.Button(
            header,
            text="Xem",
            width=8,
            command=self.show_list_window
        ).pack(side="right")

        # ===== PROGRESS WIDGETS (BẮT BUỘC CÓ) =====
        self.progress_label = tk.Label(
            self.main_frame,
            text="",
            fg="blue",
            bg="white",
            font=("Arial", 11)
        )

        self.show_video_button = tk.Button(
            self.main_frame,
            text="Hiển thị video",
            command=self.display_full_video
        )
        # ================== VIỆC 2: CLICK TRÊN BẢNG ==================

    def on_table_click(self, event):
        region = self.table.identify("region", event.x, event.y)
        if region != "cell":
            return

        row_id = self.table.identify_row(event.y)
        col_id = self.table.identify_column(event.x)

        if not row_id:
            return

        values = self.table.item(row_id, "values")
        plate = values[0]
        status = values[1]

        # Cột Xóa
        if col_id == "#4":
            self._handle_delete_plate(plate)

        # Cột Sửa
        elif col_id == "#5":
            self._handle_edit_plate(plate, status)
    def on_table_hover(self, event):
        region = self.table.identify("region", event.x, event.y)
        if region != "cell":
            self.table.config(cursor="")
            return

        col = self.table.identify_column(event.x)
        if col in ("#4", "#5"):  # Xóa hoặc Sửa
            self.table.config(cursor="hand2")
        else:
            self.table.config(cursor="")

    def _handle_delete_plate(self, plate):
        if not messagebox.askyesno(
                "Xóa biển số",
                f"Bạn có chắc muốn xóa biển số:\n{plate} ?"
            ):
                return
        try:
            remove_plate_from_list("whitelist", plate)
            remove_plate_from_list("blacklist", plate)
            messagebox.showinfo("Thành công", f"Đã xóa {plate}")
            self.refresh_table()
        except Exception as e:
            messagebox.showerror("Lỗi", str(e))

    def _handle_edit_plate(self, plate, current_status):
        win = tk.Toplevel(self.list_window)
        win.title("Sửa trạng thái")
        win.geometry("300x180")
        win.resizable(False, False)

        tk.Label(
            win,
            text=f"Biển số: {plate}",
            font=("Arial", 11, "bold")
        ).pack(pady=10)

        status_var = tk.StringVar(value=current_status)

        ttk.Radiobutton(
            win,
            text="Whitelist",
            value="Whitelist",
            variable=status_var
        ).pack(anchor="w", padx=40)

        ttk.Radiobutton(
            win,
            text="Blacklist",
            value="Blacklist",
            variable=status_var
        ).pack(anchor="w", padx=40)

        def save():
            try:
                remove_plate_from_list("whitelist", plate)
                remove_plate_from_list("blacklist", plate)

                if status_var.get() == "Whitelist":
                    add_plate_to_list("whitelist", plate)
                else:
                    add_plate_to_list("blacklist", plate)

                win.destroy()
                self.refresh_table()
            except Exception as e:
                messagebox.showerror("Lỗi", str(e))

        tk.Button(
            win,
            text="Lưu",
            width=12,
            command=save
        ).pack(pady=15)


        

    def resize_image_to_label(self, img, label_width=760, label_height=420):
        img_w, img_h = img.size
        scale = min(label_width / img_w, label_height / img_h)

        new_w = int(img_w * scale)
        new_h = int(img_h * scale)

        img = img.resize((new_w, new_h), Image.LANCZOS)

            # Tạo canvas trắng để căn giữa
        background = Image.new("RGB", (label_width, label_height), "white")
        offset_x = (label_width - new_w) // 2
        offset_y = (label_height - new_h) // 2

        background.paste(img, (offset_x, offset_y))
        return background

    def toggle_progress_widgets(self, show):
        """Hiển thị hoặc ẩn các widget tiến trình và hiển thị video"""
        if not hasattr(self, "progress_label") or not hasattr(self, "show_video_button"):
            return

        if show:
            self.progress_label.place(x=20, y=700, width=600, height=25)
            self.show_video_button.place(x=640, y=700, width=140, height=30)
        else:
            self.progress_label.place_forget()
            self.show_video_button.place_forget()

    def display_full_video(self):
        self.stop_refresh_task()
        """Hiển thị toàn bộ video chạy"""
        output_video_path = './output_video/output_video.mp4'
        self.display_output_video(output_video_path)

    def stop_refresh_task(self):
        """Hủy tác vụ refresh danh sách biển số"""
        if self.refresh_task_id:
            self.root.after_cancel(self.refresh_task_id)
            self.refresh_task_id = None  # Đặt lại ID tác vụ

    def display_output_video(self, video_file):
        """Hiển thị video output trên giao diện Tkinter"""
        cap = cv2.VideoCapture(video_file)
        self.video_running = True  # Đánh dấu video đang chạy

        def update_frame():
            if not self.video_running:
                cap.release()
                return  # Dừng video nếu video_running là False

            ret, frame = cap.read()
            if not ret:
                cap.release()
                return  # Video đã kết thúc

            # Chuyển đổi frame thành ảnh RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(frame_rgb)
            img.thumbnail((650, 400))  # Điều chỉnh kích thước hiển thị

            # Chuyển ảnh thành ImageTk để hiển thị trên Tkinter
            self.displayed_image = ImageTk.PhotoImage(img)
            self.image_label.config(image=self.displayed_image)
            self.image_label.image = self.displayed_image  # Giữ ảnh để tránh bị thu hồi bộ nhớ

            # Tiếp tục cập nhật từng frame trong video
            self.root.after(30, update_frame)  # Cập nhật mỗi 30ms

        update_frame()  # Bắt đầu hiển thị video

    def process_camera(self):
        if self.video_running:
            # Nếu video đang chạy, dừng video
            self.stop_video()
        self.toggle_progress_widgets(False)
        """Xử lý nhận diện biển số qua camera"""

        # Xóa ảnh đã nhận diện hiển thị
        self.image_label.config(image='', text="Khu vực hiển thị kết quả")
        self.image_label.image = None

        # Xóa danh sách biển số đã nhận diện
        self.license_plate_listbox.delete(0, tk.END)

        threading.Thread(target=self.run_camera_recognition).start()

    def run_camera_recognition(self):
        """Chạy nhận diện biển số qua camera và tải kết quả"""
        self.load_license_plates_for_camera()  # Tải biển số ngay khi bắt đầu
        self.refresh_task_id = self.root.after(3000, self.refresh_license_plate_list)  # Lưu ID của tác vụ after

        # Bắt đầu nhận diện biển số qua camera
        recognize_license_plate_from_camera()

    def refresh_license_plate_list(self):
        """Tải lại danh sách biển số từ CSV sau mỗi 3s"""
        self.load_license_plates_for_camera()  # Tải lại biển số từ file CSV

        # Tiếp tục gọi lại sau 3 giây
        self.refresh_task_id = self.root.after(3000, self.refresh_license_plate_list)

    def _extract_plate_text(self, text):
        if not text:
            return ""
        if ":" in text:
            text = text.split(":", 1)[1]
        return text.strip()

    def _set_list_entry(self, text):
        if not hasattr(self, "list_entry"):
            return
        self.list_entry.delete(0, tk.END)
        self.list_entry.insert(0, text)

    def _get_plate_from_entry_or_selection(self):
        if hasattr(self, "list_entry"):
            entry_text = self.list_entry.get().strip()
            if entry_text:
                return entry_text

        selected = self.license_plate_listbox.curselection()
        if selected:
            selected_value = self.license_plate_listbox.get(selected)
            return self._extract_plate_text(selected_value)
        return ""

    def add_to_whitelist(self):
        plate = self._get_plate_from_entry_or_selection()
        if not plate:
            messagebox.showwarning("Danh sách", "Chưa có biển số để thêm.")
            return
        try:
            add_plate_to_list("whitelist", plate)
            messagebox.showinfo("Danh sách", f"Đã thêm vào danh sách WL: {plate}")
            self.show_list_window()
        except Exception as exc:
            messagebox.showerror("Danh sách", f"Thêm thất bại: {exc}")

    def add_to_blacklist(self):
        plate = self._get_plate_from_entry_or_selection()
        if not plate:
            messagebox.showwarning("Danh sách", "Chưa có biển số để thêm.")
            return
        try:
            add_plate_to_list("blacklist", plate)
            messagebox.showinfo("Danh sách", f"Đã thêm vào danh sách BL: {plate}")
            self.show_list_window()
        except Exception as exc:
            messagebox.showerror("Danh sách", f"Thêm thất bại: {exc}")

    def remove_from_list(self):
        plate = self._get_plate_from_entry_or_selection()
        if not plate:
            messagebox.showwarning("Danh sách", "Chưa có biển số để xóa.")
            return
        try:
            remove_plate_from_list("whitelist", plate)
            remove_plate_from_list("blacklist", plate)
            messagebox.showinfo("Danh sách", f"Đã xóa khỏi danh sách: {plate}")
            self.show_list_window()
        except Exception as exc:
            messagebox.showerror("Danh sách", f"Xóa thất bại: {exc}")

    def _close_list_window(self):
        if self.list_window is None:
            return
        self.list_window.destroy()
        self.list_window = None

    def show_list_window(self):
        if self.list_window and self.list_window.winfo_exists():
            self.list_window.lift()
            return

        win = tk.Toplevel(self.root)
        win.title("Danh sách biển số")
        win.geometry("1100x600")
        win.configure(bg="#e6e6e6")
        win.resizable(False, False)
        self.list_window = win

        # ===== HEADER =====
        header = tk.Frame(win, bg=THEME["primary"], height=56)

        header.pack(fill="x")

        tk.Label(
            header,
            text="Hệ thống nhận diện biển số xe",
            bg=THEME["primary"],
            fg="white",
            font=("Arial", 17, "bold")
        )


        # ===== FILTER BAR =====    
        filter_bar = tk.Frame(win, bg="#dcdcdc", height=50)
        filter_bar.pack(fill="x", padx=10, pady=5)

        self.filter_type = tk.StringVar(value="all")

        def filter_btn(text, value, color):
            return tk.Radiobutton(
            filter_bar,
            text=text,
            value=value,
            variable=self.filter_type,
            indicatoron=0,
            width=13,
            bg=color,
            fg="white",
            font=("Arial", 11, "bold"),
            activebackground=color,
            activeforeground="white",
            relief="flat",
            bd=0,
            command=self.refresh_table
    )


        filter_btn("✔ Tất cả", "all", "#4c8bf5").pack(side="left", padx=5)
        filter_btn("✔ Whitelist", "whitelist", "#4CAF50").pack(side="left", padx=5)
        filter_btn("✖ Blacklist", "blacklist", "#F44336").pack(side="left", padx=5)

        # Search
        self.search_var = tk.StringVar()
        tk.Entry(
            filter_bar,
            textvariable=self.search_var,
            font=("Arial", 11),
            width=30
        ).pack(side="left", padx=20)

        tk.Button(
            filter_bar,
            text="➕ Thêm",
            font=("Arial", 11, "bold"),
            bg=THEME["accent"],
            fg="white",
            activebackground=THEME["accent"],
            activeforeground="white",
            relief="flat",
            width=10
        ).pack(side="right", padx=10)


        # ===== TABLE =====
        table_frame = tk.Frame(win, bg="white")
        table_frame.pack(fill="both", expand=True, padx=10, pady=5)

        columns = ("plate", "status", "type", "delete", "edit")
        self.table = ttk.Treeview(
            table_frame,
            columns=columns,
            show="headings",
            height=15
        )
        self.table.tag_configure(
            "whitelist",
            foreground="#1b5e20",
            background="#e8f5e9"
        )

        self.table.tag_configure(
            "blacklist",
            foreground="#b71c1c",
            background="#ffebee"
        )


        self.table.heading("plate", text="Biển số xe")
        self.table.heading("status", text="Trạng thái")
        self.table.heading("type", text="Loại xe")
        self.table.heading("delete", text="Xóa")
        self.table.heading("edit", text="Sửa")

        self.table.column("plate", width=220)
        self.table.column("status", width=150)
        self.table.column("type", width=120)
        self.table.column("delete", width=80, anchor="center")
        self.table.column("edit", width=80, anchor="center")

        self.table.pack(fill="both", expand=True)
        self.table.bind("<ButtonRelease-1>", self.on_table_click)
        self.table.bind("<Motion>", self.on_table_hover)

        self.refresh_table()

    def refresh_table(self):
        if not hasattr(self, "table"):
            return

        self.table.delete(*self.table.get_children())

        filter_type = self.filter_type.get()
        keyword = self.search_var.get().strip().lower()

        plates = []

        if filter_type in ("all", "whitelist"):
            plates += [(p, "Whitelist") for p in get_list_items("whitelist")]

        if filter_type in ("all", "blacklist"):
            plates += [(p, "Blacklist") for p in get_list_items("blacklist")]

        for plate, status in plates:
            if keyword and keyword not in plate.lower():
                continue

            vehicle_type = "Xe máy" if plate[0].isdigit() else "Ô tô"

            row_id = self.table.insert(
                "",
                "end",
            values=(plate, status, vehicle_type, "Xóa", "Sửa")
            )

            if status == "Whitelist":
                self.table.item(row_id, tags=("whitelist",))
            else:
                self.table.item(row_id, tags=("blacklist",))



    def refresh_list_window(self):
        if self.list_window is None or not self.list_window.winfo_exists():
            return
        try:
            whitelist_items = get_list_items("whitelist")
            blacklist_items = get_list_items("blacklist")
        except Exception:
            return

        if hasattr(self, "whitelist_listbox"):
            self.whitelist_listbox.delete(0, tk.END)
            for item in whitelist_items:
                self.whitelist_listbox.insert(tk.END, item.replace("\n", " "))
        if hasattr(self, "blacklist_listbox"):
            self.blacklist_listbox.delete(0, tk.END)
            for item in blacklist_items:
                self.blacklist_listbox.insert(tk.END, item.replace("\n", " "))

    def _close_llm_window(self):
        if self.llm_window is None:
            return
        self.llm_window.destroy()
        self.llm_window = None

    def show_llm_window(self):
        if self.llm_window is None or not self.llm_window.winfo_exists():
            self.llm_window = tk.Toplevel(self.root)
            self.llm_window.title("Hỏi nhanh (LLM)")
            self.llm_window.geometry("520x320")
            self.llm_window.resizable(False, False)
            self.llm_window.protocol("WM_DELETE_WINDOW", self._close_llm_window)

            query_label = tk.Label(self.llm_window, text="Nhập câu hỏi", font=("Arial", 11, "bold"))
            query_label.place(x=10, y=10)
            self.llm_entry = tk.Entry(self.llm_window, font=("Arial", 11))
            self.llm_entry.place(x=10, y=35, width=400, height=25)
            self.btn_llm_ask = tk.Button(self.llm_window, text="Hỏi", command=self.ask_llm)
            self.btn_llm_ask.place(x=420, y=35, width=80, height=25)
            self.btn_llm_clear = tk.Button(self.llm_window, text="Xóa", command=self._clear_llm_output)
            self.btn_llm_clear.place(x=420, y=65, width=80, height=25)

            self.llm_output = tk.Text(self.llm_window, font=("Consolas", 10), wrap="word")
            self.llm_output.place(x=10, y=70, width=470, height=230)
            scroll = tk.Scrollbar(self.llm_window, command=self.llm_output.yview)
            scroll.place(x=485, y=70, width=20, height=230)
            self.llm_output.config(yscrollcommand=scroll.set)
            self.llm_entry.focus_set()
        else:
            self.llm_window.deiconify()
            self.llm_window.lift()

    def _set_llm_output(self, text):
        if not hasattr(self, "llm_output"):
            return
        self.llm_output.delete("1.0", tk.END)
        self.llm_output.insert(tk.END, text)

    def _clear_llm_output(self):
        if hasattr(self, "llm_entry"):
            self.llm_entry.delete(0, tk.END)
        self._set_llm_output("")

    def ask_llm(self):
        if not hasattr(self, "llm_entry"):
            return
        question = self.llm_entry.get().strip()
        if not question:
            messagebox.showwarning("LLM", "Hãy nhập câu hỏi trước.")
            return
        self._set_llm_output("Đang xử lý...")
        threading.Thread(target=self._run_llm_query, args=(question,), daemon=True).start()

    def _run_llm_query(self, question):
        try:
            response = answer_query(question)
        except Exception as exc:
            response = f"Lỗi LLM: {exc}"
        self.root.after(0, lambda: self._set_llm_output(self._format_llm_result(response)))

    def _format_llm_result(self, result):
        if isinstance(result, str):
            return result
        action = result.get("action")
        time_label = result.get("time_label") or "custom_range"
        time_map = {
            "today": "hôm nay",
            "yesterday": "hôm qua",
            "last_24_hours": "24 giờ gần đây",
            "last_7_days": "7 ngày gần đây",
            "last_30_days": "30 ngày gần đây",
            "custom_range": "khoảng thời gian tùy chọn",
        }
        time_desc = time_map.get(time_label, time_label)
        source_label = result.get("source") or "tất cả"
        plate_label = result.get("plate_text") or "tất cả"

        if action == "report":
            stats = result.get("stats", {})
            lines = [
                f"Báo cáo ({time_desc})",
                f"- Nguồn: {source_label}",
                f"- Biển số: {plate_label}",
                f"- Tổng sự kiện: {stats.get('total_events', 0)}",
                f"- Biển số duy nhất: {stats.get('unique_plates', 0)}",
            ]
            top_plates = stats.get("top_plates", [])
            if top_plates:
                lines.append("- Top biển số:")
                for idx, item in enumerate(top_plates, start=1):
                    lines.append(f"  {idx}) {item.get('plate_text')} ({item.get('count')})")
            return "\n".join(lines)

        rows = result.get("rows", [])
        if not rows:
            return f"Không có dữ liệu ({time_desc})."
        lines = [
            f"Kết quả ({time_desc})",
            f"- Nguồn: {source_label}",
            f"- Biển số: {plate_label}",
            f"- Số bản ghi: {len(rows)}",
            "",
        ]
        for idx, row in enumerate(rows, start=1):
            ts_value = self._format_iso_time(row.get("ts", ""))
            line = f"{idx}. {row.get('plate_text')} | {ts_value} | {row.get('source')}"
            lines.append(line)
        return "\n".join(lines)

    def _format_iso_time(self, ts_value):
        try:
            dt_value = datetime.fromisoformat(ts_value)
            if dt_value.tzinfo is not None:
                dt_value = dt_value.astimezone()
            return dt_value.strftime("%d/%m %H:%M:%S")
        except Exception:
            return ts_value

    def _close_report_window(self):
        if self.report_window is None:
            return
        self.report_window.destroy()
        self.report_window = None
        self.report_canvas = None
        self.report_text = None
        self.report_chat_display = None
        self.report_chat_entry = None
        self.report_data = None
        self.report_chat_history = []

    def show_report_window(self):
        if self.report_window is None or not self.report_window.winfo_exists():
            self.report_window = tk.Toplevel(self.root)
            self.report_window.title("Báo cáo thống kê")
            self.report_window.geometry("1160x620")
            self.report_window.resizable(False, False)
            self.report_window.protocol("WM_DELETE_WINDOW", self._close_report_window)

                        # ===== HEADER =====
            header = tk.Frame(self.report_window, bg="#4f6f86", height=50)
            header.pack(fill="x")

            tk.Label(
                header,
                text="Báo cáo & Thống kê hệ thống",
                bg="#4f6f86",
                fg="white",
                font=("Arial", 16, "bold")
            ).pack(pady=10)
        
            filter_bar = tk.Frame(self.report_window, bg="#e6e6e6", height=50)
            filter_bar.place(x=0, y=50, relwidth=1)

            tk.Label(
                filter_bar,
                text="Khoảng thời gian",
                bg="#e6e6e6",
                font=("Arial", 10)
            ).pack(side="left", padx=10)

            self.report_range_var = tk.StringVar(value="7 ngày gần đây")
            ttk.Combobox(
                filter_bar,
                textvariable=self.report_range_var,
                values=["Hôm nay", "24 giờ gần đây", "7 ngày gần đây", "30 ngày gần đây"],
                state="readonly",
                width=18
            ).pack(side="left")

            tk.Label(
                filter_bar,
                text="Nguồn",
                bg="#e6e6e6",
                font=("Arial", 10)
            ).pack(side="left", padx=15)

            self.report_source_var = tk.StringVar(value="tất cả")
            ttk.Combobox(
                filter_bar,
                textvariable=self.report_source_var,
                values=["tất cả", "camera", "video", "photo"],
                state="readonly",
                width=12
            ).pack(side="left")

            tk.Button(
                filter_bar,
                text="Tạo báo cáo",
                font=("Arial", 10, "bold"),
                command=self.generate_report
            ).pack(side="right", padx=15)

            # ===== MAIN CONTENT (3 CỘT) =====
            content = tk.Frame(self.report_window, bg="#e6e6e6")
            content.place(x=0, y=100, relwidth=1, height=520)

            # ===== CỘT 1: BIỂU ĐỒ =====
            chart_frame = tk.Frame(content, bg="white", bd=1, relief="solid")
            chart_frame.pack(side="left", padx=10, pady=10, fill="both", expand=True)

            self.report_chart_container = chart_frame  # dùng cho FigureCanvasTkAgg

            # ===== CỘT 2: NỘI DUNG =====
            text_frame = tk.Frame(content, bg="white", bd=1, relief="solid", width=320)
            text_frame.pack(side="left", padx=5, pady=10, fill="y")

            tk.Label(
                text_frame,
                text="Nội dung báo cáo",
                font=("Arial", 11, "bold"),
                bg="white"
            ).pack(pady=5)

            self.report_text = tk.Text(
                text_frame,
                font=("Consolas", 10),
                wrap="word"
            )
            self.report_text.pack(fill="both", expand=True, padx=5, pady=5)

            # ===== CỘT 3: CHAT =====
            chat_frame = tk.Frame(content, bg="white", bd=1, relief="solid", width=320)
            chat_frame.pack(side="left", padx=5, pady=10, fill="y")

            tk.Label(
                chat_frame,
                text="Chat báo cáo",
                font=("Arial", 11, "bold"),
                bg="white"
            ).pack(pady=5)

            self.report_chat_display = tk.Text(
                chat_frame,
                font=("Consolas", 10),
                wrap="word",
                state="disabled"
            )
            for f in (chart_frame, text_frame, chat_frame):
                f.config(
                    bg=THEME["card"],
                    highlightbackground=THEME["border"],
                    highlightthickness=1
                )

            self.report_chat_display.pack(fill="both", expand=True, padx=5, pady=5)

            self.report_chat_entry = tk.Entry(chat_frame, font=("Arial", 10))
            self.report_chat_entry.pack(fill="x", padx=5, pady=5)

            tk.Button(
                chat_frame,
                text="Gửi",
                command=self.send_report_chat
            ).pack(pady=5)

            chat_scroll = tk.Scrollbar(self.report_window, command=self.report_chat_display.yview)
            chat_scroll.place(x=1150, y=90, width=10, height=470)
            self.report_chat_display.config(yscrollcommand=chat_scroll.set)
            self.report_chat_display.tag_configure("user", foreground="#1f77b4", justify="right")
            self.report_chat_display.tag_configure("assistant", foreground="#2ca02c", justify="left")

            self.report_chat_entry = tk.Entry(self.report_window, font=("Arial", 10))
            self.report_chat_entry.place(x=870, y=560, width=200, height=25)
            btn_send = tk.Button(self.report_window, text="Gửi", command=self.send_report_chat)
            btn_send.place(x=1075, y=560, width=75, height=25)
            self.report_chat_entry.bind("<Return>", lambda event: self.send_report_chat())

            self._set_report_text("Nhấn 'Tạo báo cáo' để bắt đầu.")
            self._reset_report_chat()
        else:
            self.report_window.deiconify()
            self.report_window.lift()

    def _set_report_text(self, text):
        if self.report_text is None:
            return
        self.report_text.delete("1.0", tk.END)
        self.report_text.insert(tk.END, text)

    def _reset_report_chat(self):
        self.report_chat_history = []
        if self.report_chat_display is None:
            return
        self.report_chat_display.config(state="normal")
        self.report_chat_display.delete("1.0", tk.END)
        self.report_chat_display.config(state="disabled")

    def _append_report_chat(self, role, text):
        if self.report_chat_display is None:
            return
        prefix = "Ban: " if role == "user" else "LLM: "
        tag = "user" if role == "user" else "assistant"
        self.report_chat_display.config(state="normal")
        self.report_chat_display.insert(tk.END, f"{prefix}{text}\n", tag)
        self.report_chat_display.insert(tk.END, "\n")
        self.report_chat_display.config(state="disabled")
        self.report_chat_display.see(tk.END)

    def send_report_chat(self):
        if self.report_chat_entry is None:
            return
        message = self.report_chat_entry.get().strip()
        if not message:
            return
        if self.report_data is None:
            messagebox.showwarning("Chat", "Can tao bao cao truoc.")
            return
        self.report_chat_entry.delete(0, tk.END)
        self._append_report_chat("user", message)
        self.report_chat_history.append({"role": "user", "content": message})
        self.report_chat_history = self.report_chat_history[-8:]
        threading.Thread(target=self._run_report_chat, args=(message,), daemon=True).start()

    def _run_report_chat(self, message):
        history = list(self.report_chat_history)
        try:
            reply = generate_report_chat_reply(self.report_data, history, message)
        except Exception as exc:
            reply = f"Loi LLM: {exc}"

        def _update():
            self.report_chat_history.append({"role": "assistant", "content": reply})
            self.report_chat_history = self.report_chat_history[-8:]
            self._append_report_chat("assistant", reply)

        self.root.after(0, _update)

    def _get_report_range_key(self):
        label = (self.report_range_var.get() if self.report_range_var else "").lower()
        if "hôm nay" in label or "hom nay" in label:
            return "today"
        if "30" in label:
            return "last_30_days"
        if "24" in label:
            return "last_24_hours"
        return "last_7_days"

    def _get_report_source(self):
        label = (self.report_source_var.get() if self.report_source_var else "").lower()
        if label in ("tất cả", "tat ca", ""):
            return None
        if label in ("camera", "video", "photo"):
            return label
        return None

    def generate_report(self):
        if self.report_busy:
            return
        self.report_busy = True
        self._set_report_text("Đang tạo báo cáo...")
        threading.Thread(target=self._run_report_generation, daemon=True).start()

    def _run_report_generation(self):
        report_data = None
        try:
            range_key = self._get_report_range_key()
            source = self._get_report_source()
            report_data = build_report_data(range_key=range_key, source=source)
            self.report_data = report_data
            self.root.after(0, self._reset_report_chat)
            self.root.after(0, lambda: self._render_report_charts(report_data))
            try:
                narrative = generate_report_text(report_data)
            except Exception as exc:
                narrative = self._format_report_fallback(report_data, error=str(exc))
            self.root.after(0, lambda: self._set_report_text(narrative))
        except Exception as exc:
            fallback = self._format_report_fallback(report_data or {}, error=str(exc))
            self.root.after(0, lambda: self._set_report_text(fallback))
        finally:
            self.report_busy = False

    def _format_report_fallback(self, report_data, error=None):
        time_label = report_data.get("time_label", "7 ngày gần đây")
        source_label = report_data.get("source") or "tất cả"
        lines = [
            f"Báo cáo ({time_label})",
            f"- Nguồn: {source_label}",
            f"- Tổng sự kiện: {report_data.get('total_events', 0)}",
            f"- Biển số duy nhất: {report_data.get('unique_plates', 0)}",
        ]
        top_provinces = report_data.get("top_provinces", [])
        if top_provinces:
            lines.append("- Top tỉnh/thành:")
            for idx, item in enumerate(top_provinces, start=1):
                lines.append(f"  {idx}) {item.get('province')} ({item.get('count')})")
        if report_data.get("truncated"):
            lines.append("- Chú ý: Dữ liệu bị giới hạn bởi kích thước mẫu.")
        if error:
            lines.append(f"- Lỗi LLM: {error}")
        return "\n".join(lines)

    def _render_report_charts(self, report_data):
        if self.report_window is None or not self.report_window.winfo_exists():
            return
        if self.report_canvas is not None:
            self.report_canvas.get_tk_widget().destroy()
            self.report_canvas = None

        fig = Figure(figsize=(5.6, 5.2), dpi=100)
        ax1 = fig.add_subplot(311)
        ax2 = fig.add_subplot(312)
        ax3 = fig.add_subplot(313)

        top_provinces = report_data.get("top_provinces", [])
        if top_provinces:
            names = [item.get("province") for item in top_provinces]
            counts = [item.get("count") for item in top_provinces]
            names = list(reversed(names))
            counts = list(reversed(counts))
            ax1.barh(names, counts, color="#4C78A8")
            ax1.set_title("Top tỉnh/thành")
            ax1.grid(axis="x", linestyle="--", alpha=0.4)
        else:
            ax1.text(0.5, 0.5, "Không có dữ liệu", ha="center", va="center")
            ax1.set_axis_off()

        source_counts = report_data.get("source_counts", {})
        if source_counts:
            labels = list(source_counts.keys())
            values = [source_counts[k] for k in labels]
            ax2.pie(values, labels=labels, autopct="%1.0f%%", textprops={"fontsize": 8})
            ax2.set_title("Tỷ lệ nguồn")
        else:
            ax2.text(0.5, 0.5, "Không có dữ liệu", ha="center", va="center")
            ax2.set_axis_off()

        daily_counts = report_data.get("daily_counts", [])
        if daily_counts:
            dates = [item.get("date") for item in daily_counts]
            counts = [item.get("count") for item in daily_counts]
            ax3.plot(dates, counts, marker="o", linewidth=1.5, color="#F58518")
            ax3.set_title("Xu hướng theo ngày")
            ax3.tick_params(axis="x", labelrotation=45, labelsize=8)
            ax3.grid(axis="y", linestyle="--", alpha=0.4)
        else:
            ax3.text(0.5, 0.5, "Không có dữ liệu", ha="center", va="center")
            ax3.set_axis_off()

        fig.tight_layout()
        self.report_canvas = FigureCanvasTkAgg(fig, master=self.report_chart_container)
        self.report_canvas.draw()
        self.report_canvas.get_tk_widget().pack(fill="both", expand=True)


    def refresh_alerts(self):
        try:
            alerts = get_alerts(after_id=self.last_alert_id)
        except Exception:
            self.root.after(2000, self.refresh_alerts)
            return

        for alert in alerts:
            self.last_alert_id = max(self.last_alert_id, alert.get("id", 0))

            ts = alert.get("ts", "")
            list_type = (alert.get("list_type") or "").lower()
            plate_text = alert.get("plate_text", "")
            source = (alert.get("source") or "").lower()

            # ❗ CHỈ CẢNH BÁO KHI LÀ WL / BL
            if list_type not in ("whitelist", "blacklist"):
                continue

            # Format thời gian
            try:
                dt = datetime.fromisoformat(ts)
                if dt.tzinfo:
                    dt = dt.astimezone()
                display_time = dt.strftime("%H:%M:%S")
            except Exception:
                display_time = ts

            # ===== STYLE THEO FIGMA =====
            if list_type == "whitelist":
                label = f"🟢 WL | {plate_text} | {display_time}"
                color = "#2E7D32"
            else:
                label = f"🔴 BL | {plate_text} | {display_time}"
                color = "#C62828"

            index = self.alert_listbox.size()
            self.alert_listbox.insert(tk.END, label)
            self.alert_listbox.itemconfig(index, fg=color)

            # Tự cuộn xuống dòng mới nhất
            self.alert_listbox.yview_moveto(1.0)

        # Refresh mỗi 2 giây
        self.root.after(2000, self.refresh_alerts)



            

    def process_image(self):
        self.stop_refresh_task()
        """Xử lý ảnh và hiển thị kết quả"""
        if self.video_running:
            # Nếu video đang chạy, dừng video
            self.stop_video()
        # Ẩn các widget tiến trình khi chọn ảnh
        self.toggle_progress_widgets(False)
        # Mở hộp thoại chọn ảnh
        input_file = filedialog.askopenfilename(title="Chọn ảnh", filetypes=[("Image files", "*.jpg *.jpeg *.png")])
        if input_file:
            # Đặt thư mục đầu ra và tệp CSV
            output_folder = os.path.join(BASE_DIR, "output_img")
            output_csv_file = os.path.join(output_folder, "license_plate_results.csv")

            # Xử lý ảnh và nhận diện biển số
            process_image(input_file, BASE_DIR,
                          output_folder)

            # Đọc ảnh đã nhận diện (ảnh đã được chú thích)
            annotated_image_path = os.path.join(output_folder, f"annotated_{os.path.basename(input_file)}")

            # Kiểm tra xem ảnh đã nhận diện có tồn tại không
            if os.path.exists(annotated_image_path):
                # Mở ảnh đã chú thích
                img = Image.open(annotated_image_path)
                img.thumbnail((650, 400))  # Điều chỉnh kích thước hiển thị

                # Hiển thị ảnh lên giao diện
                self.displayed_image = ImageTk.PhotoImage(img)
                self.image_label.config(image=self.displayed_image)
                self.image_label.image = self.displayed_image  # Giữ ảnh để tránh bị thu hồi bộ nhớ

                # Tải lại danh sách biển số
                self.load_license_plates_for_photo()
            else:
                messagebox.showerror("Lỗi", "Không thể tìm thấy ảnh đã chú thích.")

    def stop_video(self):
        """Dừng video nếu nó đang hiển thị"""
        self.video_running = False
        self.image_label.config(image=None)  # Tắt video bằng cách xóa ảnh hiện tại

    def process_video(self):
        """Xử lý nhận diện biển số qua video"""
        self.video_session_ts = datetime.now(timezone.utc).isoformat()
        video_file = filedialog.askopenfilename(title="Chọn video", filetypes=[("Video files", "*.mp4 *.avi")])
        if not video_file:
            self.video_session_ts = None
            return
        threading.Thread(target=self.run_video_recognition, args=(video_file,)).start()

    def run_video_recognition(self, video_file):
        if video_file:
            self.toggle_progress_widgets(True)
        self.stop_refresh_task()

        cap = cv2.VideoCapture(video_file)
        if not cap.isOpened():
            messagebox.showerror("Lỗi", "Không thể mở video.")
            return

        ret, frame = cap.read()
        if not ret:
            messagebox.showerror("Lỗi", "Không thể đọc frame đầu tiên của video.")
            cap.release()
            return

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(frame_rgb)
        img.thumbnail((650, 400))

        self.displayed_image = ImageTk.PhotoImage(img)
        self.image_label.config(image=self.displayed_image)
        self.image_label.image = self.displayed_image

        self.progress_label.config(text="Đang nhận diện biển số trong video... Tiến trình: 10%")

        # 1. Xử lý nhận diện
        raw_results = process_video_from_file(video_file)

        self.progress_label.config(text="Đang xử lý dữ liệu... Tiến trình: 60%")

        # 2. Xử lý nội suy
        interpolated_results = add_missing_data_main(raw_results)

        self.progress_label.config(text="Đang tạo video đầu ra... Tiến trình: 90%")

        # === [SỬA LỖI TẠI ĐÂY] ===
        # Định nghĩa đường dẫn
        output_dir = os.path.join(BASE_DIR, 'output_video')  # Dùng đường dẫn tuyệt đối cho chắc ăn
        output_video_path = os.path.join(output_dir, 'output_video.mp4')

        # [QUAN TRỌNG] Tạo thư mục nếu chưa có. Không có dòng này VideoWriter sẽ thất bại âm thầm.
        os.makedirs(output_dir, exist_ok=True)

        # Kiểm tra xem có dữ liệu để vẽ không (Debug)
        if not interpolated_results:
            print("Cảnh báo: Không tìm thấy biển số nào để vẽ lên video.")

        # 3. Gọi hàm vẽ video
        visualize_main(video_file, output_video_path, interpolated_results)
        # =========================

        # Kiểm tra lại xem file đã được tạo chưa
        if os.path.exists(output_video_path):
            self.load_license_plates_for_video()
            self.display_output_video(output_video_path)
            self.progress_label.config(text="Nhận diện biển số xong! Đã hoàn thành.")
        else:
            messagebox.showerror("Lỗi", "Không thể tạo file video output. Kiểm tra lại quyền ghi file.")
            self.progress_label.config(text="Lỗi: Không tạo được video.")

        cap.release()

    def load_license_plates_for_photo(self):
        """Tải danh sách biển số nguồn 'photo' từ SQLite"""
        self.license_plate_listbox.delete(0, tk.END)
        self.license_plate_images = {}

        # Truy vấn DB lấy 50 ảnh gần nhất
        events = query_events(source="photo", limit=50)

        for event in events:
            license_plate = event['plate_text']
            annotated_image_path = event['image_path']

            if license_plate:
                # Lưu đường dẫn ảnh vào dict để hiển thị khi click
                # Lưu ý: query_events trả về dict {'plate_text':..., 'image_path':...}
                display_text = license_plate.replace('\n', ' ')

                # Chỉ thêm nếu có đường dẫn ảnh hợp lệ
                if annotated_image_path and os.path.exists(annotated_image_path):
                    self.license_plate_images[display_text] = annotated_image_path
                    self.license_plate_listbox.insert(tk.END, display_text)

    def load_license_plates_for_camera(self):
        """Tải danh sách biển số nguồn 'camera' từ SQLite"""
        self.license_plate_listbox.delete(0, tk.END)

        # Truy vấn DB lấy 50 sự kiện camera gần nhất
        events = query_events(source="camera", limit=50)

        for event in events:
            plate = event['plate_text']
            ts = event['ts']  # Timestamp
            # Hiển thị: Biển số - Giờ
            try:
                # Format giờ cho đẹp (cắt lấy giờ phút giây)
                time_str = ts.split('T')[1].split('.')[0]
            except:
                time_str = ts

            display_text = f"{plate.replace('\n', ' ')} ({time_str})"
            idx = self.license_plate_listbox.size()
            self.license_plate_listbox.insert(tk.END, display_text)

            if plate in get_list_items("whitelist"):
                self.license_plate_listbox.itemconfig(idx, fg="#2e7d32")
            elif plate in get_list_items("blacklist"):
                self.license_plate_listbox.itemconfig(idx, fg="#c62828")


    def load_license_plates_for_video(self):
        """Tải danh sách biển số nguồn 'video' từ SQLite"""
        self.license_plate_listbox.delete(0, tk.END)

        # Lọc: Chỉ lấy các sự kiện Video được tạo ra SAU khi bấm nút chạy (trong phiên này)
        # Nếu self.video_session_ts là None (mới mở app), thì không hiện gì cả (tránh hiện video cũ)
        if self.video_session_ts:
            events = query_events(source="video", start_ts=self.video_session_ts, limit=100)
        else:
            events = []

        unique_entries = set()  # Dùng set để lọc trùng hiển thị nếu cần

        for event in events:
            plate = event['plate_text']
            meta = event.get('meta', {})
            frame_nmr = meta.get('frame', '0')

            if plate:
                # Format: Frame: Biển số
                display_text = f"{frame_nmr}: {plate.replace('\n', ' ')}"

                # Tránh hiển thị lặp lại dòng y hệt nhau
                if display_text not in unique_entries:
                    unique_entries.add(display_text)
                    idx = self.license_plate_listbox.size()
                    self.license_plate_listbox.insert(tk.END, display_text)
                    if plate in get_list_items("whitelist"):
                        self.license_plate_listbox.itemconfig(idx, fg="#2e7d32")
                    elif plate in get_list_items("blacklist"):                                                         
                        self.license_plate_listbox.itemconfig(idx, fg="#c62828")


    def display_annotated_image(self, event):
        """Hiển thị ảnh biển số đã nhận diện khi người dùng click vào danh sách"""
        selected_idx = self.license_plate_listbox.curselection()
        if not selected_idx:
            return

        selected_license_plate = self.license_plate_listbox.get(selected_idx)
        plate_text = self._extract_plate_text(selected_license_plate)
        self._set_list_entry(plate_text)

        # Nếu chọn biển số từ video (có khung hình)
        if ":" in selected_license_plate:
            frame_number = selected_license_plate.split(":")[0].strip()
            self.display_frame_from_video(frame_number)
        else:
            # Nếu chọn biển số từ ảnh
            annotated_image_path = self.license_plate_images.get(selected_license_plate)
            if annotated_image_path and os.path.exists(annotated_image_path):
                img = Image.open(annotated_image_path)
                img.thumbnail((650, 400))
                self.displayed_image = ImageTk.PhotoImage(img)
                self.image_label.config(image=self.displayed_image)
                self.image_label.image = self.displayed_image

    def display_frame_from_video(self, frame_number):
        if self.video_running:
            # Nếu video đang chạy, dừng video
            self.stop_video()
        """Hiển thị video tại khung hình đã chọn từ danh sách biển số video"""
        video_file = './output_video/output_video.mp4'
        cap = cv2.VideoCapture(video_file)

        if not cap.isOpened():
            messagebox.showerror("Lỗi", "Không thể mở video.")
            return

        # Tìm đến khung hình cần hiển thị
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_number))
        ret, frame = cap.read()

        if not ret:
            messagebox.showerror("Lỗi", f"Không thể đọc khung hình {frame_number}.")
            cap.release()
            return

        # Chuyển đổi frame thành ảnh RGB để hiển thị
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(frame_rgb)
        img.thumbnail((650, 400))  # Điều chỉnh kích thước hiển thị

        # Chuyển ảnh thành ImageTk để hiển thị trên Tkinter
        self.displayed_image = ImageTk.PhotoImage(img)
        self.image_label.config(image=self.displayed_image)
        self.image_label.image = self.displayed_image  # Giữ ảnh để tránh bị thu hồi bộ nhớ

        cap.release()  # Giải phóng video sau khi hiển thị


if __name__ == "__main__":
    root = tk.Tk()
    app = LicensePlateApp(root)
    root.mainloop()

