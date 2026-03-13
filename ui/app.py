import os
import tkinter as tk
from tkinter import filedialog, messagebox

from utils.io import load_image, save_image
from utils.debug_vis import save_debug_images
from core.preprocessor import denoise_image
from core.enhancer import document_binarization
from core.geometry import find_document_contour, four_point_transform


class PhotoEnhancementApp:
    def __init__(self, root):
        self.root = root
        self.root.title("照片扫描软件")
        self.root.geometry("520x260")

        self.image_path = None

        self.title_label = tk.Label(
            root,
            text="照片扫描软件",
            font=("Arial", 16, "bold")
        )
        self.title_label.pack(pady=15)

        self.path_label = tk.Label(
            root,
            text="当前未选择图片",
            wraplength=470,
            justify="center"
        )
        self.path_label.pack(pady=10)

        self.select_button = tk.Button(
            root,
            text="选择图片",
            width=20,
            command=self.select_image
        )
        self.select_button.pack(pady=10)

        self.process_button = tk.Button(
            root,
            text="生成扫描图",
            width=20,
            command=self.process_image
        )
        self.process_button.pack(pady=10)

    def select_image(self):
        file_path = filedialog.askopenfilename(
            title="选择一张图片",
            filetypes=[
                ("Image Files", "*.jpg *.jpeg *.png *.bmp"),
                ("All Files", "*.*")
            ]
        )

        if file_path:
            self.image_path = file_path
            self.path_label.config(text=f"已选择图片:\n{file_path}")

    def process_image(self):
        if not self.image_path:
            messagebox.showwarning("提示", "请先选择一张图片。")
            return

        try:
            image = load_image(self.image_path)

            output_dir = "output"
            os.makedirs(output_dir, exist_ok=True)

            file_name = os.path.basename(self.image_path)
            name, ext = os.path.splitext(file_name)

            document_pts, debug_info = find_document_contour(image)

            debug_paths = save_debug_images(
                output_dir=output_dir,
                base_name=name,
                ext=ext,
                image=image,
                candidate_quads=debug_info["candidate_quads"],
                selected_quad=document_pts,
                scale=debug_info["scale"]
            )

            if document_pts is None:
                messagebox.showerror(
                    "错误",
                    "未检测到纸张边界。\n\n"
                    f"候选调试图: {debug_paths['candidate_path']}\n"
                    f"最终选择图: {debug_paths['selected_path']}\n"
                    f"总调试图: {debug_paths['all_path']}"
                )
                return

            warped = four_point_transform(image, document_pts)

            denoised = denoise_image(warped, h=8)
            scanned = document_binarization(denoised, block_size=21, c=10)

            output_path = os.path.join(output_dir, f"{name}_scanned{ext}")
            save_image(output_path, scanned)

            messagebox.showinfo(
                "处理完成",
                f"扫描图已保存:\n{output_path}\n\n"
                f"调试图已保存:\n{debug_paths['all_path']}"
            )

        except Exception as e:
            messagebox.showerror("错误", f"处理失败:\n{e}")
