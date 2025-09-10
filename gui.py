import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import os
from PIL import Image, ImageTk
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import pandas as pd
import numpy as np
from ultralytics import YOLO


class DataManagementGUI:
    def __init__(self, root):
        self.archive_folder = 'D:\BeeDetection/archive/valid\images'
        self.root = root
        self.root.title("蜜蜂检测系统")
        self.root.geometry("1000x700")
        self.root.configure(bg='#f0f4f8')

        self.model = YOLO("D:\BeeDetection\weight/best.pt")

        self.images_per_row = 4
        self.images_per_load = 20  # 每次加载的图片数量
        self.current_load_index = 0  # 当前加载到的索引
        self.all_image_paths = []  # 所有图片路径
        self.loaded_images = []  # 已加载的图片数据

        # 支持的图片格式
        self.supported_formats = {'.jpg', '.jpeg', '.png', '.bmp', '.gif', '.tiff', '.webp'}

        # 设置样式
        self.setup_styles()
        # 创建主界面
        self.create_main_interface()
    def setup_styles(self):
        """设置ttk样式"""
        style = ttk.Style()
        style.theme_use('clam')

        # 配置样式
        style.configure('Title.TLabel', font=('Microsoft YaHei', 20, 'bold'),
                        background='#f0f4f8', foreground='#2c3e50')
        style.configure('Heading.TLabel', font=('Microsoft YaHei', 14, 'bold'),
                        background='#f0f4f8', foreground='#34495e')
        style.configure('Info.TLabel', font=('Microsoft YaHei', 10),
                        background='#f0f4f8', foreground='#7f8c8d')
        style.configure('Custom.TButton', font=('Microsoft YaHei', 11))

    def create_main_interface(self):
        """创建主界面"""
        # 状态指示器
        self.status_frame = tk.Frame(self.root, bg='#f0f4f8', height=30)
        self.status_frame.pack(fill=tk.X, padx=20)
        # 创建选项卡
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)

        self.status_label = tk.Label(self.status_frame, text="准备就绪", bg='#f0f4f8', font=('Microsoft YaHei', 9))
        self.status_label.pack(side=tk.LEFT, padx=10, pady=5)

        # 图片浏览页面
        self.create_image_viewer_tab()

        self.create_image_all_view_tab()


    def create_image_all_view_tab(self):
        """创建图片浏览页面"""
        browser_frame = ttk.Frame(self.notebook)
        self.notebook.add(browser_frame, text="图片浏览")

        # 顶部工具栏
        browser_toolbar = tk.Frame(browser_frame, bg='#ecf0f1', height=50)
        browser_toolbar.pack(fill=tk.X, padx=10, pady=10)
        browser_toolbar.pack_propagate(False)

        # 刷新按钮
        refresh_btn = tk.Button(browser_toolbar, text="🔄 刷新", font=('Microsoft YaHei', 10),
                                bg='#27ae60', fg='white', relief=tk.FLAT, padx=20, pady=8,
                                command=self.refresh_images)
        refresh_btn.pack(side=tk.LEFT, padx=10, pady=10)

        # 图片计数标签
        self.image_count_label = tk.Label(browser_toolbar, text="图片总数: 0",
                                          bg='#ecf0f1', font=('Microsoft YaHei', 10))
        self.image_count_label.pack(side=tk.LEFT, padx=20, pady=10)

        # 加载更多按钮
        self.load_more_btn = tk.Button(browser_toolbar, text="加载更多", font=('Microsoft YaHei', 10),
                                       bg='#f39c12', fg='white', relief=tk.FLAT, padx=20, pady=8,
                                       command=self.load_more_images)
        self.load_more_btn.pack(side=tk.RIGHT, padx=10, pady=10)

        # 创建滚动区域
        self.canvas = tk.Canvas(browser_frame, bg='white')
        self.scrollbar = ttk.Scrollbar(browser_frame, orient="vertical", command=self.canvas.yview)
        self.scrollable_frame = tk.Frame(self.canvas, bg='white')

        self.scrollable_frame.bind(
            "<Configure>",
            lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all"))
        )

        self.canvas.create_window((0, 0), window=self.scrollable_frame, anchor="nw")
        self.canvas.configure(yscrollcommand=self.scrollbar.set)

        # 布局滚动区域
        self.canvas.pack(side="left", fill="both", expand=True, padx=(10, 0), pady=(0, 10))
        self.scrollbar.pack(side="right", fill="y", pady=(0, 10), padx=(0, 10))

        # 绑定鼠标滚轮事件
        self.canvas.bind("<MouseWheel>", self._on_mousewheel)

    def load_image_paths(self):
        """加载所有图片路径"""
        if not os.path.exists(self.archive_folder):
            os.makedirs(self.archive_folder)
            self.update_status("已创建archive文件夹")
            return

        self.all_image_paths = []

        try:
            # 遍历archive文件夹获取所有图片文件
            for filename in os.listdir(self.archive_folder):
                file_path = os.path.join(self.archive_folder, filename)
                if os.path.isfile(file_path):
                    _, ext = os.path.splitext(filename.lower())
                    if ext in self.supported_formats:
                        self.all_image_paths.append(file_path)

            # 按文件名排序
            self.all_image_paths.sort()

            self.update_image_count()
            self.update_status(f"找到 {len(self.all_image_paths)} 张图片")

            # 开始加载第一批图片
            if self.all_image_paths:
                threading.Thread(target=self.load_initial_images, daemon=True).start()

        except Exception as e:
            self.update_status(f"加载图片路径失败: {str(e)}")

    def load_initial_images(self):
        """加载初始图片"""
        self.current_load_index = 0
        self.loaded_images = []
        # 清空现有显示
        self.root.after(0, self.clear_image_display)
        # 加载第一批
        self.load_more_images()

    def load_more_images(self):
        """增量加载更多图片"""
        if self.current_load_index >= len(self.all_image_paths):
            self.update_status("所有图片已加载完成")
            return

        # 在后台线程中加载图片
        threading.Thread(target=self._load_images_thread, daemon=True).start()

    def _load_images_thread(self):
        """在后台线程中加载图片"""
        self.update_status("正在加载图片...")

        end_index = min(self.current_load_index + self.images_per_load, len(self.all_image_paths))
        new_images = []

        for i in range(self.current_load_index, end_index):
            try:
                image_path = self.all_image_paths[i]

                # 加载并调整图片大小
                with Image.open(image_path) as img:
                    # 计算缩放比例，保持宽高比
                    thumb_size = 200
                    img.thumbnail((thumb_size, thumb_size), Image.Resampling.LANCZOS)

                    # 转换为PhotoImage
                    photo = ImageTk.PhotoImage(img)

                    new_images.append({
                        'path': image_path,
                        'photo': photo,
                        'filename': os.path.basename(image_path)
                    })

            except Exception as e:
                print(f"加载图片失败 {image_path}: {e}")

        self.current_load_index = end_index

        # 在主线程中更新UI
        self.root.after(0, lambda: self._update_image_display(new_images))

    def _update_image_display(self, new_images):
        """更新图片显示"""
        self.loaded_images.extend(new_images)

        # 计算当前应该显示的行数
        start_row = (len(self.loaded_images) - len(new_images)) // self.images_per_row

        # 添加新图片到显示区域
        for i, image_data in enumerate(new_images):
            total_index = len(self.loaded_images) - len(new_images) + i
            row = total_index // self.images_per_row
            col = total_index % self.images_per_row

            # 创建图片容器
            img_container = tk.Frame(self.scrollable_frame, bg='white', relief=tk.RAISED, bd=1)
            img_container.grid(row=row, column=col, padx=5, pady=5, sticky='nsew')

            # 图片标签
            img_label = tk.Label(img_container, image=image_data['photo'], bg='white')
            img_label.pack(padx=5, pady=5)

            # 文件名标签
            name_label = tk.Label(img_container, text=image_data['filename'],
                                  bg='white', font=('Microsoft YaHei', 8), wraplength=180)
            name_label.pack(padx=5, pady=(0, 5))

            # 绑定点击事件
            def on_click(path=image_data['path']):
                self.show_full_image(path)

            img_label.bind("<Button-1>", lambda e, path=image_data['path']: self.show_full_image(path))
            name_label.bind("<Button-1>", lambda e, path=image_data['path']: self.show_full_image(path))

        # 配置网格权重
        for i in range(self.images_per_row):
            self.scrollable_frame.grid_columnconfigure(i, weight=1)

        self.update_status(f"已加载 {len(self.loaded_images)}/{len(self.all_image_paths)} 张图片")

        # 更新加载更多按钮状态
        if self.current_load_index >= len(self.all_image_paths):
            self.load_more_btn.config(state='disabled', text='已加载完成')
        else:
            self.load_more_btn.config(state='normal',
                                      text=f'加载更多 ({len(self.all_image_paths) - self.current_load_index})')

    def clear_image_display(self):
        """清空图片显示"""
        for widget in self.scrollable_frame.winfo_children():
            widget.destroy()

    def refresh_images(self):
        """刷新图片列表"""
        self.update_status("正在刷新...")
        self.clear_image_display()
        self.load_image_paths()

    def show_full_image(self, image_path):
        """显示完整图片"""
        try:
            # 创建新窗口显示完整图片
            full_img_window = tk.Toplevel(self.root)
            full_img_window.title(f"图片预览 - {os.path.basename(image_path)}")
            full_img_window.geometry("800x600")

            # 加载完整图片
            with Image.open(image_path) as img:
                # 计算适合窗口的大小
                window_width, window_height = 750, 550
                img_width, img_height = img.size

                # 计算缩放比例
                width_ratio = window_width / img_width
                height_ratio = window_height / img_height
                scale = min(width_ratio, height_ratio, 1.0)  # 不放大图片

                new_width = int(img_width * scale)
                new_height = int(img_height * scale)

                resized_img = img.resize((new_width, new_height), Image.Resampling.LANCZOS)
                photo = ImageTk.PhotoImage(resized_img)

                # 显示图片
                img_label = tk.Label(full_img_window, image=photo)
                img_label.pack(expand=True, fill='both', padx=20, pady=20)

                # 保持引用以防被垃圾回收
                img_label.image = photo

        except Exception as e:
            messagebox.showerror("错误", f"无法显示图片: {str(e)}")

    def update_image_count(self):
        """更新图片计数显示"""
        self.image_count_label.config(text=f"图片总数: {len(self.all_image_paths)}")

    def update_status(self, message):
        """更新状态显示"""
        self.status_label.config(text=message)

    def _on_mousewheel(self, event):
        """鼠标滚轮事件处理"""
        self.canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

    def open_image(self):
        """打开单张图片进行检测"""
        file_path = filedialog.askopenfilename(
            title="选择图片文件",
            filetypes=[
                ("图片文件", "*.jpg *.jpeg *.png *.bmp *.gif *.tiff *.webp"),
                ("所有文件", "*.*")
            ]
        )
        if file_path:
            # 这里可以添加图片显示和检测的逻辑
            self.update_status(f"已选择图片: {os.path.basename(file_path)}")

    def detect_image(self):
        """检测图片"""
        # 这里可以添加AI检测的逻辑
        self.update_status("开始AI检测...")

    def create_image_viewer_tab(self):
        """创建图片检测页面"""
        viewer_frame = ttk.Frame(self.notebook)
        self.notebook.add(viewer_frame, text="图片检测")

        # 工具栏
        toolbar = tk.Frame(viewer_frame, bg='#ecf0f1', height=60)
        toolbar.pack(fill=tk.X, padx=10, pady=10)
        toolbar.pack_propagate(False)

        # 打开图片按钮
        open_btn = tk.Button(toolbar, text="📁 打开图片", font=('Microsoft YaHei', 10),
                             bg='#3498db', fg='white', relief=tk.FLAT, padx=20, pady=8,
                             command=self.open_image)
        open_btn.pack(side=tk.LEFT, padx=10, pady=10)

        # 检测按钮
        detect_btn = tk.Button(toolbar, text="🔍 AI检测", font=('Microsoft YaHei', 10),
                               bg='#e74c3c', fg='white', relief=tk.FLAT, padx=20, pady=8,
                               command=self.detect_image)
        detect_btn.pack(side=tk.LEFT, padx=10, pady=10)

        # 图片显示区域
        self.image_frame = tk.Frame(viewer_frame, bg='white', relief=tk.SUNKEN, bd=2)
        self.image_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))

    def open_image(self):
        """打开图片文件"""
        file_path = filedialog.askopenfilename(
            title="选择图片文件",
            filetypes=[("图片文件", "*.jpg *.jpeg *.png *.gif *.bmp"), ("所有文件", "*.*")]
        )

        if file_path:
            try:
                # 清除当前显示
                for widget in self.image_frame.winfo_children():
                    widget.destroy()

                # 加载并显示图片
                image = Image.open(file_path)

                # 调整图片大小以适应显示区域
                frame_width = self.image_frame.winfo_width() or 600
                frame_height = self.image_frame.winfo_height() or 400
                image.thumbnail((frame_width - 50, frame_height - 50), Image.Resampling.LANCZOS)

                photo = ImageTk.PhotoImage(image)

                image_label = tk.Label(self.image_frame, image=photo, bg='white')
                image_label.image = photo  # 保持引用
                image_label.pack(expand=True)

                # 显示图片信息
                info_text = f"文件: {os.path.basename(file_path)}\n大小: {image.size[0]}x{image.size[1]} 像素"
                info_label = tk.Label(self.image_frame, text=info_text,
                                      font=('Microsoft YaHei', 9), bg='white', fg='#7f8c8d')
                info_label.pack(pady=10)

                self.current_image_path = file_path

            except Exception as e:
                messagebox.showerror("错误", f"无法打开图片: {str(e)}")

    def detect_image(self):
        """AI图片检测"""
        if not hasattr(self, 'current_image_path'):
            messagebox.showwarning("提示", "请先打开一张图片")
            return

        def run_detection():
            detection_window = tk.Toplevel(self.root)
            detection_window.title("AI检测结果")
            detection_window.geometry("800x600")
            detection_window.configure(bg='white')

            # YOLOv8 检测并保存带框结果
            results = self.model.predict(self.current_image_path, imgsz=640, conf=0.25, save=True)

            # YOLOv8 会把带框图片保存到 runs/detect/predict 目录
            save_dir = results[0].save_dir
            filename = os.path.basename(self.current_image_path)
            result_img_path = os.path.join(save_dir, filename)

            # 标题
            tk.Label(detection_window, text="🤖 AI检测结果",
                     font=('Microsoft YaHei', 14, 'bold'),
                     bg='white', fg='#2c3e50').pack(pady=10)

            # 检测结果文字
            display_results = []
            for r in results:
                boxes = r.boxes
                for box in boxes:
                    cls_id = int(box.cls.item())  # 类别索引
                    conf = float(box.conf.item()) * 100
                    label = self.model.names[cls_id]
                    display_results.append(f"检测到对象: {label} (置信度: {conf:.1f}%)")

            if not display_results:
                display_results = ["未检测到任何对象"]

            text_frame = tk.Frame(detection_window, bg="white")
            text_frame.pack(fill=tk.X, padx=20, pady=5)
            for result in display_results:
                tk.Label(text_frame, text=f"• {result}",
                         font=('Microsoft YaHei', 10),
                         bg='white', fg='#34495e',
                         anchor=tk.W).pack(fill=tk.X, pady=2)

            # 显示框选后的图像
            if os.path.exists(result_img_path):
                img = Image.open(result_img_path)
                img.thumbnail((700, 500))  # 调整大小适应窗口
                tk_img = ImageTk.PhotoImage(img)

                img_label = tk.Label(detection_window, image=tk_img, bg="white")
                img_label.image = tk_img  # 防止被垃圾回收
                img_label.pack(pady=10)

        run_detection()


    # def detect_image(self):
    #     """AI图片检测（演示功能）"""
    #     if not hasattr(self, 'current_image_path'):
    #         messagebox.showwarning("提示", "请先打开一张图片")
    #         return
    #
    #
    #
    #     # 模拟AI检测过程
    #     def simulate_detection():
    #         detection_window = tk.Toplevel(self.root)
    #         detection_window.title("AI检测结果")
    #         detection_window.geometry("400x300")
    #         detection_window.configure(bg='white')
    #
    #         # 模拟检测结果
    #         results = [
    #             "检测到对象: 图表 (置信度: 95%)",
    #             "检测到文字: 数字标签 (置信度: 88%)",
    #             "图片质量: 高清",
    #             "色彩分析: 多色彩图表",
    #             "建议: 适合用于数据展示"
    #         ]
    #
    #         tk.Label(detection_window, text="🤖 AI检测结果",
    #                  font=('Microsoft YaHei', 14, 'bold'), bg='white', fg='#2c3e50').pack(pady=20)
    #
    #         for result in results:
    #             tk.Label(detection_window, text=f"• {result}",
    #                      font=('Microsoft YaHei', 10), bg='white', fg='#34495e',
    #                      anchor=tk.W).pack(fill=tk.X, padx=30, pady=5)
    #
    #     simulate_detection()

    def load_csv_data(self):
        """加载CSV数据"""
        file_path = filedialog.askopenfilename(
            title="选择CSV文件",
            filetypes=[("CSV文件", "*.csv"), ("所有文件", "*.*")]
        )

        if file_path:
            try:
                df = pd.read_csv(file_path)

                # 显示统计信息
                stats_info = f"""📊 数据统计信息

文件: {os.path.basename(file_path)}
行数: {len(df)}
列数: {len(df.columns)}
数据类型: {', '.join(df.dtypes.astype(str).unique())}

列名: {', '.join(df.columns.tolist())}

数值列统计:
{df.describe().to_string() if len(df.select_dtypes(include=[np.number]).columns) > 0 else '无数值列'}

缺失值:
{df.isnull().sum().to_string()}
"""

                self.stats_text.delete(1.0, tk.END)
                self.stats_text.insert(tk.END, stats_info)

                self.current_dataframe = df
                messagebox.showinfo("加载成功", f"已成功加载CSV文件\n行数: {len(df)}, 列数: {len(df.columns)}")

            except Exception as e:
                messagebox.showerror("加载错误", f"无法加载CSV文件: {str(e)}")

    def generate_chart(self):
        """生成数据图表"""
        if not hasattr(self, 'current_dataframe'):
            messagebox.showwarning("提示", "请先加载CSV数据")
            return

        try:
            # 清除之前的图表
            for widget in self.chart_frame.winfo_children():
                widget.destroy()

            df = self.current_dataframe

            # 创建matplotlib图表
            fig, axes = plt.subplots(2, 2, figsize=(10, 8))
            fig.suptitle('数据可视化分析', fontsize=16, fontweight='bold')

            # 数值列统计
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 0:
                # 直方图
                df[numeric_cols[0]].hist(ax=axes[0, 0], bins=20, alpha=0.7, color='skyblue')
                axes[0, 0].set_title(f'{numeric_cols[0]} 分布')
                axes[0, 0].grid(True, alpha=0.3)

                # 箱线图
                if len(numeric_cols) > 1:
                    axes[0, 1].boxplot([df[col].dropna() for col in numeric_cols[:3]],
                                       labels=numeric_cols[:3])
                    axes[0, 1].set_title('箱线图对比')
                else:
                    axes[0, 1].text(0.5, 0.5, '需要更多数值列', ha='center', va='center')
                    axes[0, 1].set_title('箱线图')

            # 数据趋势（如果有时间序列）
            if len(df) > 1:
                axes[1, 0].plot(range(len(df)), df.iloc[:, 0], marker='o', linewidth=2)
                axes[1, 0].set_title('数据趋势')
                axes[1, 0].grid(True, alpha=0.3)

            # 缺失值热图
            missing_data = df.isnull().sum()
            if missing_data.sum() > 0:
                axes[1, 1].bar(range(len(missing_data)), missing_data.values, color='coral')
                axes[1, 1].set_title('缺失值统计')
                axes[1, 1].set_xticks(range(len(missing_data)))
                axes[1, 1].set_xticklabels(missing_data.index, rotation=45)
            else:
                axes[1, 1].text(0.5, 0.5, '无缺失值', ha='center', va='center')
                axes[1, 1].set_title('缺失值统计')

            plt.tight_layout()

            # 嵌入到tkinter中
            canvas = FigureCanvasTkAgg(fig, self.chart_frame)
            canvas.draw()
            canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        except Exception as e:
            messagebox.showerror("图表生成错误", f"无法生成图表: {str(e)}")

    def darken_color(self, color):
        """颜色加深效果"""
        color_map = {
            '#3498db': '#2980b9',
            '#27ae60': '#229954',
            '#e74c3c': '#c0392b',
            '#f39c12': '#e67e22',
            '#9b59b6': '#8e44ad',
            '#95a5a6': '#7f8c8d'
        }
        return color_map.get(color, color)


def main():
    root = tk.Tk()

    # 设置窗口图标和其他属性
    root.resizable(True, True)
    root.minsize(800, 600)

    # 居中显示窗口
    screen_width = root.winfo_screenwidth()
    screen_height = root.winfo_screenheight()
    x = (screen_width - 1000) // 2
    y = (screen_height - 700) // 2
    root.geometry(f"1000x700+{x}+{y}")

    app = DataManagementGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()