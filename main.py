import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import matplotlib

matplotlib.use("TkAgg")

import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from PIL import Image, ImageTk

from filters.filtering import average_filter, median_filter, low_pass_filter
from filters.enhancement import high_pass_filter, histogram_equalization, show_histogram

FILTERS = {
    "Average Filter": average_filter,
    "Median Filter": median_filter,
    "Low-Pass Filter": low_pass_filter,
    "High-Pass Filter": high_pass_filter,
    "Histogram Equalization": histogram_equalization,
}

PREVIEW_SIZE = (460, 340)


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Image Enhancement")
        self.geometry("1020x820")

        self.original = None
        self.enhanced = None
        self.hist_fig = None
        self.hist_canvas = None

        
        bar = ttk.Frame(self, padding=10)
        bar.pack(fill="x")

        ttk.Button(bar, text="Upload", command=self.upload).pack(side="left")

        self.filter_var = tk.StringVar(value=list(FILTERS)[0])
        ttk.Combobox(
            bar, textvariable=self.filter_var, values=list(FILTERS),
            state="readonly", width=24,
        ).pack(side="left", padx=10)

        ttk.Button(bar, text="Apply", command=self.apply).pack(side="left")
        ttk.Button(bar, text="Reset", command=self.reset).pack(side="left", padx=6)
        ttk.Button(bar, text="Save", command=self.save).pack(side="left")

        
        previews = ttk.Frame(self, padding=(10, 0))
        previews.pack(fill="x")
        previews.columnconfigure((0, 1), weight=1)

        left = ttk.LabelFrame(previews, text="Original")
        left.grid(row=0, column=0, padx=(0, 5), sticky="nsew")
        self.orig_label = ttk.Label(left, text="No image", anchor="center")
        self.orig_label.pack(fill="both", expand=True, ipady=120)

        right = ttk.LabelFrame(previews, text="Enhanced")
        right.grid(row=0, column=1, padx=(5, 0), sticky="nsew")
        self.enh_label = ttk.Label(right, text="No result", anchor="center")
        self.enh_label.pack(fill="both", expand=True, ipady=120)

        
        self.hist_frame = ttk.LabelFrame(self, text="Histogram")
        self.hist_frame.pack(fill="both", expand=True, padx=10, pady=10)

        self.protocol("WM_DELETE_WINDOW", self.on_close)

   
    def upload(self):
        path = filedialog.askopenfilename(
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff")]
        )
        if not path:
            return
        data = np.fromfile(path, dtype=np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if image is None:
            messagebox.showerror("Error", "Could not open this image.")
            return
        self.original = image
        self.enhanced = image.copy()
        self.refresh()

    def apply(self):
        if self.original is None:
            messagebox.showinfo("Info", "Upload an image first.")
            return
        func = FILTERS[self.filter_var.get()]
        try:
            self.enhanced = func(self.original.copy())
        except Exception as exc:
            messagebox.showerror("Error", str(exc))
            return
        self.refresh()

    def reset(self):
        if self.original is None:
            return
        self.enhanced = self.original.copy()
        self.refresh()

    def save(self):
        if self.enhanced is None:
            messagebox.showinfo("Info", "Nothing to save.")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg")],
        )
        if not path:
            return
        ok, buf = cv2.imencode("." + path.rsplit(".", 1)[-1], self.enhanced)
        if ok:
            buf.tofile(path)

    
    def refresh(self):
        self.show(self.orig_label, self.original)
        self.show(self.enh_label, self.enhanced)
        self.draw_histogram()

    def show(self, label, bgr):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        pil.thumbnail(PREVIEW_SIZE)
        photo = ImageTk.PhotoImage(pil)
        label.configure(image=photo, text="")
        label.image = photo

    def draw_histogram(self):
        if self.hist_canvas is not None:
            self.hist_canvas.get_tk_widget().destroy()
            plt.close(self.hist_fig)

        fig = show_histogram(self.original, self.enhanced)
        fig.set_size_inches(9, 3.2)
        fig.tight_layout()

        canvas = FigureCanvasTkAgg(fig, master=self.hist_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)
        self.hist_fig, self.hist_canvas = fig, canvas

    def on_close(self):
        plt.close("all")
        self.destroy()


if __name__ == "__main__":
    App().mainloop()