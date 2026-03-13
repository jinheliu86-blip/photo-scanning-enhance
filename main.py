import tkinter as tk
from ui.app import PhotoEnhancementApp


def main():
    root = tk.Tk()
    app = PhotoEnhancementApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()