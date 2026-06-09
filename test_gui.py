import tkinter as tk

root = tk.Tk()
root.title("Test Window")
root.geometry("400x200")

label = tk.Label(root, text="Tkinter is working!", font=("Arial", 16))
label.pack(pady=50)

root.mainloop()
