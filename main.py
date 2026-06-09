import tkinter as tk
from tkinter import filedialog
from src.inference.predict import predict_patient

root = tk.Tk()
root.title("Parkinson MRI Severity Analyzer")
root.geometry("600x500")

image_path = None


def upload():
    global image_path
    image_path = filedialog.askopenfilename()


def analyze():
    if not image_path:
        text.delete("1.0", tk.END)
        text.insert(tk.END, "Please upload MRI image first.")
        return

    symptoms = symptom_entry.get()   # optional

    result = predict_patient(image_path, symptoms)

    text.delete("1.0", tk.END)
    text.insert(tk.END, result["presence"] + "\n\n")
    text.insert(tk.END, "Severity: " + result["severity"] + "\n\n")
    text.insert(tk.END, "Suggestions:\n")
    for s in result["suggestions"]:
        text.insert(tk.END, "- " + s + "\n")



title = tk.Label(root, text="Parkinson MRI Severity Analyzer", font=("Arial", 16, "bold"))
title.pack(pady=10)

tk.Button(root, text="Upload MRI Image", width=25, command=upload).pack(pady=10)


tk.Label(root, text="Enter Symptoms:").pack()
symptom_entry = tk.Entry(root, width=50)
symptom_entry.pack(pady=5)

tk.Button(root, text="Analyze", width=20, command=analyze).pack(pady=10)

text = tk.Text(root, height=12, width=70)
text.pack(pady=10)

root.mainloop()
