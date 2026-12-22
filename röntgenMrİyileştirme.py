import cv2
import numpy as np
import os
import ctypes
import tkinter as tk
from tkinter import filedialog, messagebox
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg


def loadGrayscaleImage(imagePath):
    """Türkçe karakterli dosya yollarını destekleyerek görüntüyü gri seviyede yükler."""
    if not imagePath:
        raise FileNotFoundError("Herhangi bir dosya seçilmedi.")
    if not os.path.exists(imagePath):
        raise FileNotFoundError(f"Hata: '{imagePath}' dosyası bulunamadı.")

    fileBytes = np.fromfile(imagePath, dtype=np.uint8)
    loadedImage = cv2.imdecode(fileBytes, cv2.IMREAD_GRAYSCALE)
    if loadedImage is None:
        raise ValueError(f"Hata: '{imagePath}' dosyası okunamadı. Geçerli bir görüntü formatı seçin.")

    return loadedImage


def saveGrayscaleImage(imageToSave, outputPath):
    """Türkçe karakterli dosya yollarını destekleyerek işlenmiş görüntüyü kaydeder."""
    fileExt = os.path.splitext(outputPath)[1]
    if not fileExt:
        fileExt = ".png"
        outputPath += fileExt

    isSuccess, encodedImage = cv2.imencode(fileExt, imageToSave)
    if isSuccess:
        encodedImage.tofile(outputPath)
    else:
        raise IOError("Görüntü kaydedilemedi.")


def denoisePreserveEdges(inputImage, denoiseStrength=7):
    """Kenarları ve ince doku detaylarını koruyarak kumlanmayı (gürültüyü) temizler."""
    return cv2.fastNlMeansDenoising(
        inputImage,
        None,
        h=denoiseStrength,
        templateWindowSize=7,
        searchWindowSize=21
    )


def applyAdaptiveContrast(inputImage, clipLimit=2.0, tileGridSize=8):
    """Yerel ve kontrollü kontrast artırımı uygular."""
    claheObject = cv2.createCLAHE(clipLimit=clipLimit, tileGridSize=(tileGridSize, tileGridSize))
    return claheObject.apply(inputImage)


def applyDetailSharpening(inputImage, blurSigma=1.5, sharpenAmount=1.0):
    """İnce kenar ve yapı detaylarını gürültüyü abartmadan belirginleştirir."""
    blurredImage = cv2.GaussianBlur(inputImage, (0, 0), sigmaX=blurSigma)
    sharpenedImage = cv2.addWeighted(inputImage, 1.0 + sharpenAmount, blurredImage, -sharpenAmount, 0)
    return np.uint8(np.clip(sharpenedImage, 0, 255))


def removeWindowIcon(targetWindow):
    """Tkinter penceresinin sol üst köşesindeki varsayılan ikonu gizler."""
    emptyIcon = tk.PhotoImage(width=1, height=1)
    targetWindow.iconphoto(True, emptyIcon)
    targetWindow._emptyIconRef = emptyIcon


def openAppWindow():
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass
        
    """Canlı önizlemeli, sade ve tamamen Türkçe ana uygulama penceresini açar."""
    appWindow = tk.Tk()
    appWindow.title("Tıbbi Görüntü İyileştirme Sistemi")
    appWindow.geometry("1150x670")
    appWindow.minsize(960, 590)
    removeWindowIcon(appWindow)

    stateData = {
        "selectedPath": None,
        "originalImage": None,
        "denoisedImage": None,
        "enhancedImage": None,
        "lastDenoiseValue": None,
        "updateJobId": None
    }

    topFrame = tk.Frame(appWindow, padx=12, pady=10)
    topFrame.pack(fill="x")

    statusLabel = tk.Label(
        topFrame,
        text="Lütfen iyileştirmek istediğiniz bir röntgen veya MR görüntüsü seçin.",
        font=("Arial", 10, "bold")
    )
    statusLabel.pack(side="left")

    buttonFrame = tk.Frame(topFrame)
    buttonFrame.pack(side="right")

    previewFrame = tk.Frame(appWindow, padx=10, pady=5)
    previewFrame.pack(fill="both", expand=True)

    previewFigure = Figure(figsize=(11, 4.2), dpi=100)
    previewFigure.subplots_adjust(left=0.02, right=0.98, top=0.88, bottom=0.05, wspace=0.06)

    axisOriginal = previewFigure.add_subplot(1, 3, 1)
    axisDenoised = previewFigure.add_subplot(1, 3, 2)
    axisEnhanced = previewFigure.add_subplot(1, 3, 3)

    for currentAxis, axisTitle in [
        (axisOriginal, "1. Orijinal Görüntü"),
        (axisDenoised, "2. Gürültü Temizleme"),
        (axisEnhanced, "3. İyileştirilmiş Sonuç")
    ]:
        currentAxis.set_title(axisTitle, fontsize=10, fontweight="bold")
        currentAxis.axis("off")

    canvasWidget = FigureCanvasTkAgg(previewFigure, master=previewFrame)
    canvasWidget.get_tk_widget().pack(fill="both", expand=True)

    controlsFrame = tk.Frame(appWindow, padx=16, pady=12)
    controlsFrame.pack(fill="x")

    def renderPreviewImages():
        if stateData["originalImage"] is None:
            return

        originalImage = stateData["originalImage"]
        denoiseStrength = int(denoiseSlider.get())
        clipLimit = float(contrastSlider.get())
        sharpenAmount = float(sharpenSlider.get())

        if stateData["denoisedImage"] is None or stateData["lastDenoiseValue"] != denoiseStrength:
            if denoiseStrength > 0:
                stateData["denoisedImage"] = denoisePreserveEdges(originalImage, denoiseStrength=denoiseStrength)
            else:
                stateData["denoisedImage"] = originalImage.copy()
            stateData["lastDenoiseValue"] = denoiseStrength

        denoisedImage = stateData["denoisedImage"]
        contrastEnhanced = applyAdaptiveContrast(denoisedImage, clipLimit=clipLimit, tileGridSize=8)
        finalEnhanced = applyDetailSharpening(contrastEnhanced, blurSigma=1.5, sharpenAmount=sharpenAmount)
        stateData["enhancedImage"] = finalEnhanced

        axisOriginal.clear()
        axisOriginal.imshow(originalImage, cmap="gray")
        axisOriginal.set_title("1. Orijinal Görüntü", fontsize=10, fontweight="bold")
        axisOriginal.axis("off")

        axisDenoised.clear()
        axisDenoised.imshow(denoisedImage, cmap="gray")
        axisDenoised.set_title(f"2. Gürültü Temizleme ({denoiseStrength})", fontsize=10, fontweight="bold")
        axisDenoised.axis("off")

        axisEnhanced.clear()
        axisEnhanced.imshow(finalEnhanced, cmap="gray")
        axisEnhanced.set_title("3. İyileştirilmiş Sonuç", fontsize=10, fontweight="bold")
        axisEnhanced.axis("off")

        canvasWidget.draw_idle()

    def scheduleLiveUpdate(_eventValue=None):
        if stateData["originalImage"] is None:
            return
        if stateData["updateJobId"] is not None:
            appWindow.after_cancel(stateData["updateJobId"])
        stateData["updateJobId"] = appWindow.after(120, renderPreviewImages)

    controlsFrame.columnconfigure(1, weight=1)

    tk.Label(controlsFrame, text="Gürültü Temizleme:", font=("Arial", 9)).grid(
        row=0, column=0, sticky="w", padx=(0, 10), pady=4
    )
    denoiseSlider = tk.Scale(
        controlsFrame,
        from_=0,
        to=20,
        orient="horizontal",
        command=scheduleLiveUpdate
    )
    denoiseSlider.set(7)
    denoiseSlider.grid(row=0, column=1, sticky="ew", pady=4)

    tk.Label(controlsFrame, text="Kontrast İyileştirme:", font=("Arial", 9)).grid(
        row=1, column=0, sticky="w", padx=(0, 10), pady=4
    )
    contrastSlider = tk.Scale(
        controlsFrame,
        from_=1.0,
        to=5.0,
        resolution=0.5,
        orient="horizontal",
        command=scheduleLiveUpdate
    )
    contrastSlider.set(2.0)
    contrastSlider.grid(row=1, column=1, sticky="ew", pady=4)

    tk.Label(controlsFrame, text="Detay Keskinleştirme:", font=("Arial", 9)).grid(
        row=2, column=0, sticky="w", padx=(0, 10), pady=4
    )
    sharpenSlider = tk.Scale(
        controlsFrame,
        from_=0.0,
        to=3.0,
        resolution=0.2,
        orient="horizontal",
        command=scheduleLiveUpdate
    )
    sharpenSlider.set(1.0)
    sharpenSlider.grid(row=2, column=1, sticky="ew", pady=4)

    def handleSelectButton():
        selectedPath = filedialog.askopenfilename(
            title="Görüntü Seçin",
            filetypes=[
                ("Görüntü Dosyaları", "*.jpg *.jpeg *.jfif *.png *.bmp *.tif *.tiff"),
                ("Tüm Dosyalar", "*.*")
            ]
        )
        if not selectedPath:
            return

        try:
            loadedImage = loadGrayscaleImage(selectedPath)
            stateData["selectedPath"] = selectedPath
            stateData["originalImage"] = loadedImage
            stateData["denoisedImage"] = None
            stateData["lastDenoiseValue"] = None
            statusLabel.config(text=f"Seçilen: {os.path.basename(selectedPath)}")
            saveButton.config(state="normal")
            resetButton.config(state="normal")
            renderPreviewImages()
        except Exception as errorInfo:
            messagebox.showerror("Hata", str(errorInfo))

    def handleResetButton():
        denoiseSlider.set(7)
        contrastSlider.set(2.0)
        sharpenSlider.set(1.0)
        renderPreviewImages()

    def handleSaveButton():
        if stateData["enhancedImage"] is None:
            return

        savePath = filedialog.asksaveasfilename(
            title="İyileştirilmiş Görüntüyü Kaydet",
            defaultextension=".png",
            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg"), ("Tüm Dosyalar", "*.*")]
        )
        if not savePath:
            return

        try:
            saveGrayscaleImage(stateData["enhancedImage"], savePath)
            messagebox.showinfo("Başarılı", f"Görüntü kaydedildi:\n{savePath}")
        except Exception as errorInfo:
            messagebox.showerror("Hata", str(errorInfo))

    selectButton = tk.Button(
        buttonFrame,
        text="Seç",
        command=handleSelectButton,
        width=10,
        height=1,
        font=("Arial", 9, "bold")
    )
    selectButton.grid(row=0, column=0, padx=4)

    resetButton = tk.Button(
        buttonFrame,
        text="Sıfırla",
        command=handleResetButton,
        width=10,
        height=1,
        font=("Arial", 9, "bold"),
        state="disabled"
    )
    resetButton.grid(row=0, column=1, padx=4)

    saveButton = tk.Button(
        buttonFrame,
        text="Kaydet",
        command=handleSaveButton,
        width=10,
        height=1,
        font=("Arial", 9, "bold"),
        state="disabled"
    )
    saveButton.grid(row=0, column=2, padx=4)

    appWindow.mainloop()


def main():
    openAppWindow()


if __name__ == "__main__":
    main()