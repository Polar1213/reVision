import math
from pathlib import Path
from tkinter import Tk, filedialog

from PIL import Image
from cmu_graphics import CMUImage, drawImage, drawLabel, drawLine, drawRect, rgb

from constants import (
    MARGIN,
    metricArea,
    buttonArea,
    colorLetterbox,
    controlsArea,
    engineIntelligent,
    engineRecursive,
    engineUniform,
    headerHeight,
    imageFiletypes,
    labelHeight,
    logoSize,
    maxScale,
    minScale,
    panelGap,
    panelSize,
    processCtrlArea,
    shapeRectangle,
    shapeSquare,
)
from image import PixImage
from metrics import calculateRegionSSE, normalizedMseScore
from intelligent import edgeTraceThreshold
from recursive import QuadTreeNode

colorBg = rgb(18, 18, 18)
colorPanelBg = rgb(12, 12, 12)
colorOutline = "white"
colorText = "white"
colorSelect = rgb(190, 255, 255)

# -----------------------------------------------------------------------------
# Hit testing
# -----------------------------------------------------------------------------

def pointInRect(x, y, left, top, width, height):
    return left <= x <= left + width and top <= y <= top + height

def hitButton(button, x, y):
    return pointInRect(x, y, button["left"], button["top"],
                       button["width"], button["height"])

# -----------------------------------------------------------------------------
# Upload and crop
# -----------------------------------------------------------------------------

def compositeToPanel(pilImage, scale, offsetX, offsetY, size=panelSize):
    rgb = pilImage.convert("RGB")
    srcW, srcH = rgb.size
    scaledW = max(1, int(round(srcW * scale)))
    scaledH = max(1, int(round(srcH * scale)))
    scaled = rgb.resize((scaledW, scaledH), Image.Resampling.LANCZOS)

    canvas = Image.new("RGB", (size, size), colorLetterbox)
    canvas.paste(scaled, (int(round(offsetX)), int(round(offsetY))))
    return canvas

def chooseImageFile():
    root = Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    path = filedialog.askopenfilename(
        title="Upload PNG or JPEG",
        filetypes=imageFiletypes,
    )
    root.destroy()
    return path

def refreshPendingPreview(self):
    if self.pendingPil is None:
        self.pendingPreview = None
        return
    fitted = compositeToPanel(
        self.pendingPil,
        self.pendingScale,
        self.pendingOffsetX,
        self.pendingOffsetY,
        panelSize,
    )
    self.pendingPreview = CMUImage(fitted)

def fitPending(self):
    srcW, srcH = self.pendingPil.size
    self.pendingScale = min(panelSize / srcW, panelSize / srcH)
    scaledW = srcW * self.pendingScale
    scaledH = srcH * self.pendingScale
    self.pendingOffsetX = (panelSize - scaledW) / 2
    self.pendingOffsetY = (panelSize - scaledH) / 2
    self.refreshPendingPreview()

def fillPending(self):
    srcW, srcH = self.pendingPil.size
    self.pendingScale = max(panelSize / srcW, panelSize / srcH)
    scaledW = srcW * self.pendingScale
    scaledH = srcH * self.pendingScale
    self.pendingOffsetX = (panelSize - scaledW) / 2
    self.pendingOffsetY = (panelSize - scaledH) / 2
    self.refreshPendingPreview()

def zoomPending(self, factor, anchorX=None, anchorY=None):
    if anchorX is None:
        anchorX = panelSize / 2
    if anchorY is None:
        anchorY = panelSize / 2

    oldScale = self.pendingScale
    newScale = max(minScale, min(maxScale, oldScale * factor))
    if newScale == oldScale:
        return

    imgX = (anchorX - self.pendingOffsetX) / oldScale
    imgY = (anchorY - self.pendingOffsetY) / oldScale
    self.pendingScale = newScale
    self.pendingOffsetX = anchorX - imgX * newScale
    self.pendingOffsetY = anchorY - imgY * newScale
    self.refreshPendingPreview()

def beginResizeSession(self, path):
    suffix = Path(path).suffix.lower()
    if suffix not in {".png", ".jpg", ".jpeg"}:
        return False

    with Image.open(path) as img:
        pending = img.convert("RGB").copy()

    self.pendingPath = str(path)
    self.pendingPil = pending
    self.isDragging = False
    self.fitPending()
    self.screen = "resize"
    return True

def cancelResizeSession(self):
    self.pendingPath = None
    self.pendingPil = None
    self.pendingPreview = None
    self.isDragging = False
    self.screen = "main"

def confirmResizeSession(self):
    if self.pendingPil is None:
        return

    fitted = compositeToPanel(
        self.pendingPil,
        self.pendingScale,
        self.pendingOffsetX,
        self.pendingOffsetY,
        panelSize,
    )

    self.sourcePath = self.pendingPath
    self.originalImage = PixImage.fromPil(fitted)
    self.originalDisplay = CMUImage(fitted)
    self.quadTreeRoot = QuadTreeNode.rootFromImage(self.originalImage)

    self.reconstruction = None
    self.reconstructionDisplay = None
    self.reconGridCols = 0
    self.reconGridRows = 0
    self.reconMetrics = None

    self.pendingPath = None
    self.pendingPil = None
    self.pendingPreview = None
    self.isDragging = False
    self.screen = "main"

def hitResizeButton(self, x, y):
    for name, button in self.resizeButtons.items():
        if pointInRect(x, y, button["left"], button["top"],
                       button["width"], button["height"]):
            return name
    return None

def pointInCropFrame(self, x, y):
    return pointInRect(x, y, self.cropLeft, self.cropTop,
                       self.cropSize, self.cropSize)

def startUpload(app):
    path = chooseImageFile()
    if path:
        app.model.beginResizeSession(path)

# -----------------------------------------------------------------------------
# Interface layout
# -----------------------------------------------------------------------------

def designWindowSize():
    width = MARGIN * 2 + panelSize * 2 + panelGap
    mainHeight = (
        MARGIN * 2 + headerHeight + labelHeight
        + panelSize + metricArea + buttonArea + controlsArea
    )
    processHeight = (
        MARGIN * 2 + headerHeight + labelHeight
        + panelSize + 16 + processCtrlArea + 24
    )
    return width, max(mainHeight, processHeight)

def desktopSize():
    import pygame  # pyright: ignore[reportMissingImports]
    sizes = pygame.display.get_desktop_sizes()
    if sizes:
        return sizes[0]
    info = pygame.display.Info()
    return info.current_w, info.current_h

def centerOsWindow(width, height):
    import pygame  # pyright: ignore[reportMissingImports]
    deskW, deskH = desktopSize()
    x = max(0, int((deskW - width) / 2))
    y = max(0, int((deskH - height) / 2))
    try:
        from pygame._sdl2.video import Window  # pyright: ignore[reportMissingImports]
        Window.from_display_module().position = (x, y)
        return
    except Exception:
        pass
    try:
        import ctypes
        hwnd = pygame.display.get_wm_info()["window"]
        ctypes.windll.user32.SetWindowPos(
            hwnd, 0, x, y, int(width), int(height), 0x0040
        )
    except Exception:
        pass

def toggleFullScreen(app):
    import pygame  # pyright: ignore[reportMissingImports]
    if app.model.fullScreen:
        width, height = designWindowSize()
        flags = pygame.RESIZABLE
        app.model.fullScreen = False
    else:
        width, height = desktopSize()
        flags = pygame.FULLSCREEN
        app.model.fullScreen = True
    width, height = int(width), int(height)
    screen = pygame.display.set_mode((width, height), flags)
    if not app.model.fullScreen:
        screen = pygame.display.set_mode((width, height), pygame.RESIZABLE)
        centerOsWindow(width, height)
    app._app._screen = screen
    app._app.handleResize(width, height)
    app._app._screen = pygame.display.get_surface()

def shiftBox(box, dx, dy):
    box["left"] += dx
    box["top"] += dy

def centerDesign(self, windowWidth, windowHeight):
    designWidth, designHeight = designWindowSize()
    dx = (windowWidth - designWidth) / 2
    dy = (windowHeight - designHeight) / 2
    self.logoLeft += dx
    self.logoTop += dy
    self.originalPanelLeft += dx
    self.originalPanelTop += dy
    self.reconPanelLeft += dx
    self.reconPanelTop += dy
    self.sliderLeft += dx
    self.sliderTop += dy
    self.budgetLabelX += dx
    self.budgetLabelY += dy
    shiftBox(self.budgetInputField, dx, dy)
    self.shapeTypeLabelX += dx
    self.shapeTypeLabelY += dy
    self.engineTypeLabelX += dx
    self.engineTypeLabelY += dy
    self.processPreviewLeft += dx
    self.processPreviewTop += dy
    self.processPreviewRight += dx
    self.processMathLeft += dx
    self.processMathTop += dy
    self.cropLeft += dx
    self.cropTop += dy
    for button in (
        self.uploadButton,
        self.processButton,
        self.reconstructButton,
        self.processBackButton,
        self.fullScreenButton,
    ):
        shiftBox(button, dx, dy)
    for button in self.shapeButtons.values():
        shiftBox(button, dx, dy)
    for button in self.engineButtons.values():
        shiftBox(button, dx, dy)
    for button in self.processControlButtons.values():
        shiftBox(button, dx, dy)
    for button in self.resizeButtons.values():
        shiftBox(button, dx, dy)

def buildInterfaceLayout(self, windowWidth, windowHeight):
    if self.fullScreen:
        layoutWidth = designWindowSize()[0]
    else:
        layoutWidth = windowWidth
    self.panelSize = panelSize
    self.cropSize = panelSize
    self.logoLeft = MARGIN
    self.logoTop = MARGIN
    self.originalPanelLeft = MARGIN
    self.originalPanelTop = MARGIN + headerHeight + labelHeight
    self.reconPanelLeft = MARGIN + panelSize + panelGap
    self.reconPanelTop = MARGIN + headerHeight + labelHeight

    buttonTop = self.originalPanelTop + panelSize + metricArea
    self.uploadButton = {
        "left": MARGIN,
        "top": buttonTop,
        "width": 140,
        "height": 32,
        "label": "Upload Image",
    }
    self.processButton = {
        "left": MARGIN + 140 + 12,
        "top": buttonTop,
        "width": 140,
        "height": 32,
        "label": "Process",
    }
    self.reconstructButton = {
        "left": MARGIN + 2 * (140 + 12),
        "top": buttonTop,
        "width": 140,
        "height": 32,
        "label": "Reconstruct",
    }

    controlsTop = buttonTop + 56
    controlH = 32
    self.sliderLeft = MARGIN
    self.sliderTop = controlsTop + 28
    self.sliderWidth = 220
    self.sliderTrackHeight = 6
    self.sliderHitPadding = 12
    self.budgetLabelX = self.sliderLeft + self.sliderWidth / 2
    self.budgetLabelY = controlsTop + 8
    self.budgetInputField = {
        "left": self.sliderLeft + (self.sliderWidth - 64) / 2,
        "top": self.sliderTop + 18,
        "width": 64,
        "height": 28,
    }

    shapeColLeft = MARGIN + 300
    shapeColWidth = layoutWidth - shapeColLeft - MARGIN
    shapeBtnW, shapeBtnH, shapeGap = 110, controlH, 12
    shapePairW = shapeBtnW * 2 + shapeGap
    shapeBtnStart = shapeColLeft + (shapeColWidth - shapePairW) / 2
    self.shapeTypeLabelX = shapeColLeft + shapeColWidth / 2
    self.shapeTypeLabelY = controlsTop + 8
    self.shapeButtons = {
        shapeSquare: {
            "left": shapeBtnStart,
            "top": controlsTop + 28,
            "width": shapeBtnW,
            "height": shapeBtnH,
            "label": "Square",
            "shape": shapeSquare,
        },
        shapeRectangle: {
            "left": shapeBtnStart + shapeBtnW + shapeGap,
            "top": controlsTop + 28,
            "width": shapeBtnW,
            "height": shapeBtnH,
            "label": "Rectangle",
            "shape": shapeRectangle,
        },
    }

    engineTop = controlsTop + 78
    engineBtnW, engineBtnH, engineGap = 140, controlH, 14
    enginePairW = engineBtnW * 2 + engineGap
    engineStart = (layoutWidth - enginePairW) / 2
    self.engineTypeLabelX = layoutWidth / 2
    self.engineTypeLabelY = engineTop + 8
    self.engineButtons = {
        engineUniform: {
            "left": engineStart,
            "top": engineTop + 28,
            "width": engineBtnW,
            "height": engineBtnH,
            "label": "Uniform Grid",
            "engine": engineUniform,
        },
        engineRecursive: {
            "left": engineStart + engineBtnW + engineGap,
            "top": engineTop + 28,
            "width": engineBtnW,
            "height": engineBtnH,
            "label": "Recursive",
            "engine": engineRecursive,
        },
        engineIntelligent: {
            "left": engineStart,
            "top": engineTop + 28 + engineBtnH + 12,
            "width": enginePairW,
            "height": engineBtnH,
            "label": "Intelligent Reconstruction",
            "engine": engineIntelligent,
        },
    }

    self.processPreviewSize = panelSize
    self.processPreviewLeft = self.originalPanelLeft
    self.processPreviewTop = self.originalPanelTop
    self.processPreviewRight = self.reconPanelLeft

    ctrlTop = self.processPreviewTop + panelSize + 16
    ctrlH = 32
    ctrlW = 100
    ctrlGap = 12
    ctrlLabels = ["Start", "Pause", "Resume", "Restart"]
    ctrlTotal = len(ctrlLabels) * ctrlW + (len(ctrlLabels) - 1) * ctrlGap
    ctrlStart = (layoutWidth - ctrlTotal) / 2
    self.processControlButtons = {}
    for i, label in enumerate(ctrlLabels):
        self.processControlButtons[label] = {
            "left": ctrlStart + i * (ctrlW + ctrlGap),
            "top": ctrlTop,
            "width": ctrlW,
            "height": ctrlH,
            "label": label,
        }

    self.processMathLeft = self.originalPanelLeft
    self.processMathTop = ctrlTop + ctrlH + 16
    self.processMathWidth = panelSize * 2 + panelGap

    self.fullScreenButton = {
        "left": layoutWidth - 12 - 120,
        "top": 12,
        "width": 120,
        "height": 28,
        "label": "Window" if self.fullScreen else "Full Screen",
    }
    self.processBackButton = {
        "left": self.fullScreenButton["left"] - 12 - 90,
        "top": 12,
        "width": 90,
        "height": 28,
        "label": "Back",
    }

    self.cropLeft = (layoutWidth - panelSize) / 2
    self.cropTop = self.originalPanelTop

    buttonTop = self.cropTop + panelSize + 16
    buttonH = 32
    buttonW = 72
    gap = 10
    labels = ["Zoom -", "Zoom +", "Fit", "Fill", "Cancel", "Confirm"]
    totalW = len(labels) * buttonW + (len(labels) - 1) * gap
    startLeft = (layoutWidth - totalW) / 2
    self.resizeButtons = {}
    for i, label in enumerate(labels):
        self.resizeButtons[label] = {
            "left": startLeft + i * (buttonW + gap),
            "top": buttonTop,
            "width": buttonW,
            "height": buttonH,
            "label": label,
        }

    if self.fullScreen:
        centerDesign(self, windowWidth, windowHeight)

# -----------------------------------------------------------------------------
# Drawing — buttons and main controls
# -----------------------------------------------------------------------------

def drawSelectionGlow(left, top, width, height):
    drawRect(left - 4, top - 4, width + 8, height + 8,
             fill=None, border=colorSelect, borderWidth=3,
             opacity=35, align="top-left")
    drawRect(left - 2, top - 2, width + 4, height + 4,
             fill=None, border=colorSelect, borderWidth=2,
             opacity=70, align="top-left")
    drawRect(left, top, width, height,
             fill=None, border=colorSelect, borderWidth=2,
             opacity=100, align="top-left")

def drawButton(button, selected=False, glow=False):
    left, top = button["left"], button["top"]
    width, height = button["width"], button["height"]
    if selected and glow:
        drawSelectionGlow(left, top, width, height)
    drawRect(left, top, width, height,
             fill=None, border=colorOutline,
             borderWidth=4 if selected else 2, align="top-left")
    drawLabel(button["label"],
              left + width / 2, top + height / 2,
              size=13, bold=selected, fill=colorText)

def drawBudgetSlider(m):
    drawLabel("Shape Budget", m.budgetLabelX, m.budgetLabelY,
              size=15, bold=True, fill=colorText)

    trackY = m.sliderTop + m.sliderTrackHeight / 2
    drawRect(m.sliderLeft, m.sliderTop, m.sliderWidth, m.sliderTrackHeight,
             fill=None, border=colorOutline, borderWidth=2, align="top-left")
    knobX = m.budgetToSliderX()
    drawRect(knobX - 6, trackY - 10, 12, 20,
             fill=colorBg, border=colorOutline, borderWidth=2, align="top-left")

    field = m.budgetInputField
    if m.budgetInputFocused:
        drawSelectionGlow(field["left"], field["top"], field["width"], field["height"])
    drawRect(field["left"], field["top"], field["width"], field["height"],
             fill=None, border=colorOutline,
             borderWidth=4 if m.budgetInputFocused else 2,
             align="top-left")
    displayText = m.budgetInputText if m.budgetInputFocused else str(m.budget)
    if m.budgetInputFocused:
        displayText = displayText + "|"
    drawLabel(displayText,
              field["left"] + field["width"] / 2,
              field["top"] + field["height"] / 2,
              size=15, bold=True, fill=colorText)

def drawShapeTypeControls(m):
    drawLabel("Shape Type", m.shapeTypeLabelX, m.shapeTypeLabelY,
              size=15, bold=True, fill=colorText)
    for shape, button in m.shapeButtons.items():
        drawButton(button, selected=(m.shapeType == shape), glow=True)

def drawEngineTypeControls(m):
    drawLabel("Reconstruction Type", m.engineTypeLabelX, m.engineTypeLabelY,
              size=15, bold=True, fill=colorText)
    for engine, button in m.engineButtons.items():
        drawButton(button, selected=(m.reconEngine == engine), glow=True)

def drawMainControls(m):
    drawBudgetSlider(m)
    drawShapeTypeControls(m)
    drawEngineTypeControls(m)

# -----------------------------------------------------------------------------
# Drawing — logo
# -----------------------------------------------------------------------------

def drawOutlineRect(left, top, width, height, borderWidth=1):
    drawRect(left, top, width, height, fill=None, border=colorOutline,
             borderWidth=borderWidth, align="top-left")

def hexVertices(cx, cy, radius):
    verts = []
    for i in range(6):
        angle = math.radians(-90 + i * 60)
        verts.append((cx + radius * math.cos(angle),
                      cy + radius * math.sin(angle)))
    return verts

def clipSegmentToLeft(x1, y1, x2, y2, midX):
    if x1 > midX and x2 > midX:
        return None
    if x1 <= midX and x2 <= midX:
        return (x1, y1, x2, y2)
    if x1 > midX:
        x1, y1, x2, y2 = x2, y2, x1, y1
    t = (midX - x1) / (x2 - x1)
    return (x1, y1, midX, y1 + t * (y2 - y1))

def drawHexLeftHalf(cx, cy, radius, lineWidth=1.5):
    verts = hexVertices(cx, cy, radius)
    for i in range(6):
        x1, y1 = verts[i]
        x2, y2 = verts[(i + 1) % 6]
        clipped = clipSegmentToLeft(x1, y1, x2, y2, cx)
        if clipped is not None:
            ax, ay, bx, by = clipped
            drawLine(ax, ay, bx, by, fill=colorOutline, lineWidth=lineWidth)

def drawReconstructionPatches(cx, cy, outerR, innerR, size):
    s = size
    outerPatches = [
        (0.02, -outerR * 0.95, s * 0.18, s * 0.07),
        (outerR * 0.55, -outerR * 0.55, s * 0.10, s * 0.16),
        (outerR * 0.72, -outerR * 0.08, s * 0.14, s * 0.08),
        (outerR * 0.48, outerR * 0.42, s * 0.12, s * 0.14),
        (0.04, outerR * 0.78, s * 0.22, s * 0.06),
    ]
    innerPatches = [
        (0.03, -innerR * 0.7, s * 0.12, s * 0.05),
        (innerR * 0.55, -innerR * 0.15, s * 0.06, s * 0.12),
        (innerR * 0.25, innerR * 0.45, s * 0.14, s * 0.06),
    ]

    for leftOff, topOff, w, h in outerPatches + innerPatches:
        drawOutlineRect(cx + leftOff, cy + topOff, w, h)

def drawLogoMark(left, top, size):
    cx = left + size / 2
    cy = top + size / 2
    outerR = size * 0.46
    innerR = size * 0.26

    drawHexLeftHalf(cx, cy, outerR, lineWidth=2)
    drawHexLeftHalf(cx, cy, innerR, lineWidth=1.5)

    drawReconstructionPatches(cx, cy, outerR, innerR, size)

def drawBrandHeader(logoLeft, logoTop):
    drawLogoMark(logoLeft, logoTop, logoSize)
    drawLabel(
        "reVision",
        logoLeft + logoSize + 14,
        logoTop + logoSize / 2,
        size=28,
        bold=True,
        fill=colorText,
        align="left",
    )

# -----------------------------------------------------------------------------
# Drawing — panels and screens
# -----------------------------------------------------------------------------

def drawPanelFrame(left, top, size, title):
    drawLabel(title, left + size / 2, top - labelHeight / 2,
              size=16, bold=True, fill=colorText)
    drawRect(left, top, size, size, fill=colorPanelBg,
             border=colorOutline, borderWidth=2, align="top-left")

def drawImagePanel(left, top, size, title, displayImage):
    drawPanelFrame(left, top, size, title)
    if displayImage is not None:
        drawImage(displayImage, left, top, width=size, height=size)

def _psnrText(psnr):
    if math.isinf(psnr):
        return "inf"
    return f"{psnr:.2f} dB"

def _ssimText(ssim):
    if ssim is None:
        return "n/a"
    return f"{ssim:.3f}"

def drawReconstructionAccuracy(m):
    metrics = m.reconMetrics
    if m.reconstruction is None or metrics is None:
        return
    lines = (
        f"Normalized MSE score {metrics['normalizedMseScore']:.1f}%",
        f"PSNR {_psnrText(metrics['psnr'])}",
        f"SSIM {_ssimText(metrics['ssim'])}",
    )
    x = m.reconPanelLeft + m.panelSize / 2
    y = m.reconPanelTop + m.panelSize + 14
    for index, line in enumerate(lines):
        drawLabel(line, x, y + index * 20, size=13, bold=index == 0, fill=colorText)

def redrawMain(app):
    m = app.model
    drawBrandHeader(m.logoLeft, m.logoTop)
    drawButton(m.fullScreenButton)
    drawImagePanel(m.originalPanelLeft, m.originalPanelTop,
                   m.panelSize, "Original Image", m.originalDisplay)
    drawImagePanel(m.reconPanelLeft, m.reconPanelTop,
                   m.panelSize, "Reconstruction", m.reconstructionDisplay)
    drawReconstructionAccuracy(m)
    drawButton(m.uploadButton)
    drawButton(m.processButton)
    drawButton(m.reconstructButton)
    drawMainControls(m)

def redrawResize(app):
    m = app.model
    drawBrandHeader(m.logoLeft, m.logoTop)
    drawButton(m.fullScreenButton)
    drawLabel("Fit & Resize", app.width / 2, m.cropTop - labelHeight / 2,
              size=16, bold=True, fill=colorText)

    drawRect(m.cropLeft, m.cropTop, m.cropSize, m.cropSize,
             fill=colorPanelBg, border=colorOutline, borderWidth=2,
             align="top-left")
    if m.pendingPreview is not None:
        drawImage(m.pendingPreview, m.cropLeft, m.cropTop,
                  width=m.cropSize, height=m.cropSize)
    drawRect(m.cropLeft, m.cropTop, m.cropSize, m.cropSize,
             fill=None, border=colorOutline, borderWidth=2, align="top-left")

    for button in m.resizeButtons.values():
        drawButton(button)

    scalePct = int(round(m.pendingScale * 100))
    drawLabel(f"Scale: {scalePct}%",
              app.width / 2,
              m.resizeButtons["Confirm"]["top"] + 48,
              size=12, fill=colorText)

def renderedMseScore(session):
    working = session.renderWorking()
    _sse, mse = calculateRegionSSE(
        session.image, working, 0, 0, session.image.width, session.image.height
    )
    return f"{normalizedMseScore(mse):.1f}%"

def processMathEntries(m):
    session = m.processSession
    if session is None:
        return [
            ("line", "Upload an image to see how it is rebuilt."),
        ]
    if session.engine == engineUniform:
        return [
            ("line", "Each cell becomes its average color."),
            ("line", "average = sum(R, G, B) / pixel count"),
            ("line", "SSE = sum (pixel - average)^2"),
            ("line", "score = 100 * (1 - MSE / 255^2)"),
            ("row", "Grid", f"{session.cols} x {session.rows}"),
            ("row", "MSE score", renderedMseScore(session)),
        ]
    if session.engine == engineRecursive:
        progress = session.progress
        return [
            ("line", "The biggest error drop is split next."),
            ("line", "gain = parent SSE - child SSE"),
            ("line", "priority = gain / added shapes"),
            ("line", "square adds 3, rectangle adds 1"),
            ("line", "score = 100 * (1 - MSE / 255^2)"),
            ("row", "Leaves", f"{progress.leafCount} / {progress.budget}"),
            ("row", "Gain", f"{progress.gain:,}"),
            ("row", "MSE score", renderedMseScore(session)),
        ]
    if session.stage == "grey":
        return [
            ("line", "Brightness is used to find edges."),
            ("line", "Y = 0.299R + 0.587G + 0.114B"),
        ]
    if session.stage == "edge":
        cutoff = session.edgePeak * edgeTraceThreshold
        return [
            ("line", "A strong edge becomes a wall."),
            ("line", "wall if strength >= 0.30 x peak"),
            ("row", "Cutoff", f"{cutoff:,.0f}"),
        ]
    if session.stage == "entropy":
        entropy = "--"
        if session.entropyIndex > 0 and session.lastEntropy is not None:
            entropy = f"{session.lastEntropy:.2f}"
        return [
            ("line", "High entropy fits one color poorly."),
            ("line", "H = -sum p log2(p)"),
            ("row", "Entropy", entropy),
        ]
    if session.stage == "sse":
        sse = "--"
        if session.sseIndex > 0 and session.lastSSE is not None:
            sse = f"{session.lastSSE:,}"
        return [
            ("line", "SSE is the error of one average color."),
            ("line", "SSE = sum (pixel - average)^2"),
            ("row", "SSE", sse),
        ]
    if session.floodRegions is None:
        count = "--"
    else:
        count = f"{len(session.floodRegions)} / {session.budget}"
    return [
        ("line", "Touching open pixels share one average."),
        ("line", "count = min(regions, budget)"),
        ("row", "Regions", count),
    ]

def mathEntrySize(entry):
    if entry[0] == "line":
        return 15, int(len(entry[1]) * 15 * 0.75)
    label, value = entry[1], entry[2]
    return 18, int((len(label) + len(value) + 4) * 18 * 0.75)

def drawProcessMath(m):
    entries = processMathEntries(m)
    padX, padY, gap = 24, 16, 12
    contentWidth = 0
    contentHeight = padY
    for entry in entries:
        size, textWidth = mathEntrySize(entry)
        if textWidth > contentWidth:
            contentWidth = textWidth
        contentHeight += size + gap
    contentHeight += padY - gap

    width = contentWidth + padX * 2
    limitWidth = min(m.processMathWidth, m.windowWidth - 2 * MARGIN)
    if width > limitWidth:
        width = limitWidth
    height = contentHeight
    left = m.processMathLeft + (m.processMathWidth - width) / 2
    top = m.processMathTop
    if left < MARGIN:
        left = MARGIN
    if left + width > m.windowWidth - MARGIN:
        left = max(MARGIN, m.windowWidth - MARGIN - width)
    bottomLimit = m.windowHeight - MARGIN
    if top + height > bottomLimit:
        height = bottomLimit - top
    if height < 36:
        return

    drawRect(left, top, width, height, fill=colorPanelBg,
             border=colorOutline, borderWidth=2, align="top-left")
    y = top + padY
    center = left + width / 2
    for entry in entries:
        size, textWidth = mathEntrySize(entry)
        if y + size > top + height - 8:
            break
        if entry[0] == "line":
            drawLabel(entry[1], center, y + size / 2,
                      size=size, fill=colorText)
        else:
            drawLabel(entry[1], center - 12, y + size / 2,
                      size=size, fill=colorText, align="right")
            drawLabel(entry[2], center + 12, y + size / 2,
                      size=size, bold=True, fill=colorText, align="left")
        y += size + gap

def redrawProcess(app):
    m = app.model
    drawBrandHeader(m.logoLeft, m.logoTop)
    drawButton(m.fullScreenButton)
    drawButton(m.processBackButton)

    drawImagePanel(m.originalPanelLeft, m.originalPanelTop,
                   m.panelSize, "Original", m.originalDisplay)
    if m.reconEngine == engineIntelligent and m.processSession is not None:
        workingTitle = m.processSession.stageTitle
    elif m.reconEngine == engineIntelligent:
        workingTitle = "Greyscale"
    else:
        workingTitle = "Working"
    drawImagePanel(m.reconPanelLeft, m.reconPanelTop,
                   m.panelSize, workingTitle, m.processWorkingDisplay)

    for button in m.processControlButtons.values():
        drawButton(button)
    drawProcessMath(m)

def redrawAll(app):
    drawRect(0, 0, app.width, app.height, fill=colorBg, align="top-left")
    if app.model.screen == "resize":
        redrawResize(app)
    elif app.model.screen == "process":
        redrawProcess(app)
    else:
        redrawMain(app)
