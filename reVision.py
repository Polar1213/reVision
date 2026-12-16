from pathlib import Path
import sys

cmuGraphicsDir = Path(__file__).resolve().parents[1] / "cmu_graphics-version-2.0.3"
if str(cmuGraphicsDir) not in sys.path:
    sys.path.insert(0, str(cmuGraphicsDir))

# CMU Graphics looks for the name app in this file when runApp starts.
from cmu_graphics import app, runApp

from constants import zoomStep, panelSize
from interface import (
    buildInterfaceLayout,
    designWindowSize,
    hitButton,
    redrawAll,
    startUpload,
    toggleFullScreen,
)
from model import ReVisionModel

# -----------------------------------------------------------------------------
# Input handlers
# -----------------------------------------------------------------------------

# --- App lifecycle ---

def onAppStart(app):
    app.model = ReVisionModel(app.width, app.height)

def onResize(app):
    app.model.windowWidth = app.width
    app.model.windowHeight = app.height
    buildInterfaceLayout(app.model, app.width, app.height)

# --- Mouse ---

def onMousePress(app, mouseX, mouseY):
    m = app.model

    if hitButton(m.fullScreenButton, mouseX, mouseY):
        toggleFullScreen(app)
        return

    if m.screen == "main":
        clickedBudgetInput = hitButton(m.budgetInputField, mouseX, mouseY)

        if clickedBudgetInput:
            m.focusBudgetInput()
            return

        if m.pointInSlider(mouseX, mouseY):
            if m.budgetInputFocused:
                m.commitBudgetInput()
            m.budgetSliderDragging = True
            m.setBudget(m.sliderXToBudget(mouseX), snap=True)
            return

        if m.budgetInputFocused:
            m.commitBudgetInput()

        if hitButton(m.uploadButton, mouseX, mouseY):
            startUpload(app)
        elif hitButton(m.processButton, mouseX, mouseY):
            m.openProcessTab()
        elif hitButton(m.reconstructButton, mouseX, mouseY):
            m.runReconstruction()
        else:
            handled = False
            for shapeButton in m.shapeButtons.values():
                if hitButton(shapeButton, mouseX, mouseY):
                    m.setShapeType(shapeButton["shape"])
                    handled = True
                    break
            if not handled:
                for engineButton in m.engineButtons.values():
                    if hitButton(engineButton, mouseX, mouseY):
                        m.setReconEngine(engineButton["engine"])
                        break
        return

    if m.screen == "process":
        if hitButton(m.processBackButton, mouseX, mouseY):
            m.closeProcessTab()
            return
        for name, button in m.processControlButtons.items():
            if hitButton(button, mouseX, mouseY):
                if name == "Start":
                    m.processStart()
                elif name == "Pause":
                    m.processPause()
                elif name == "Resume":
                    m.processResume()
                elif name == "Restart":
                    m.processRestart()
                return
        return

    button = m.hitResizeButton(mouseX, mouseY)
    if button == "Zoom -":
        m.zoomPending(1 / zoomStep)
    elif button == "Zoom +":
        m.zoomPending(zoomStep)
    elif button == "Fit":
        m.fitPending()
    elif button == "Fill":
        m.fillPending()
    elif button == "Cancel":
        m.cancelResizeSession()
    elif button == "Confirm":
        m.confirmResizeSession()
    elif m.pointInCropFrame(mouseX, mouseY):
        m.isDragging = True
        m.dragLastX = mouseX
        m.dragLastY = mouseY

def onMouseDrag(app, mouseX, mouseY):
    m = app.model
    if m.screen == "main" and m.budgetSliderDragging:
        m.setBudget(m.sliderXToBudget(mouseX), snap=True)
        return

    if m.screen != "resize" or not m.isDragging:
        return
    view = m.panelSize if m.panelSize else panelSize
    dx = (mouseX - m.dragLastX) * (panelSize / view)
    dy = (mouseY - m.dragLastY) * (panelSize / view)
    m.pendingOffsetX += dx
    m.pendingOffsetY += dy
    m.dragLastX = mouseX
    m.dragLastY = mouseY
    m.refreshPendingPreview()

def onMouseRelease(app, mouseX, mouseY):
    app.model.isDragging = False
    app.model.budgetSliderDragging = False

# --- Keyboard and animation tick ---

def onKeyPress(app, key, modifiers):
    m = app.model

    if m.screen == "main":
        if m.budgetInputFocused:
            m.handleBudgetInputKey(key)
        return

    if m.screen == "process":
        if key == "escape":
            m.closeProcessTab()
        return

    if m.screen != "resize":
        return

    if key in ("+", "="):
        m.zoomPending(zoomStep)
    elif key == "-":
        m.zoomPending(1 / zoomStep)
    elif key.lower() == "f":
        m.fitPending()
    elif key == "enter":
        m.confirmResizeSession()
    elif key == "escape":
        m.cancelResizeSession()

def onStep(app):
    if app.model.screen == "process":
        app.model.advanceProcessAnimation()

# =============================================================================
# App launch
# =============================================================================

windowWidth, windowHeight = designWindowSize()
runApp(width=windowWidth, height=windowHeight)
