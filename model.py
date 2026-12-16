from cmu_graphics import CMUImage

from constants import (
    budgetDefault,
    budgetMax,
    budgetMin,
    budgetStep,
    engineIntelligent,
    engineRecursive,
    engineTypes,
    engineUniform,
    processFinished,
    processPaused,
    processReady,
    processRunning,
    processStepsPerTick,
    shapeSquare,
    shapeTypes,
)
from image import accuracyFromMSE, calculateRegionSSE
from intelligent import IntelligentProcessSession, intelligentReconstruct
from interface import (
    beginResizeSession,
    buildInterfaceLayout,
    cancelResizeSession,
    confirmResizeSession,
    fillPending,
    fitPending,
    hitResizeButton,
    pointInCropFrame,
    pointInRect,
    refreshPendingPreview,
    zoomPending,
)
from recursive import (
    AdaptiveSplitSession,
    QuadTreeNode,
    adaptiveQuadtreeReconstruct,
)
from uniform import UniformGridSession, uniformGridReconstruct

# -----------------------------------------------------------------------------
# App model — budget, shape, engine, and reconstruction
# -----------------------------------------------------------------------------

class ReVisionModel:
    def __init__(self, windowWidth, windowHeight):
        self.windowWidth = windowWidth
        self.windowHeight = windowHeight
        self.screen = "main"
        self.fullScreen = False
        buildInterfaceLayout(self, windowWidth, windowHeight)

        self.budget = budgetDefault
        self.budgetInputText = str(budgetDefault)
        self.budgetInputFocused = False
        self.budgetSliderDragging = False
        self.shapeType = shapeSquare
        self.reconEngine = engineUniform

        self.sourcePath = None
        self.originalImage = None
        self.originalDisplay = None
        self.quadTreeRoot = None
        self.reconstruction = None
        self.reconstructionDisplay = None
        self.reconGridCols = 0
        self.reconGridRows = 0
        self.reconSSE = 0
        self.reconMSE = 0.0
        self.reconAccuracy = None

        self.processState = processReady
        self.processSession = None
        self.processWorkingDisplay = None

        self.pendingPath = None
        self.pendingPil = None
        self.pendingScale = 1.0
        self.pendingOffsetX = 0.0
        self.pendingOffsetY = 0.0
        self.pendingPreview = None
        self.isDragging = False
        self.dragLastX = 0
        self.dragLastY = 0

    # --- Process screen controls ---

    def openProcessTab(self):
        self.screen = "process"
        self.resetProcessAnimation(autoStart=False)

    def closeProcessTab(self):
        self.processState = processReady
        self.processSession = None
        self.screen = "main"

    def resetProcessAnimation(self, autoStart=False):
        self.processSession = None
        self.processWorkingDisplay = None
        if self.originalImage is None:
            self.processState = processReady
            return

        self.processSession = makeProcessSession(
            self.originalImage, self.budget, self.shapeType, self.reconEngine
        )
        self.refreshProcessWorkingDisplay()
        self.processState = processRunning if autoStart else processReady

    def refreshProcessWorkingDisplay(self):
        if self.originalImage is None or self.processSession is None:
            self.processWorkingDisplay = None
            return
        painted = self.processSession.renderWorking()
        self.processWorkingDisplay = CMUImage(painted.toPil())

    def processStart(self):
        if self.originalImage is None:
            return
        if self.processSession is None or self.processState == processFinished:
            self.resetProcessAnimation(autoStart=True)
            return
        if self.processState in (processReady, processPaused):
            self.processState = processRunning

    def processPause(self):
        if self.processState == processRunning:
            self.processState = processPaused

    def processResume(self):
        if self.processState == processPaused:
            self.processState = processRunning

    def processRestart(self):
        if self.originalImage is None:
            return
        self.resetProcessAnimation(autoStart=True)

    def advanceProcessSteps(self, stepCount=processStepsPerTick):
        if self.processState != processRunning:
            return 0
        if self.processSession is None or self.originalImage is None:
            self.processState = processReady
            return 0

        did = self.processSession.stepMany(stepCount)
        self.refreshProcessWorkingDisplay()

        if did == 0 or not self.processSession.hasMoreSteps():
            self.processState = processFinished
        return did

    def advanceProcessAnimation(self):
        if self.processState == processRunning:
            self.advanceProcessSteps(processStepsPerTick)

    # --- Budget, shape, and engine controls ---

    def setBudget(self, value, snap=False):
        value = int(value)
        if snap:
            value = int(round(value / budgetStep) * budgetStep)
        self.budget = max(budgetMin, min(budgetMax, value))
        if not self.budgetInputFocused:
            self.budgetInputText = str(self.budget)

    def budgetToSliderX(self):
        span = budgetMax - budgetMin
        t = 0 if span == 0 else (self.budget - budgetMin) / span
        return self.sliderLeft + t * self.sliderWidth

    def sliderXToBudget(self, mouseX):
        t = (mouseX - self.sliderLeft) / self.sliderWidth
        t = max(0.0, min(1.0, t))
        raw = budgetMin + t * (budgetMax - budgetMin)
        return int(round(raw / budgetStep) * budgetStep)

    def pointInSlider(self, x, y):
        return pointInRect(
            x, y,
            self.sliderLeft - 4,
            self.sliderTop - self.sliderHitPadding,
            self.sliderWidth + 8,
            self.sliderTrackHeight + 2 * self.sliderHitPadding,
        )

    def commitBudgetInput(self):
        text = self.budgetInputText.strip()
        if text.isdigit():
            self.setBudget(int(text), snap=False)
        self.budgetInputText = str(self.budget)
        self.budgetInputFocused = False

    def focusBudgetInput(self):
        self.budgetSliderDragging = False
        self.budgetInputFocused = True
        self.budgetInputText = str(self.budget)

    def handleBudgetInputKey(self, key):
        if key == "enter":
            self.commitBudgetInput()
        elif key == "escape":
            self.budgetInputText = str(self.budget)
            self.budgetInputFocused = False
        elif key == "backspace":
            self.budgetInputText = self.budgetInputText[:-1]
        elif len(key) == 1 and key.isdigit():
            if len(self.budgetInputText) < 4:
                self.budgetInputText += key

    def setShapeType(self, shapeType):
        if shapeType in shapeTypes:
            self.shapeType = shapeType
            if self.budgetInputFocused:
                self.commitBudgetInput()

    def setReconEngine(self, engine):
        if engine in engineTypes:
            self.reconEngine = engine
            if self.budgetInputFocused:
                self.commitBudgetInput()

    # --- Run reconstruction ---

    def _applyReconstructionResult(self, result):
        self.reconstruction = result
        self.reconstructionDisplay = CMUImage(result.toPil())
        self.reconSSE, self.reconMSE = calculateRegionSSE(
            self.originalImage,
            result,
            0, 0,
            self.originalImage.width,
            self.originalImage.height,
        )
        self.reconAccuracy = accuracyFromMSE(self.reconMSE)

    def runUniformGridReconstruction(self):
        if self.originalImage is None:
            return

        result, cols, rows = uniformGridReconstruct(
            self.originalImage, self.budget, self.shapeType
        )
        self.reconGridCols = cols
        self.reconGridRows = rows
        self.quadTreeRoot = QuadTreeNode.rootFromImage(self.originalImage)
        self._applyReconstructionResult(result)

    def runAdaptiveQuadtreeReconstruction(self):
        if self.originalImage is None:
            return

        result, root, leafCount = adaptiveQuadtreeReconstruct(
            self.originalImage, self.budget, self.shapeType
        )
        self.quadTreeRoot = root
        self.reconGridCols = leafCount
        self.reconGridRows = 1
        self._applyReconstructionResult(result)

    def runIntelligentReconstruction(self):
        if self.originalImage is None:
            return

        result, root, leafCount = intelligentReconstruct(
            self.originalImage, self.budget, self.shapeType
        )
        self.quadTreeRoot = root
        self.reconGridCols = leafCount
        self.reconGridRows = 1
        self._applyReconstructionResult(result)

    def runReconstruction(self):
        if self.reconEngine == engineUniform:
            self.runUniformGridReconstruction()
        elif self.reconEngine == engineIntelligent:
            self.runIntelligentReconstruction()
        else:
            self.runAdaptiveQuadtreeReconstruction()

ReVisionModel.refreshPendingPreview = refreshPendingPreview
ReVisionModel.fitPending = fitPending
ReVisionModel.fillPending = fillPending
ReVisionModel.zoomPending = zoomPending
ReVisionModel.beginResizeSession = beginResizeSession
ReVisionModel.cancelResizeSession = cancelResizeSession
ReVisionModel.confirmResizeSession = confirmResizeSession
ReVisionModel.hitResizeButton = hitResizeButton
ReVisionModel.pointInCropFrame = pointInCropFrame

# =============================================================================
# Process session dispatch
# =============================================================================

def makeProcessSession(image, budget, shapeType, engine):
    if engine == engineIntelligent:
        return IntelligentProcessSession(image, budget, shapeType)
    if engine == engineRecursive:
        return AdaptiveSplitSession(image, budget, shapeType)
    return UniformGridSession(image, budget, shapeType)
