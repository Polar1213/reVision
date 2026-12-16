# =============================================================================
# Constants - mostly written by Cursor/Grok
# =============================================================================

panelSize = 256
panelGap = 24
MARGIN = 24
labelHeight = 28
buttonArea = 72
controlsArea = 200
accuracyArea = 48
logoSize = 52
headerHeight = logoSize + 20
processCtrlArea = 56
processStepsPerTick = 2
processGridSeconds = 3
processSplitSeconds = 6

processReady = "ready"
processRunning = "running"
processPaused = "paused"
processFinished = "finished"

budgetMin = 50
budgetMax = 2500
budgetStep = 25
budgetDefault = 50
shapeSquare = "square"
shapeRectangle = "rectangle"
shapeTypes = (shapeSquare, shapeRectangle)

engineUniform = "uniform"
engineRecursive = "recursive"
engineIntelligent = "intelligent"
engineTypes = (engineUniform, engineRecursive, engineIntelligent)

colorLetterbox = (18, 18, 18)

imageFiletypes = [
    ("PNG or JPEG", "*.png *.jpg *.jpeg *.PNG *.JPG *.JPEG"),
    ("PNG", "*.png *.PNG"),
    ("JPEG", "*.jpg *.jpeg *.JPG *.JPEG"),
]

zoomStep = 1.12
minScale = 0.05
maxScale = 20.0
