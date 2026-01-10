function updateVizVisibility(show = false) {
    if (!vizWrapper) return;
    vizWrapper.style.display = show ? 'block' : 'none';
}

const WORK_MINUTES = 20;
const BREAK_SECONDS = 20;

let timer;
let isRunning = false;
let currentMinutes = WORK_MINUTES;
let currentSeconds = 0;
let isBreak = false;

let videoStream = null;
let canvas = null;
let context = null;
let lightCheckInterval = null;
const LIGHT_THRESHOLD = 50; 

let faceDetector = null;
let distanceCheckInterval = null;
let distanceWarningActive = false;
let distanceSafeReadings = 0;
const SAFE_CLEAR_COUNT = 3; 

const CALIBRATION_FACE_WIDTH_PERCENT = 0.25; 
const CALIBRATION_DISTANCE_CM = 50;          
const WARNING_DISTANCE_CM = 30;              

let blazeModel = null;
let lastFaceWidthEMA = null;
const EMA_ALPHA = 0.5; 
let widthHistory = [];
const MAX_WIDTH_HISTORY = 5;
const MIN_BLAZEFACE_PROB = 0.2; 

const workDisplay = document.getElementById('work-display');
const breakDisplay = document.getElementById('break-display');
const statusDisplay = document.getElementById('status');
const workProgressEl = document.getElementById('work-progress');
const breakProgressEl = document.getElementById('break-progress');
const workCard = document.getElementById('work-timer');
const pauseBtn = document.getElementById('pause-btn');
const resetBtn = document.getElementById('reset-btn');
const timerControls = document.getElementById('timer-controls');
const faceIndicator = document.getElementById('face-indicator');
const vizCanvas = document.getElementById('viz-canvas');
let vizCtx = vizCanvas ? vizCanvas.getContext('2d') : null;
let videoEl = null; 
const vizWrapper = document.querySelector('.viz-wrapper');

const lightLevelEl = document.getElementById('light-level');
const distanceLevelEl = document.getElementById('distance-level');
const metricLight = document.getElementById('metric-light');
const metricDistance = document.getElementById('metric-distance');

const slideTrack = document.getElementById('slide-track');
const slideViewport = document.querySelector('.slide-viewport');
const slideTimer = document.getElementById('slide-timer');
const slideDiet = document.getElementById('slide-diet');
const slideExercises = document.getElementById('slide-exercises');
const slideCleaning = document.getElementById('slide-cleaning');
const slides = [slideTimer, slideDiet, slideExercises, slideCleaning];
let slideIndex = 0;

const navTimer = document.getElementById('nav-timer');
const navDiet = document.getElementById('nav-diet');
const navExercises = document.getElementById('nav-exercises');
const navCleaning = document.getElementById('nav-cleaning');
const navItems = [navTimer, navDiet, navExercises, navCleaning];
function applySlide() {
    if (!slideTrack) return;
    const slideWidth = slideViewport ? slideViewport.clientWidth : 180;
    const offset = -slideIndex * slideWidth; 
    slideTrack.style.transform = `translateX(${offset}px)`;
    slides.forEach((el, idx) => el && el.setAttribute('aria-hidden', idx === slideIndex ? 'false' : 'true'));
    
    if (timerControls) {
        timerControls.style.display = (slideIndex === 0) ? 'inline-flex' : 'none';
    }
    
    if (navItems && navItems.length) {
        navItems.forEach((btn, idx) => {
            if (!btn) return;
            if (idx === slideIndex) {
                btn.classList.add('active');
                btn.setAttribute('aria-current', 'page');
            } else {
                btn.classList.remove('active');
                btn.removeAttribute('aria-current');
            }
        });
    }
}

if (navTimer) navTimer.addEventListener('click', () => { slideIndex = 0; applySlide(); });
if (navDiet) navDiet.addEventListener('click', () => { slideIndex = 1; applySlide(); });
if (navExercises) navExercises.addEventListener('click', () => { slideIndex = 2; applySlide(); });
if (navCleaning) navCleaning.addEventListener('click', () => { slideIndex = 3; applySlide(); });

const WORK_RING_R = 45;
const WORK_RING_CIRC = 2 * Math.PI * WORK_RING_R;
const BREAK_RING_R = 35;
const BREAK_RING_CIRC = 2 * Math.PI * BREAK_RING_R;
function updateDisplay() {
    
    const totalWorkSeconds = WORK_MINUTES * 60;
    const totalBreakSeconds = BREAK_SECONDS;
    let remainingWork = 0;
    let remainingBreak = 0;

    if (!isBreak) {
        remainingWork = currentMinutes * 60 + currentSeconds;
        remainingBreak = totalBreakSeconds; 
    } else {
        remainingWork = 0; 
        remainingBreak = currentSeconds; 
    }

    if (workDisplay) {
        const wm = Math.floor(remainingWork / 60);
        const ws = remainingWork % 60;
        workDisplay.textContent = `${wm.toString().padStart(2, '0')}:${ws.toString().padStart(2, '0')}`;
    }
    if (breakDisplay) {
        const bm = Math.floor(remainingBreak / 60);
        const bs = remainingBreak % 60;
        breakDisplay.textContent = `${bm.toString().padStart(2, '0')}:${bs.toString().padStart(2, '0')}`;
    }

    if (workProgressEl) {
        workProgressEl.style.strokeDasharray = `${WORK_RING_CIRC}`;
        const progress = Math.max(0, Math.min(1, remainingWork / totalWorkSeconds)); 
        const offset = WORK_RING_CIRC * (1 - progress);
        workProgressEl.style.strokeDashoffset = `${offset}`;
    }
    if (breakProgressEl) {
        breakProgressEl.style.strokeDasharray = `${BREAK_RING_CIRC}`;
        const progress = Math.max(0, Math.min(1, remainingBreak / totalBreakSeconds)); 
        const offset = BREAK_RING_CIRC * (1 - progress);
        breakProgressEl.style.strokeDashoffset = `${offset}`;
    }

    if (workCard) {
        if (!isBreak) {
            workCard.classList.add('mode-work');
            workCard.classList.remove('mode-break');
        } else {
            workCard.classList.add('mode-break');
            workCard.classList.remove('mode-work');
        }
    }
}

function clearViz() {
    if (!vizCtx || !vizCanvas) return;
    vizCtx.clearRect(0, 0, vizCanvas.width, vizCanvas.height);
}

function drawDetections(blazeBoxes, fdBoxes) {
    if (!vizCtx || !vizCanvas || !videoEl) return;
    const cw = vizCanvas.width, ch = vizCanvas.height;
    
    try { vizCtx.drawImage(videoEl, 0, 0, cw, ch); } catch {}

    vizCtx.lineWidth = 2;
    for (const [x1, y1, x2, y2] of blazeBoxes) {
        drawBox(x1, y1, x2, y2, '#28a745');
    }
    
    for (const [x1, y1, x2, y2] of fdBoxes) {
        drawBox(x1, y1, x2, y2, '#1a73e8');
    }
}

function drawBox(x1, y1, x2, y2, color) {
    const cw = vizCanvas.width, ch = vizCanvas.height;
    
    const vw = videoEl.videoWidth || cw;
    const vh = videoEl.videoHeight || ch;
    const sx = cw / vw, sy = ch / vh;
    vizCtx.strokeStyle = color;
    vizCtx.strokeRect(x1 * sx, y1 * sy, (x2 - x1) * sx, (y2 - y1) * sy);
}

function setFaceIndicator(detected) {
    if (!faceIndicator) return;
    faceIndicator.classList.toggle('detected', detected);
    faceIndicator.classList.toggle('not-detected', !detected);
    const dot = faceIndicator.querySelector('.dot');
    const label = faceIndicator.querySelector('.label');
    if (dot) {
        dot.style.background = detected ? '#22c55e' : '#dc3545';
    }
    if (label) {
        label.textContent = detected ? 'Face detected' : 'Face not detected';
        label.style.color = detected ? '#22c55e' : '#dc3545';
    }
}

function pauseTimer() {
    if (!isRunning) return;
    clearInterval(timer);
    isRunning = false;
    if (pauseBtn) pauseBtn.textContent = 'Resume';
}

function resumeTimer() {
    if (isRunning) return;
    startTimer();
    if (pauseBtn) pauseBtn.textContent = 'Pause';
}

function resetTimer() {
    clearInterval(timer);
    isRunning = false;
    currentMinutes = WORK_MINUTES;
    currentSeconds = 0;
    isBreak = false;
    if (pauseBtn) pauseBtn.textContent = 'Start';
    updateDisplay();
}

function startTimer() {
    isRunning = true;
    timer = setInterval(() => {
        if (isBreak) {
            if (currentSeconds > 0) {
                currentSeconds--;
            } else {
                currentMinutes = WORK_MINUTES;
                currentSeconds = 0;
                isBreak = false;
                if (typeof statusDisplay !== 'undefined' && statusDisplay) statusDisplay.textContent = 'Work Time';
            }
        } else {
            if (currentMinutes > 0) {
                if (currentSeconds === 0) {
                    currentMinutes--;
                    currentSeconds = 59;
                } else {
                    currentSeconds--;
                }
            } else {
                currentMinutes = 0;
                currentSeconds = BREAK_SECONDS;
                isBreak = true;
                if (typeof statusDisplay !== 'undefined' && statusDisplay) statusDisplay.textContent = 'Break Time';
            }
        }
        updateDisplay();
    }, 1000);
}

async function initCamera() {
    try {
        videoStream = await navigator.mediaDevices.getUserMedia({
            video: {
                facingMode: 'user',
                width: { ideal: 1280 },
                height: { ideal: 720 }
            }
        });
        const video = document.createElement('video');
        videoEl = video;
        
        video.autoplay = true;
        video.muted = true;
        video.playsInline = true;
        video.setAttribute('autoplay', '');
        video.setAttribute('muted', '');
        video.setAttribute('playsinline', '');
        video.setAttribute('webkit-playsinline', '');
        
        video.style.position = 'fixed';
        video.style.left = '-9999px';
        video.style.top = '-9999px';
        video.style.width = '1px';
        video.style.height = '1px';
        video.style.opacity = '0';
        document.body.appendChild(video);
        video.srcObject = videoStream;
        
        const startIfReady = async () => {
            
            if (vizCanvas) {
                vizCanvas.width = video.videoWidth || 640;
                vizCanvas.height = video.videoHeight || 480;
            }
            
            canvas = document.createElement('canvas');
            context = canvas.getContext('2d');
            canvas.width = 320;
            canvas.height = 240;
            
            try {
                if (window.tf && typeof tf.ready === 'function') {
                    await tf.ready();
                    
                    try {
                        await tf.setBackend('webgl');
                    } catch {
                        console.log('WebGL not available, using CPU backend');
                        await tf.setBackend('cpu');
                    }
                    console.log('TF.js backend:', tf.getBackend());
                }
            } catch (e) {
                console.warn('TF.js init error:', e);
            }
            
            await initFaceDetection();
            
            startLightDetection(video);
            startDistanceDetection(video);
            console.log('Camera initialized for light and distance detection');
        };

        let started = false;
        const onMeta = async () => {
            if (started) return; started = true; await startIfReady();
            video.removeEventListener('loadedmetadata', onMeta);
        };
        video.addEventListener('loadedmetadata', onMeta);
        
        let playFailed = false;
        try { await video.play(); } catch (e) { playFailed = true; }
        
        if (video.readyState >= 1 && !started) {
            await onMeta();
        }
        
        setTimeout(() => {
            if (!started || video.readyState < 1) {
                let btn = document.getElementById('enable-camera-btn');
                if (!btn) {
                    btn = document.createElement('button');
                    btn.id = 'enable-camera-btn';
                    btn.textContent = 'Enable Camera';
                    btn.style.position = 'fixed';
                    btn.style.bottom = '16px';
                    btn.style.right = '16px';
                    btn.style.zIndex = '10000';
                    btn.style.padding = '10px 14px';
                    btn.style.borderRadius = '8px';
                    btn.style.border = '1px solid #e5e7eb';
                    btn.style.background = '#2563eb';
                    btn.style.color = '#fff';
                    btn.addEventListener('click', async () => {
                        btn.remove();
                        try { await video.play(); } catch {}
                        if (video.readyState >= 1 && !started) {
                            await onMeta();
                        }
                    });
                    document.body.appendChild(btn);
                }
            }
        }, 2000);
        
    } catch (error) {
        console.warn('Camera access denied or not available:', error);
        showWarning('light-warning', 'Camera access required for light and distance detection');
    }
}

function startLightDetection(video) {
    lightCheckInterval = setInterval(() => {
        if (video.readyState === video.HAVE_ENOUGH_DATA) {
            context.drawImage(video, 0, 0, canvas.width, canvas.height);
            const imageData = context.getImageData(0, 0, canvas.width, canvas.height);
            const brightness = calculateBrightness(imageData);
            
            if (lightLevelEl) {
                lightLevelEl.textContent = `${Math.round(brightness)}/255`;
            }
            if (metricLight) {
                metricLight.classList.toggle('warn', brightness < LIGHT_THRESHOLD);
            }
            
            if (brightness < LIGHT_THRESHOLD) {
                showLightWarning(`Low light detected (${Math.round(brightness)}/255). Consider improving lighting for better eye health.`);
            } else {
                hideLightWarning();
            }
        }
    }, 2000); 
}

function calculateBrightness(imageData) {
    const data = imageData.data;
    let totalBrightness = 0;
    
    for (let i = 0; i < data.length; i += 4) {
        const r = data[i];
        const g = data[i + 1];
        const b = data[i + 2];
        
        const brightness = 0.299 * r + 0.587 * g + 0.114 * b;
        totalBrightness += brightness;
    }
    
    return totalBrightness / (data.length / 4);
}

const WARNING_STORAGE_KEY = 'vfa_active_warnings';

function ensureToastContainer() {
    let c = document.getElementById('toast-container');
    if (!c) {
        c = document.createElement('div');
        c.id = 'toast-container';
        document.body.appendChild(c);
    }
    return c;
}

function getActiveWarnings() {
    try {
        return JSON.parse(localStorage.getItem(WARNING_STORAGE_KEY) || '{}');
    } catch {
        return {};
    }
}

function saveActiveWarnings(map) {
    try { localStorage.setItem(WARNING_STORAGE_KEY, JSON.stringify(map)); } catch {}
}

function renderWarningToast(id, message, type = 'warning') {
    const container = ensureToastContainer();
    let toast = container.querySelector(`[data-warning-id="${id}"]`);
    if (!toast) {
        toast = document.createElement('div');
        toast.className = `toast ${type}`;
        toast.setAttribute('data-warning-id', id);
        const body = document.createElement('div');
        body.className = 'toast-body';
        const close = document.createElement('button');
        close.className = 'toast-close';
        close.setAttribute('aria-label', 'Close');
        close.textContent = '×';
        close.addEventListener('click', () => hideWarning(id));
        toast.appendChild(body);
        toast.appendChild(close);
        container.appendChild(toast);
    }
    const body = toast.querySelector('.toast-body');
    if (body) body.textContent = message;
}

function showWarning(warningId, message, type = 'warning') {
    
    const legacy = document.getElementById(warningId);
    if (legacy && legacy.classList.contains('warning')) {
        legacy.remove();
    }
    
    renderWarningToast(warningId, message, type);
    
    const map = getActiveWarnings();
    map[warningId] = { message, type, ts: Date.now() };
    saveActiveWarnings(map);
}

function hideWarning(warningId) {
    
    const container = ensureToastContainer();
    const el = container.querySelector(`[data-warning-id="${warningId}"]`);
    if (el && el.parentElement) el.parentElement.removeChild(el);
    
    const legacy = document.getElementById(warningId);
    if (legacy && legacy.classList.contains('warning')) {
        legacy.remove();
    }
    
    const map = getActiveWarnings();
    if (warningId in map) { delete map[warningId]; saveActiveWarnings(map); }
}

function showLightWarning(message) {
    showWarning('light-warning', message, 'light-warning');
}

function hideLightWarning() {
    hideWarning('light-warning');
}

async function initFaceDetection() {
    
    try {
        if (window.blazeface && window.tf) {
            console.log('Loading BlazeFace model...');
            if (distanceLevelEl) distanceLevelEl.textContent = 'Loading...';
            blazeModel = await blazeface.load();
            console.log('✓ BlazeFace loaded');
            if (distanceLevelEl) distanceLevelEl.textContent = 'Ready';
            return;
        }
    } catch (e) {
        console.warn('BlazeFace failed:', e.message);
    }
    
    console.warn('No face detection available');
    if (distanceLevelEl) distanceLevelEl.textContent = 'No model';
}

function startDistanceDetection(video) {
    distanceCheckInterval = setInterval(async () => {
        if (video.readyState !== video.HAVE_ENOUGH_DATA) return;

        const customBoxes = [];
        const fdBoxes = [];

        const widths = [];

        if (blazeModel) {
            try {
                const preds = await blazeModel.estimateFaces(video, false);
                if (preds && preds.length > 0) {
                    for (const p of preds) {
                        const [x1, y1] = p.topLeft;
                        const [x2, y2] = p.bottomRight;
                        const w = x2 - x1;
                        widths.push(w);
                        fdBoxes.push([x1, y1, x2, y2]);
                    }
                }
            } catch (e) {  }
        }

        if (widths.length === 0 && faceDetector && typeof faceDetector.detect === 'function') {
            try {
                const faces = await faceDetector.detect(video);
                if (faces && faces.length > 0) {
                    for (const face of faces) {
                        const bb = face.boundingBox;
                        widths.push(bb.width);
                        fdBoxes.push([bb.x, bb.y, bb.x + bb.width, bb.y + bb.height]);
                    }
                }
            } catch (e) {  }
        }

        if (widths.length > 0) {
            const fusedWidth = Math.max(...widths);
            
            if (lastFaceWidthEMA == null) {
                lastFaceWidthEMA = fusedWidth;
            } else {
                lastFaceWidthEMA = EMA_ALPHA * fusedWidth + (1 - EMA_ALPHA) * lastFaceWidthEMA;
            }
            widthHistory.push(lastFaceWidthEMA);
            if (widthHistory.length > MAX_WIDTH_HISTORY) widthHistory.shift();
            const avgWidth = widthHistory.reduce((a, b) => a + b, 0) / widthHistory.length;

            setFaceIndicator(true);
            checkFaceDistance(avgWidth, video.videoWidth);
            if (vizWrapper && vizWrapper.style.display !== 'none') {
                drawDetections(customBoxes, fdBoxes);
            } else if (vizCtx) {
                clearViz();
            }
        } else {
            
            setFaceIndicator(false);
            distanceWarningActive = false;
            distanceSafeReadings = 0;
            hideWarning('distance-warning');
            lastFaceWidthEMA = null;
            widthHistory = [];
            if (vizCtx) clearViz();
        }
    }, 300); 
}

async function checkDistance(video) {
    try {
        if (faceDetector) {
            
            const faces = await faceDetector.detect(video);
            if (faces.length > 0) {
                const face = faces[0];
                const faceWidth = face.boundingBox.width;
                checkFaceDistance(faceWidth, video.videoWidth);
                setFaceIndicator(true);
            } else {
                
                setFaceIndicator(false);
                distanceWarningActive = false;
                distanceSafeReadings = 0;
                hideWarning('distance-warning');
            }
        } else {
            
            await checkDistanceWithCanvas(video);
        }
    } catch (error) {
        console.warn('Distance detection error:', error);
    }
}

async function checkDistanceWithCanvas(video) {
    
    context.drawImage(video, 0, 0, canvas.width, canvas.height);

    const imageData = context.getImageData(0, 0, canvas.width, canvas.height);
    const faceRegions = detectFaceRegions(imageData);
    
    if (faceRegions.length > 0) {
        const largestFace = faceRegions.reduce((max, face) => face.width > max.width ? face : max);
        checkFaceDistance(largestFace.width, canvas.width);
        setFaceIndicator(true);
    } else {
        
        setFaceIndicator(false);
        distanceWarningActive = false;
        distanceSafeReadings = 0;
        hideWarning('distance-warning');
    }
}

function detectFaceRegions(imageData) {
    
    const data = imageData.data;
    const width = imageData.width;
    const height = imageData.height;
    const skinPixels = [];

    for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
            const i = (y * width + x) * 4;
            const r = data[i];
            const g = data[i + 1];
            const b = data[i + 2];
            
            if (isSkinColor(r, g, b)) {
                skinPixels.push({ x, y });
            }
        }
    }

    if (skinPixels.length > 100) {
        const minX = Math.min(...skinPixels.map(p => p.x));
        const maxX = Math.max(...skinPixels.map(p => p.x));
        const minY = Math.min(...skinPixels.map(p => p.y));
        const maxY = Math.max(...skinPixels.map(p => p.y));
        
        const width = maxX - minX;
        const height = maxY - minY;

        if (width > 20 && height > 20 && height / width > 0.8 && height / width < 2) {
            return [{ x: minX, y: minY, width, height }];
        }
    }
    
    return [];
}

function isSkinColor(r, g, b) {
    
    return r > 95 && g > 40 && b > 20 && 
           Math.max(r, g, b) - Math.min(r, g, b) > 15 &&
           Math.abs(r - g) > 15 && r > g && r > b;
}

function checkFaceDistance(faceWidth, videoWidth) {

    const vw = videoWidth || 640;
    const faceWidthPercent = faceWidth / vw;

    console.log(`Face: ${Math.round(faceWidth)}px / ${vw}px = ${(faceWidthPercent * 100).toFixed(1)}%`);

    const estimatedDistance = Math.max(5, Math.round((CALIBRATION_FACE_WIDTH_PERCENT / faceWidthPercent) * CALIBRATION_DISTANCE_CM));

    if (distanceLevelEl) {
        distanceLevelEl.textContent = `≈${estimatedDistance} cm`;
    }
    if (metricDistance) {
        metricDistance.classList.toggle('warn', estimatedDistance < WARNING_DISTANCE_CM);
    }

    if (estimatedDistance < WARNING_DISTANCE_CM) {
        
        distanceWarningActive = true;
        distanceSafeReadings = 0;
        showWarning(
            'distance-warning',
            `You're too close to the screen (≈${estimatedDistance} cm). Move back to at least ${WARNING_DISTANCE_CM} cm for better eye health.`,
            'distance-warning'
        );
    } else {
        
        if (distanceWarningActive) {
            distanceSafeReadings += 1;
            if (distanceSafeReadings >= SAFE_CLEAR_COUNT) {
                distanceWarningActive = false;
                hideWarning('distance-warning');
            }
        } else {
            
            hideWarning('distance-warning');
        }
    }
}

function stopLightDetection() {
    if (lightCheckInterval) {
        clearInterval(lightCheckInterval);
    }
    if (distanceCheckInterval) {
        clearInterval(distanceCheckInterval);
    }
    if (videoStream) {
        videoStream.getTracks().forEach(track => track.stop());
    }
}

updateDisplay();

if (pauseBtn) {
    pauseBtn.addEventListener('click', () => {
        if (isRunning) {
            pauseTimer();
        } else {
            resumeTimer();
        }
    });
}
if (resetBtn) {
    resetBtn.addEventListener('click', resetTimer);
}

updateVizVisibility(false);

applySlide();

window.addEventListener('load', () => {
    
    document.querySelectorAll('.warning').forEach(el => el.remove());
    
    const map = getActiveWarnings();
    for (const [id, info] of Object.entries(map)) {
        if (!info) continue;
        renderWarningToast(id, info.message, info.type);
    }
    initCamera();
});

window.addEventListener('beforeunload', stopLightDetection);