/**
 * MagicBrush - Instruction-Based Image Editing
 * Frontend Application Logic
 */

// ── Configuration ──
const API_BASE = window.location.origin;

// ── DOM Elements ──
const uploadZone = document.getElementById('upload-zone');
const fileInput = document.getElementById('file-input');
const instructionInput = document.getElementById('instruction-input');
const charCount = document.getElementById('char-count');
const generateBtn = document.getElementById('generate-btn');
const spinner = document.getElementById('spinner');
const progressBar = document.getElementById('progress-bar');
const resultZone = document.getElementById('result-zone');
const resultPlaceholder = document.getElementById('result-placeholder');
const resultMeta = document.getElementById('result-meta');
const downloadBtn = document.getElementById('download-btn');
const promptsGrid = document.getElementById('prompts-grid');

// Sliders
const stepsSlider = document.getElementById('steps-slider');
const textGuidanceSlider = document.getElementById('text-guidance-slider');
const imageGuidanceSlider = document.getElementById('image-guidance-slider');
const seedInput = document.getElementById('seed-input');

// Slider value displays
const stepsValue = document.getElementById('steps-value');
const textGuidanceValue = document.getElementById('text-guidance-value');
const imageGuidanceValue = document.getElementById('image-guidance-value');

// ── State ──
let sourceImage = null;
let sourceFileName = '';
let editedImageData = null;
let isProcessing = false;

// ── Initialize ──
function init() {
    setupUploadZone();
    setupInstructionInput();
    setupSliders();
    setupGenerateButton();
    setupQuickPrompts();
    setupDownloadButton();
    checkServerHealth();
}

// ── Upload Zone ──
function setupUploadZone() {
    // Click to upload
    uploadZone.addEventListener('click', () => fileInput.click());

    // Keyboard accessibility
    uploadZone.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' || e.key === ' ') {
            e.preventDefault();
            fileInput.click();
        }
    });

    // File selected
    fileInput.addEventListener('change', (e) => {
        if (e.target.files.length > 0) {
            handleFile(e.target.files[0]);
        }
    });

    // Drag & drop
    uploadZone.addEventListener('dragover', (e) => {
        e.preventDefault();
        uploadZone.classList.add('active');
    });

    uploadZone.addEventListener('dragleave', () => {
        uploadZone.classList.remove('active');
    });

    uploadZone.addEventListener('drop', (e) => {
        e.preventDefault();
        uploadZone.classList.remove('active');
        if (e.dataTransfer.files.length > 0) {
            handleFile(e.dataTransfer.files[0]);
        }
    });
}

function handleFile(file) {
    if (!file.type.startsWith('image/')) {
        showToast('Please upload an image file', 'error');
        return;
    }

    if (file.size > 20 * 1024 * 1024) {
        showToast('Image must be under 20MB', 'error');
        return;
    }

    sourceImage = file;
    sourceFileName = file.name;

    // Preview
    const reader = new FileReader();
    reader.onload = (e) => {
        uploadZone.innerHTML = `<img src="${e.target.result}" alt="Source image preview">`;
        uploadZone.classList.add('has-image');
        updateGenerateButton();
        showToast('Image loaded successfully', 'success');
    };
    reader.readAsDataURL(file);
}

// ── Instruction Input ──
function setupInstructionInput() {
    instructionInput.addEventListener('input', () => {
        const len = instructionInput.value.length;
        charCount.textContent = `${len}/500`;
        updateGenerateButton();
    });

    // Submit on Enter (not Shift+Enter)
    instructionInput.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            if (!generateBtn.disabled) {
                generateEdit();
            }
        }
    });
}

// ── Sliders ──
function setupSliders() {
    stepsSlider.addEventListener('input', () => {
        stepsValue.textContent = stepsSlider.value;
    });

    textGuidanceSlider.addEventListener('input', () => {
        textGuidanceValue.textContent = parseFloat(textGuidanceSlider.value).toFixed(1);
    });

    imageGuidanceSlider.addEventListener('input', () => {
        imageGuidanceValue.textContent = parseFloat(imageGuidanceSlider.value).toFixed(1);
    });
}

// ── Generate Button ──
function setupGenerateButton() {
    generateBtn.addEventListener('click', generateEdit);
}

function updateGenerateButton() {
    const hasImage = sourceImage !== null;
    const hasInstruction = instructionInput.value.trim().length > 0;
    generateBtn.disabled = !hasImage || !hasInstruction || isProcessing;
}

async function generateEdit() {
    if (isProcessing || !sourceImage || !instructionInput.value.trim()) return;

    isProcessing = true;
    updateGenerateButton();

    // UI updates
    const btnText = generateBtn.querySelector('.btn-text');
    btnText.textContent = 'Generating...';
    spinner.classList.add('active');
    progressBar.classList.add('active');

    // Clear previous result
    resultZone.innerHTML = '';
    resultZone.classList.add('empty');
    resultMeta.classList.remove('visible');
    downloadBtn.classList.remove('visible');

    // Build form data
    const formData = new FormData();
    formData.append('image', sourceImage);
    formData.append('instruction', instructionInput.value.trim());
    formData.append('steps', stepsSlider.value);
    formData.append('text_guidance', textGuidanceSlider.value);
    formData.append('image_guidance', imageGuidanceSlider.value);

    const seed = seedInput.value;
    if (seed) formData.append('seed', seed);

    try {
        const response = await fetch(`${API_BASE}/api/edit`, {
            method: 'POST',
            body: formData,
        });

        if (!response.ok) {
            const err = await response.json();
            throw new Error(err.error || 'Server error');
        }

        const data = await response.json();
        editedImageData = data.edited_image;

        // Display result
        resultZone.classList.remove('empty');
        resultZone.innerHTML = `<img src="${data.edited_image}" alt="Edited image result" style="animation: fadeInUp 0.5s ease-out">`;

        // Show metadata
        document.getElementById('meta-time').textContent = `${data.time_seconds}s`;
        document.getElementById('meta-instruction').textContent = 
            data.instruction.length > 50 ? data.instruction.slice(0, 50) + '...' : data.instruction;
        document.getElementById('meta-params').textContent = 
            `Steps: ${data.parameters.steps} | TG: ${data.parameters.text_guidance} | IG: ${data.parameters.image_guidance}`;
        resultMeta.classList.add('visible');

        // Show download button
        downloadBtn.classList.add('visible');

        showToast('Image edited successfully!', 'success');

    } catch (error) {
        console.error('Edit failed:', error);
        showToast(`Edit failed: ${error.message}`, 'error');

        // Restore placeholder
        resultZone.classList.add('empty');
        resultZone.innerHTML = `
            <div class="result-placeholder">
                <div class="icon">❌</div>
                <p>Generation failed. Please try again.</p>
            </div>
        `;
    } finally {
        isProcessing = false;
        btnText.textContent = 'Generate Edit';
        spinner.classList.remove('active');
        progressBar.classList.remove('active');
        updateGenerateButton();
    }
}

// ── Quick Prompts ──
function setupQuickPrompts() {
    promptsGrid.addEventListener('click', (e) => {
        const chip = e.target.closest('.prompt-chip');
        if (chip) {
            const prompt = chip.dataset.prompt;
            instructionInput.value = prompt;
            charCount.textContent = `${prompt.length}/500`;
            updateGenerateButton();
            instructionInput.focus();
            showToast('Prompt loaded!', 'info');
        }
    });
}

// ── Download ──
function setupDownloadButton() {
    downloadBtn.addEventListener('click', () => {
        if (!editedImageData) return;

        const link = document.createElement('a');
        link.href = editedImageData;
        const baseName = sourceFileName.replace(/\.[^.]+$/, '');
        link.download = `${baseName}_edited.png`;
        document.body.appendChild(link);
        link.click();
        document.body.removeChild(link);

        showToast('Image downloaded!', 'success');
    });
}

// ── Toast Notifications ──
function showToast(message, type = 'info') {
    const toast = document.getElementById('toast');
    const icon = document.getElementById('toast-icon');
    const msg = document.getElementById('toast-message');

    const icons = {
        success: '✅',
        error: '❌',
        info: 'ℹ️',
        warning: '⚠️',
    };

    toast.className = `toast ${type}`;
    icon.textContent = icons[type] || icons.info;
    msg.textContent = message;

    // Show
    requestAnimationFrame(() => {
        toast.classList.add('visible');
    });

    // Auto-hide
    setTimeout(() => {
        toast.classList.remove('visible');
    }, 4000);
}

// ── Server Health Check ──
async function checkServerHealth() {
    try {
        const response = await fetch(`${API_BASE}/api/health`);
        const data = await response.json();
        if (data.model_loaded) {
            showToast('Model ready!', 'success');
        } else {
            showToast('Model is loading...', 'info');
        }
    } catch {
        showToast('Server not connected. Run: python app/server.py', 'warning');
    }
}

// ── Boot ──
document.addEventListener('DOMContentLoaded', init);
