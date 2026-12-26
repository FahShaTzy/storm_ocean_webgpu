// Graphics Settings Presets, LocalStorage Persistence & Live UI Binding

const STORAGE_KEY = 'storm_ocean_webgpu_settings_v1';

export const PRESETS = {
  low: {
    renderScale: 0.75,
    oceanMesh: 'low',
    microOctaves: 2.0,
    foamQuality: 'low',
    dynamicLights: true,
    dynamicLightsIntensity: 0.75,
    volumetric: false,
    particles: 'low',
    postProcessing: false,
    bloomStrength: 0.22,
    exposure: 1.08,
    waveScale: 1.0,
    lightningFreq: 'normal',
  },
  medium: {
    renderScale: 0.90,
    oceanMesh: 'medium',
    microOctaves: 3.0,
    foamQuality: 'medium',
    dynamicLights: true,
    dynamicLightsIntensity: 0.90,
    volumetric: true,
    particles: 'medium',
    postProcessing: true,
    bloomStrength: 0.34,
    exposure: 1.08,
    waveScale: 1.0,
    lightningFreq: 'normal',
  },
  high: {
    renderScale: 1.0,
    oceanMesh: 'high',
    microOctaves: 4.0,
    foamQuality: 'ultra',
    dynamicLights: true,
    dynamicLightsIntensity: 1.0,
    volumetric: true,
    particles: 'high',
    postProcessing: true,
    bloomStrength: 0.42,
    exposure: 1.08,
    waveScale: 1.0,
    lightningFreq: 'normal',
  },
  ultra: {
    renderScale: 1.25,
    oceanMesh: 'ultra',
    microOctaves: 5.0,
    foamQuality: 'ultra',
    dynamicLights: true,
    dynamicLightsIntensity: 1.18,
    volumetric: true,
    particles: 'ultra',
    postProcessing: true,
    bloomStrength: 0.50,
    exposure: 1.10,
    waveScale: 1.05,
    lightningFreq: 'normal',
  },
};

const LABELS = {
  oceanMesh: { low: 'Low', medium: 'Medium', high: 'High', ultra: 'Ultra' },
  foamQuality: { low: 'Rendah', medium: 'Sedang', ultra: 'Ultra Cellular' },
  particles: { off: 'Mati', low: 'Rendah', medium: 'Sedang', high: 'Tinggi', ultra: 'Ultra' },
  lightningFreq: { off: 'Mati', rare: 'Jarang', normal: 'Normal', extreme: 'Badai Ekstrem' },
};

export function loadSettings() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return { ...PRESETS.high };
    const parsed = JSON.parse(raw);
    return { ...PRESETS.high, ...parsed };
  } catch {
    return { ...PRESETS.high };
  }
}

export function saveSettings(settings) {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(settings));
  } catch {
    // ignore storage errors
  }
}

export function detectPreset(settings) {
  for (const [name, p] of Object.entries(PRESETS)) {
    const match = Object.keys(p).every((k) => {
      const a = settings[k];
      const b = p[k];
      if (typeof a === 'number' && typeof b === 'number') {
        return Math.abs(a - b) < 0.001;
      }
      return a === b;
    });
    if (match) return name;
  }
  return 'custom';
}

export class SettingsManager {
  constructor(onChange, onStrikeNow) {
    this.settings = loadSettings();
    this.onChange = onChange;
    this.onStrikeNow = onStrikeNow;

    this.drawer = document.getElementById('settings-drawer');
    this.customChip = document.getElementById('custom-chip');
    this.presetButtons = [...document.querySelectorAll('.preset-btn')];

    this.refs = {
      renderScale: document.getElementById('ctrl-renderScale'),
      oceanMesh: document.getElementById('ctrl-oceanMesh'),
      microOctaves: document.getElementById('ctrl-microOctaves'),
      foamQuality: document.getElementById('ctrl-foamQuality'),
      dynamicLights: document.getElementById('ctrl-dynamicLights'),
      dynamicLightsIntensity: document.getElementById('ctrl-dynamicLightsIntensity'),
      volumetric: document.getElementById('ctrl-volumetric'),
      particles: document.getElementById('ctrl-particles'),
      postProcessing: document.getElementById('ctrl-postProcessing'),
      bloomStrength: document.getElementById('ctrl-bloomStrength'),
      exposure: document.getElementById('ctrl-exposure'),
      waveScale: document.getElementById('ctrl-waveScale'),
      lightningFreq: document.getElementById('ctrl-lightningFreq'),
    };

    this.valRefs = {
      renderScale: document.getElementById('val-renderScale'),
      oceanMesh: document.getElementById('val-oceanMesh'),
      microOctaves: document.getElementById('val-microOctaves'),
      foamQuality: document.getElementById('val-foamQuality'),
      dynamicLightsIntensity: document.getElementById('val-dynamicLightsIntensity'),
      particles: document.getElementById('val-particles'),
      bloomStrength: document.getElementById('val-bloomStrength'),
      exposure: document.getElementById('val-exposure'),
      waveScale: document.getElementById('val-waveScale'),
      lightningFreq: document.getElementById('val-lightningFreq'),
    };

    this._bindEvents();
    this.syncUI();
  }

  _bindEvents() {
    this.presetButtons.forEach((btn) => {
      btn.addEventListener('click', () => {
        const presetName = btn.dataset.preset;
        if (PRESETS[presetName]) {
          this.applyPreset(presetName);
        }
      });
    });

    const bindRange = (key) => {
      this.refs[key].addEventListener('input', () => {
        this.settings[key] = parseFloat(this.refs[key].value);
        this._commit(key);
      });
    };

    const bindSelect = (key) => {
      this.refs[key].addEventListener('change', () => {
        this.settings[key] = this.refs[key].value;
        this._commit(key);
      });
    };

    const bindToggle = (key) => {
      this.refs[key].addEventListener('change', () => {
        this.settings[key] = this.refs[key].checked;
        this._commit(key);
      });
    };

    bindRange('renderScale');
    bindSelect('oceanMesh');
    bindRange('microOctaves');
    bindSelect('foamQuality');
    bindToggle('dynamicLights');
    bindRange('dynamicLightsIntensity');
    bindToggle('volumetric');
    bindSelect('particles');
    bindToggle('postProcessing');
    bindRange('bloomStrength');
    bindRange('exposure');
    bindRange('waveScale');
    bindSelect('lightningFreq');

    document.getElementById('btn-strike-now').addEventListener('click', () => {
      if (this.onStrikeNow) this.onStrikeNow();
    });

    document.getElementById('btn-reset-settings').addEventListener('click', () => {
      this.applyPreset('high');
    });

    document.getElementById('btn-close-settings').addEventListener('click', () => {
      this.setOpen(false);
    });
  }

  _commit(changedKey) {
    saveSettings(this.settings);
    this.syncUI();
    if (this.onChange) this.onChange(this.settings, changedKey);
  }

  applyPreset(name) {
    const p = PRESETS[name];
    if (!p) return;
    this.settings = { ...p };
    this._commit('preset');
  }

  syncUI() {
    const s = this.settings;
    this.refs.renderScale.value = s.renderScale;
    this.refs.oceanMesh.value = s.oceanMesh;
    this.refs.microOctaves.value = s.microOctaves;
    this.refs.foamQuality.value = s.foamQuality;
    this.refs.dynamicLights.checked = s.dynamicLights;
    this.refs.dynamicLightsIntensity.value = s.dynamicLightsIntensity;
    this.refs.volumetric.checked = s.volumetric;
    this.refs.particles.value = s.particles;
    this.refs.postProcessing.checked = s.postProcessing;
    this.refs.bloomStrength.value = s.bloomStrength;
    this.refs.exposure.value = s.exposure;
    this.refs.waveScale.value = s.waveScale;
    this.refs.lightningFreq.value = s.lightningFreq;

    this.valRefs.renderScale.textContent = `${s.renderScale.toFixed(2)}x`;
    this.valRefs.oceanMesh.textContent = LABELS.oceanMesh[s.oceanMesh] || s.oceanMesh;
    this.valRefs.microOctaves.textContent = `${s.microOctaves.toFixed(1)}`;
    this.valRefs.foamQuality.textContent = LABELS.foamQuality[s.foamQuality] || s.foamQuality;
    this.valRefs.dynamicLightsIntensity.textContent = `${s.dynamicLightsIntensity.toFixed(2)}x`;
    this.valRefs.particles.textContent = LABELS.particles[s.particles] || s.particles;
    this.valRefs.bloomStrength.textContent = `${s.bloomStrength.toFixed(2)}`;
    this.valRefs.exposure.textContent = `${s.exposure.toFixed(2)}`;
    this.valRefs.waveScale.textContent = `${s.waveScale.toFixed(2)}x`;
    this.valRefs.lightningFreq.textContent = LABELS.lightningFreq[s.lightningFreq] || s.lightningFreq;

    const activePreset = detectPreset(s);
    this.presetButtons.forEach((btn) => {
      btn.classList.toggle('active', btn.dataset.preset === activePreset);
    });
    this.customChip.classList.toggle('visible', activePreset === 'custom');
  }

  isOpen() {
    return this.drawer.classList.contains('open');
  }

  setOpen(open) {
    this.drawer.classList.toggle('open', open);
    const btn = document.getElementById('btn-settings');
    if (btn) btn.classList.toggle('active', open);
  }

  toggle() {
    this.setOpen(!this.isOpen());
  }
}
