// Pure Web Audio API Procedural Storm Ocean & Tugboat Sound Engine

export class StormAudioEngine {
  constructor() {
    this.ctx = null;
    this.enabled = false;
    this.master = null;
    this.noiseBuffer = null;

    this.surfFilter = null;
    this.surfGain = null;
    this.rainFilter = null;
    this.rainGain = null;
    this.engineOsc = null;
    this.engineSub = null;
    this.engineGain = null;
  }

  init() {
    if (this.ctx) return;
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) return;

    this.ctx = new AudioCtx();
    this.master = this.ctx.createGain();
    this.master.gain.value = 0.0;
    this.master.connect(this.ctx.destination);

    // 4-second looping pink/brown storm noise buffer
    const sr = this.ctx.sampleRate;
    const len = sr * 4;
    this.noiseBuffer = this.ctx.createBuffer(1, len, sr);
    const data = this.noiseBuffer.getChannelData(0);
    let b0 = 0, b1 = 0, b2 = 0;
    for (let i = 0; i < len; i++) {
      const w = Math.random() * 2 - 1;
      b0 = 0.997 * b0 + w * 0.029;
      b1 = 0.985 * b1 + w * 0.032;
      b2 = 0.950 * b2 + w * 0.048;
      data[i] = (b0 + b1 + b2 + w * 0.14) * 0.6;
    }

    // 1. Deep Ocean Surf & Breaking Wave Roar
    const surfSrc = this.ctx.createBufferSource();
    surfSrc.buffer = this.noiseBuffer;
    surfSrc.loop = true;
    this.surfFilter = this.ctx.createBiquadFilter();
    this.surfFilter.type = 'lowpass';
    this.surfFilter.frequency.value = 280;
    this.surfGain = this.ctx.createGain();
    this.surfGain.gain.value = 0.52;
    surfSrc.connect(this.surfFilter);
    this.surfFilter.connect(this.surfGain);
    this.surfGain.connect(this.master);
    surfSrc.start();

    // 2. High Storm Rain & Wind Layer
    const rainSrc = this.ctx.createBufferSource();
    rainSrc.buffer = this.noiseBuffer;
    rainSrc.loop = true;
    this.rainFilter = this.ctx.createBiquadFilter();
    this.rainFilter.type = 'bandpass';
    this.rainFilter.frequency.value = 1600;
    this.rainFilter.Q.value = 0.55;
    this.rainGain = this.ctx.createGain();
    this.rainGain.gain.value = 0.28;
    rainSrc.connect(this.rainFilter);
    this.rainFilter.connect(this.rainGain);
    this.rainGain.connect(this.master);
    rainSrc.start();

    // 3. Low Chugging Tugboat Diesel Engine Rumble
    this.engineOsc = this.ctx.createOscillator();
    this.engineOsc.type = 'sawtooth';
    this.engineOsc.frequency.value = 46;

    this.engineSub = this.ctx.createOscillator();
    this.engineSub.type = 'sine';
    this.engineSub.frequency.value = 32;

    const engFilter = this.ctx.createBiquadFilter();
    engFilter.type = 'lowpass';
    engFilter.frequency.value = 115;

    this.engineGain = this.ctx.createGain();
    this.engineGain.gain.value = 0.14;

    this.engineOsc.connect(engFilter);
    this.engineSub.connect(engFilter);
    engFilter.connect(this.engineGain);
    this.engineGain.connect(this.master);
    this.engineOsc.start();
    this.engineSub.start();
  }

  toggle() {
    if (!this.ctx) this.init();
    if (!this.ctx) return false;
    if (this.ctx.state === 'suspended') {
      this.ctx.resume();
    }
    this.enabled = !this.enabled;
    const now = this.ctx.currentTime;
    this.master.gain.cancelScheduledValues(now);
    this.master.gain.setTargetAtTime(this.enabled ? 0.48 : 0.0, now, 0.18);
    return this.enabled;
  }

  update(time, speed, throttle, waveScale, slamIntensity) {
    if (!this.ctx || !this.enabled) return;
    const now = this.ctx.currentTime;
    const spdNorm = Math.min(1.2, Math.abs(speed) / 9.0);
    const swell = 0.85 + 0.22 * Math.sin(time * 0.45);

    this.surfFilter.frequency.setTargetAtTime(220 + waveScale * 120 * swell + slamIntensity * 340, now, 0.14);
    this.surfGain.gain.setTargetAtTime(0.42 + waveScale * 0.12 + slamIntensity * 0.26, now, 0.12);

    this.rainFilter.frequency.setTargetAtTime(1450 + spdNorm * 450, now, 0.15);

    const chug = 1.0 + 0.04 * Math.sin(time * (14.0 + Math.abs(throttle) * 18.0));
    this.engineOsc.frequency.setTargetAtTime((38 + spdNorm * 32) * chug, now, 0.09);
    this.engineSub.frequency.setTargetAtTime(26 + spdNorm * 18, now, 0.09);
    this.engineGain.gain.setTargetAtTime(0.10 + Math.abs(throttle) * 0.12, now, 0.1);
  }

  triggerThunder(delaySec = 0.35, power = 1.0) {
    if (!this.ctx || !this.enabled || !this.noiseBuffer) return;
    const start = this.ctx.currentTime + delaySec;

    const src = this.ctx.createBufferSource();
    src.buffer = this.noiseBuffer;
    src.loop = true;

    const filter = this.ctx.createBiquadFilter();
    filter.type = 'lowpass';
    filter.frequency.setValueAtTime(920, start);
    filter.frequency.exponentialRampToValueAtTime(88, start + 3.8);

    const gain = this.ctx.createGain();
    gain.gain.setValueAtTime(0.001, start);
    gain.gain.linearRampToValueAtTime(0.75 * power, start + 0.09);
    gain.gain.exponentialRampToValueAtTime(0.28 * power, start + 0.8);
    gain.gain.exponentialRampToValueAtTime(0.001, start + 4.2);

    src.connect(filter);
    filter.connect(gain);
    gain.connect(this.master);
    src.start(start);
    src.stop(start + 4.4);
  }

  playFoghorn() {
    if (!this.ctx || !this.enabled) return;
    const now = this.ctx.currentTime;
    const f1 = this.ctx.createOscillator();
    const f2 = this.ctx.createOscillator();
    f1.type = 'sawtooth';
    f2.type = 'triangle';
    f1.frequency.setValueAtTime(82.4, now); // E2 deep ship horn
    f2.frequency.setValueAtTime(123.5, now); // B2 fifth harmony

    const lp = this.ctx.createBiquadFilter();
    lp.type = 'lowpass';
    lp.frequency.setValueAtTime(340, now);

    const g = this.ctx.createGain();
    g.gain.setValueAtTime(0.001, now);
    g.gain.linearRampToValueAtTime(0.32, now + 0.16);
    g.gain.setValueAtTime(0.28, now + 1.15);
    g.gain.exponentialRampToValueAtTime(0.001, now + 1.85);

    f1.connect(lp);
    f2.connect(lp);
    lp.connect(g);
    g.connect(this.master);
    f1.start(now);
    f2.start(now);
    f1.stop(now + 1.9);
    f2.stop(now + 1.9);
  }

  playWaypointChime() {
    if (!this.ctx || !this.enabled) return;
    const now = this.ctx.currentTime;
    const osc = this.ctx.createOscillator();
    const g = this.ctx.createGain();
    osc.type = 'sine';
    osc.frequency.setValueAtTime(660, now);
    osc.frequency.exponentialRampToValueAtTime(990, now + 0.14);
    g.gain.setValueAtTime(0.001, now);
    g.gain.linearRampToValueAtTime(0.16, now + 0.02);
    g.gain.exponentialRampToValueAtTime(0.001, now + 0.45);
    osc.connect(g);
    g.connect(this.master);
    osc.start(now);
    osc.stop(now + 0.48);
  }
}
