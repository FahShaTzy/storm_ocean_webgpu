import * as THREE from 'three/webgpu';

export const WAKE_WORLD_SIZE = 320.0;
const TEX_SIZE = 256;

/**
 * Persistent Toroidal World-Space Boat Wake Field.
 * Any world (x, z) maps directly to toroidal UV fract(xz / 320.0), so turning
 * leaves authentic curved foam & Kelvin V-wake trails with zero grid-shift jitter.
 *
 * Channels (RGBA8):
 *   R: turbulent propeller wash & hull foam (~7.5s half-life)
 *   G: sharp bow Kelvin V-wave arms (~2.6s half-life)
 *   B: surfactant micro-ripple damping (~10s half-life)
 *   A: 255
 */
export class WakeSystem {
  constructor() {
    this.size = TEX_SIZE;
    this.worldSize = WAKE_WORLD_SIZE;
    this.invWorld = TEX_SIZE / WAKE_WORLD_SIZE;
    this.data = new Uint8Array(TEX_SIZE * TEX_SIZE * 4);
    // Keep float accumulator for silky smooth exponential decay without rounding stall
    this.accum = new Float32Array(TEX_SIZE * TEX_SIZE * 3);

    // Initialize opaque alpha
    for (let i = 3; i < this.data.length; i += 4) {
      this.data[i] = 255;
    }

    this.texture = new THREE.DataTexture(
      this.data,
      TEX_SIZE,
      TEX_SIZE,
      THREE.RGBAFormat,
      THREE.UnsignedByteType
    );
    this.texture.wrapS = THREE.RepeatWrapping;
    this.texture.wrapT = THREE.RepeatWrapping;
    this.texture.minFilter = THREE.LinearFilter;
    this.texture.magFilter = THREE.LinearFilter;
    this.texture.generateMipmaps = false;
    this.texture.needsUpdate = true;

    this.prevPos = null;
    this._decayTimer = 0;
  }

  _stampDisc(wx, wz, radiusM, addR, addG, addB) {
    const N = this.size;
    const radTex = radiusM * this.invWorld;
    const rCeil = Math.ceil(radTex);
    const invRadSq = 1.0 / Math.max(radTex * radTex, 0.001);

    const cx = wx * this.invWorld;
    const cz = wz * this.invWorld;
    const ix0 = Math.floor(cx);
    const iz0 = Math.floor(cz);

    for (let dz = -rCeil; dz <= rCeil; dz++) {
      const tz = (((iz0 + dz) % N) + N) % N;
      const dfz = (iz0 + dz) - cz;
      const dfzSq = dfz * dfz;
      const rowBase = tz * N;

      for (let dx = -rCeil; dx <= rCeil; dx++) {
        const dfx = (ix0 + dx) - cx;
        const dSq = dfx * dfx + dfzSq;
        if (dSq >= radTex * radTex) continue;

        const w = 1.0 - dSq * invRadSq;
        const falloff = w * w;
        const tx = (((ix0 + dx) % N) + N) % N;
        const idx3 = (rowBase + tx) * 3;

        if (addR > 0) {
          const nv = this.accum[idx3] + addR * falloff;
          this.accum[idx3] = nv > 1.0 ? 1.0 : nv;
        }
        if (addG > 0) {
          const nv = this.accum[idx3 + 1] + addG * falloff;
          this.accum[idx3 + 1] = nv > 1.0 ? 1.0 : nv;
        }
        if (addB > 0) {
          const nv = this.accum[idx3 + 2] + addB * falloff;
          this.accum[idx3 + 2] = nv > 1.0 ? 1.0 : nv;
        }
      }
    }
  }

  update(dt, boatState, foamQuality = 'ultra') {
    const safeDt = Math.min(Math.max(dt, 0.001), 0.1);
    const N3 = this.accum.length;

    // Exponential half-life decay (R ~7.5s, G ~2.6s, B ~10s)
    const decayR = Math.pow(0.5, safeDt / 7.5);
    const decayG = Math.pow(0.5, safeDt / 2.6);
    const decayB = Math.pow(0.5, safeDt / 10.0);

    // Light fade when low quality
    const extraFade = foamQuality === 'low' ? 0.94 : 1.0;
    const dR = decayR * extraFade;
    const dG = decayG * extraFade;
    const dB = decayB * extraFade;

    for (let i = 0; i < N3; i += 3) {
      this.accum[i] *= dR;
      this.accum[i + 1] *= dG;
      this.accum[i + 2] *= dB;
    }

    const bx = boatState.position.x;
    const bz = boatState.position.z;
    const fx = boatState.forward.x;
    const fz = boatState.forward.z;
    const rx = boatState.right.x;
    const rz = boatState.right.z;
    const speed = boatState.speed;
    const absThrottle = Math.abs(boatState.throttle || 0);
    const slam = boatState.bowSlamIntensity || 0;

    if (!this.prevPos) {
      this.prevPos = { x: bx, z: bz };
    }

    const moveDist = Math.hypot(bx - this.prevPos.x, bz - this.prevPos.z);
    const steps = Math.max(1, Math.min(8, Math.ceil(moveDist / 1.4)));
    const stepFactor = 1.0 / steps;
    const speedNorm = Math.min(1.35, speed / 9.0);
    const propPower = Math.max(absThrottle, speedNorm * 0.65);

    const sideSpread = foamQuality === 'low' ? 0.35 : 1.0;

    for (let s = 1; s <= steps; s++) {
      const t = s * stepFactor;
      const px = this.prevPos.x + (bx - this.prevPos.x) * t;
      const pz = this.prevPos.z + (bz - this.prevPos.z) * t;

      // Stern propeller wash (R & B)
      const sternX = px - fx * 6.8;
      const sternZ = pz - fz * 6.8;
      this._stampDisc(
        sternX,
        sternZ,
        3.4 + propPower * 2.1,
        (0.26 + propPower * 0.36) * safeDt * 18.0 * stepFactor,
        0.04 * safeDt * 14.0 * stepFactor,
        (0.32 + propPower * 0.42) * safeDt * 18.0 * stepFactor
      );

      // Broad turbulent center wash slightly further astern
      const washX = px - fx * 9.8;
      const washZ = pz - fz * 9.8;
      this._stampDisc(
        washX,
        washZ,
        4.8 + speedNorm * 2.6,
        (0.16 + speedNorm * 0.24) * safeDt * 15.0 * stepFactor,
        0.0,
        (0.24 + speedNorm * 0.28) * safeDt * 15.0 * stepFactor
      );

      // Kelvin V-wake arms angled ±22° back from bow along (-forward ± right)
      if (speedNorm > 0.08) {
        const bowX = px + fx * 5.6;
        const bowZ = pz + fz * 5.6;
        const armOffsets = foamQuality === 'ultra' ? [1.0, 2.15, 3.6] : [1.2, 2.6];

        for (let a = 0; a < armOffsets.length; a++) {
          const d = armOffsets[a];
          const along = d * 2.35;
          const out = d * 0.96 + 1.9; // ~22 deg Kelvin envelope widening from hull beam
          const fade = Math.max(0.28, 1.0 - a * 0.24) * sideSpread;

          // Starboard arm
          this._stampDisc(
            bowX - fx * along + rx * out,
            bowZ - fz * along + rz * out,
            2.1 + a * 0.55,
            0.22 * speedNorm * fade * safeDt * 18.0 * stepFactor,
            0.38 * speedNorm * fade * safeDt * 18.0 * stepFactor,
            0.08 * speedNorm * fade * safeDt * 14.0 * stepFactor
          );

          // Port arm
          this._stampDisc(
            bowX - fx * along - rx * out,
            bowZ - fz * along - rz * out,
            2.1 + a * 0.55,
            0.22 * speedNorm * fade * safeDt * 18.0 * stepFactor,
            0.38 * speedNorm * fade * safeDt * 18.0 * stepFactor,
            0.08 * speedNorm * fade * safeDt * 14.0 * stepFactor
          );
        }
      }
    }

    // Hull bow slam splash ring when slamming down into waves
    if (slam > 0.12) {
      const slamX = bx + fx * 4.5;
      const slamZ = bz + fz * 4.5;
      this._stampDisc(slamX, slamZ, 4.8 + slam * 3.8, slam * 0.42, slam * 0.48, slam * 0.24);
      this._stampDisc(bx + rx * 3.2, bz + rz * 3.2, 3.4, slam * 0.28, slam * 0.32, 0.12);
      this._stampDisc(bx - rx * 3.2, bz - rz * 3.2, 3.4, slam * 0.28, slam * 0.32, 0.12);
    }

    this.prevPos.x = bx;
    this.prevPos.z = bz;

    // Pack float accumulator into RGBA8 DataTexture
    const data = this.data;
    const accum = this.accum;
    const len = this.size * this.size;
    for (let i = 0; i < len; i++) {
      const i3 = i * 3;
      const i4 = i * 4;
      data[i4]     = Math.min(255, (accum[i3] * 255) | 0);
      data[i4 + 1] = Math.min(255, (accum[i3 + 1] * 255) | 0);
      data[i4 + 2] = Math.min(255, (accum[i3 + 2] * 255) | 0);
      // alpha stays 255
    }

    this.texture.needsUpdate = true;
  }

  dispose() {
    this.texture.dispose();
  }
}
