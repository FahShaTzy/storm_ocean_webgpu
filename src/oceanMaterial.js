import * as THREE from 'three/webgpu';
import {
  Fn,
  float,
  vec2,
  vec3,
  vec4,
  uniform,
  positionLocal,
  varyingProperty,
  cameraPosition,
  sin,
  cos,
  abs,
  floor,
  fract,
  min,
  max,
  clamp,
  mix,
  smoothstep,
  pow,
  exp,
  sqrt,
  length,
  dot,
  cross,
  normalize,
  reflect,
  texture,
} from 'three/tsl';
import { STORM_WAVES } from './oceanSpectrum.js';
import { WAKE_WORLD_SIZE } from './wakeSystem.js';

// Ocean radial mesh density presets
const MESH_PRESETS = {
  low:    { radial: 96,  angular: 128 },
  medium: { radial: 140, angular: 192 },
  high:   { radial: 190, angular: 264 },
  ultra:  { radial: 250, angular: 340 },
};

/**
 * Adaptive camera-following concentric radial ocean geometry.
 * High vertex density around the boat/camera transitions smoothly out to 2800m.
 */
export function createOceanGeometry(presetName = 'high') {
  const cfg = MESH_PRESETS[presetName] || MESH_PRESETS.high;
  const radialSegs = cfg.radial;
  const angularSegs = cfg.angular;
  const maxRadius = 2800.0;
  const power = 2.35;

  // Vertex 0 is the exact center (0, 0, 0)
  const vertexCount = 1 + radialSegs * angularSegs;
  const positions = new Float32Array(vertexCount * 3);

  positions[0] = 0;
  positions[1] = 0;
  positions[2] = 0;

  let vIdx = 3;
  for (let r = 1; r <= radialSegs; r++) {
    const t = r / radialSegs;
    const rad = maxRadius * Math.pow(t, power);
    // Keep very innermost ring tight for crisp boat displacement
    const radius = r === 1 ? Math.min(rad, 1.8) : rad;
    const phaseTwist = (r % 2) * (Math.PI / angularSegs);

    for (let a = 0; a < angularSegs; a++) {
      const ang = (a / angularSegs) * Math.PI * 2 + phaseTwist;
      positions[vIdx++] = Math.cos(ang) * radius;
      positions[vIdx++] = 0;
      positions[vIdx++] = Math.sin(ang) * radius;
    }
  }

  const triCount = angularSegs + (radialSegs - 1) * angularSegs * 2;
  const indices = vertexCount > 65535 ? new Uint32Array(triCount * 3) : new Uint16Array(triCount * 3);
  let iIdx = 0;

  // Inner fan
  for (let a = 0; a < angularSegs; a++) {
    const next = (a + 1) % angularSegs;
    indices[iIdx++] = 0;
    indices[iIdx++] = 1 + next;
    indices[iIdx++] = 1 + a;
  }

  // Concentric quad rings
  for (let r = 1; r < radialSegs; r++) {
    const ring0 = 1 + (r - 1) * angularSegs;
    const ring1 = 1 + r * angularSegs;
    for (let a = 0; a < angularSegs; a++) {
      const next = (a + 1) % angularSegs;
      const a0 = ring0 + a;
      const a1 = ring0 + next;
      const b0 = ring1 + a;
      const b1 = ring1 + next;

      indices[iIdx++] = a0;
      indices[iIdx++] = a1;
      indices[iIdx++] = b0;

      indices[iIdx++] = a1;
      indices[iIdx++] = b1;
      indices[iIdx++] = b0;
    }
  }

  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geom.setIndex(new THREE.BufferAttribute(indices, 1));
  // Large bounding sphere prevents accidental frustum culling during Gerstner displacement
  geom.boundingSphere = new THREE.Sphere(new THREE.Vector3(0, 0, 0), maxRadius + 80);
  return geom;
}

// ============================================================================
// Pure-TSL Hash, WGSL-Safe Math & Analytic Gradient Value Noise
// (In WGSL/WebGPU, pow(0.0, y) and smoothstep(high, low, x) with high > low
//  are undefined/NaN! Always route through safePow and invSmooth.)
// ============================================================================
const safePow = (base, expNode) => pow(max(base, float(0.00002)), expNode);
const invSmooth = (high, low, x) => float(1.0).sub(smoothstep(low, high, x));

const hash21 = Fn(([p]) => {
  const q = fract(p.mul(vec2(127.1, 311.7)));
  const d = dot(q, q.add(34.23));
  return fract(q.x.add(d).mul(q.y.add(d)));
});

const valueNoise2D = Fn(([p]) => {
  const i = floor(p);
  const f = fract(p);
  const u = f.mul(f).mul(float(3.0).sub(f.mul(2.0)));

  const a = hash21(i);
  const b = hash21(i.add(vec2(1.0, 0.0)));
  const c = hash21(i.add(vec2(0.0, 1.0)));
  const d = hash21(i.add(vec2(1.0, 1.0)));

  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
});

/**
 * Single-pass 2D Hermite value noise returning vec3(value, dVal/dx, dVal/dy).
 * Used for fast analytic capillary micro-normal gradients on the water surface.
 */
const valueNoiseGrad2D = Fn(([p]) => {
  const i = floor(p);
  const f = fract(p);
  // Cubic Hermite weight & derivative
  const u = f.mul(f).mul(float(3.0).sub(f.mul(2.0)));
  const du = float(6.0).mul(f).mul(float(1.0).sub(f));

  const a = hash21(i);
  const b = hash21(i.add(vec2(1.0, 0.0)));
  const c = hash21(i.add(vec2(0.0, 1.0)));
  const d = hash21(i.add(vec2(1.0, 1.0)));

  const k0 = a;
  const k1 = b.sub(a);
  const k2 = c.sub(a);
  const k3 = a.sub(b).sub(c).add(d);

  const val = k0.add(k1.mul(u.x)).add(k2.mul(u.y)).add(k3.mul(u.x).mul(u.y));
  const gx = du.x.mul(k1.add(k3.mul(u.y)));
  const gy = du.y.mul(k2.add(k3.mul(u.x)));

  return vec3(val, gx, gy);
});

/**
 * Smooth cellular/frothy bubble pattern for realistic ocean crest & wake foam.
 */
const evalFoamNoise = Fn(([p, t]) => {
  const n1 = valueNoise2D(p.mul(0.32).add(vec2(t.mul(0.05), t.mul(-0.04))));
  const n2 = valueNoise2D(p.mul(0.85).add(vec2(t.mul(-0.09), t.mul(0.07))));
  const n3 = valueNoise2D(p.mul(2.15).add(vec2(t.mul(0.14), t.mul(0.11))));
  // Cellular ridge inversion creates lacy web-like bubble threads
  const web1 = float(1.0).sub(abs(n2.mul(2.0).sub(1.0)));
  const web2 = float(1.0).sub(abs(n3.mul(2.0).sub(1.0)));
  return clamp(n1.mul(0.45).add(web1.mul(web1).mul(0.42)).add(web2.mul(0.28)), 0.0, 1.0);
});

// ============================================================================
// Shared Procedural Storm Sky & Cloud Radiance (Sky Dome + Ocean Reflection)
// ============================================================================
export function evalStormSkyTSL(rayDir, uniforms) {
  const d = normalize(rayDir);
  const yPos = max(d.y, float(0.0));
  const elev = clamp(d.y, 0.0, 1.0);

  // Moody North-Atlantic storm base gradient (linear HDR)
  const horizonCol = vec3(0.105, 0.145, 0.188);
  const midSkyCol  = vec3(0.052, 0.082, 0.118);
  const zenithCol  = vec3(0.022, 0.036, 0.058);

  const baseSky = mix(
    horizonCol,
    mix(midSkyCol, zenithCol, smoothstep(0.12, 0.72, elev)),
    smoothstep(0.0, 0.28, elev)
  );

  // Planar cloud projection with curved sky dome perspective
  const cloudScale = float(1.0).div(yPos.add(0.11));
  const uvBase = d.xz.mul(cloudScale);
  const t = uniforms.uTime;

  const p1 = uvBase.mul(1.55).add(vec2(t.mul(0.018), t.mul(-0.011)));
  const c1 = valueNoise2D(p1);
  const p2 = uvBase.mul(3.70).add(vec2(c1.mul(1.15).add(t.mul(0.032)), c1.mul(-0.85).sub(t.mul(0.021))));
  const c2 = valueNoise2D(p2);
  const p3 = uvBase.mul(8.40).add(vec2(c2.mul(0.65).sub(t.mul(0.045)), t.mul(-0.028)));
  const c3 = valueNoise2D(p3);

  const density = clamp(c1.mul(0.50).add(c2.mul(0.33)).add(c3.mul(0.19)), 0.0, 1.0);
  const cloudMask = smoothstep(0.006, 0.16, yPos);

  // Dark heavy storm underbellies + silver overcast breaks
  const darkCloud = vec3(0.010, 0.016, 0.026);
  const midCloud  = vec3(0.072, 0.105, 0.140);
  const silverBreak = vec3(0.52, 0.63, 0.75);

  const cloudBase = mix(
    mix(silverBreak, midCloud, smoothstep(0.24, 0.52, density)),
    darkCloud,
    smoothstep(0.48, 0.80, density)
  );

  // Overcast moon/sky break behind storm deck (gives directional ocean glitter)
  const moonDir = normalize(uniforms.uSkyLightDir);
  const moonCos = max(dot(d, moonDir), 0.0);
  const breakWindow = invSmooth(0.66, 0.24, density);
  const silverGlow = safePow(moonCos, float(5.5)).mul(0.55).add(safePow(moonCos, float(26.0)).mul(1.55));
  const cloudCol = cloudBase.add(vec3(0.52, 0.64, 0.78).mul(silverGlow.mul(breakWindow.mul(0.78).add(0.22))));

  // Subtle horizon storm mist brightening band so water melts into sky
  const mistBand = exp(yPos.negate().mul(9.5)).mul(0.24);

  // Dynamic Lightning Flash illuminating the storm cloud ceiling (controlled so clouds stay dramatic)
  const boltDir = normalize(uniforms.uLightningPos.add(vec3(0.0, 85.0, 0.0)).sub(cameraPosition));
  const boltCos = max(dot(d, boltDir), 0.0);
  const cloudFlash = safePow(boltCos, float(2.4)).mul(0.58).add(safePow(boltCos, float(10.0)).mul(1.15)).add(0.10);
  const flashGain = uniforms.uLightningIntensity.mul(cloudFlash).mul(float(1.0).sub(density.mul(0.45))).mul(0.68);

  return mix(baseSky, cloudCol, cloudMask.mul(0.94))
    .add(vec3(0.13, 0.18, 0.23).mul(mistBand))
    .add(vec3(0.62, 0.78, 1.00).mul(flashGain));
}

// ============================================================================
// GGX Microfacet Specular Helper (Normalized for crisp wet water glitter)
// ============================================================================
const evalGGX = Fn(([N, V, L, alpha]) => {
  const NdotL = max(dot(N, L), 0.0);
  const NdotV = max(dot(N, V), 0.001);
  const H = normalize(L.add(V).add(vec3(0.0, 0.0001, 0.0)));
  const NdotH = max(dot(N, H), 0.0);

  const a2 = alpha.mul(alpha);
  const denom = NdotH.mul(NdotH).mul(a2.sub(1.0)).add(1.0);
  const D = a2.div(max(float(Math.PI).mul(denom).mul(denom), float(0.0001)));

  // Fast Smith visibility approximation
  const k = alpha.mul(0.5);
  const gv = NdotV.div(NdotV.mul(float(1.0).sub(k)).add(k));
  const gl = NdotL.div(NdotL.mul(float(1.0).sub(k)).add(k));
  return D.mul(gv).mul(gl).mul(NdotL);
});

// ============================================================================
// Shared Ocean Uniform Bundle
// ============================================================================
export function createOceanUniforms(wakeTexture) {
  return {
    uTime: uniform(0),
    uWaveScale: uniform(1.0),
    uGridCenterXZ: uniform(new THREE.Vector2(0, 0)),
    uMicroOctaves: uniform(4.0),
    uFoamQuality: uniform(2.0), // 0=low, 1=medium, 2=ultra cellular
    uDynamicLightsScale: uniform(1.0),
    uFogDensity: uniform(0.00145),
    uSkyLightDir: uniform(new THREE.Vector3(0.38, 0.34, -0.86).normalize()),

    // Tugboat state
    uBoatPos: uniform(new THREE.Vector3(0, 0, 0)),
    uBoatForward: uniform(new THREE.Vector3(0, 0, -1)),
    uBoatSpeed: uniform(0),

    // Forward Searchlight
    uSpotPos: uniform(new THREE.Vector3(0, 6, 0)),
    uSpotDir: uniform(new THREE.Vector3(0, -0.18, -0.98).normalize()),
    uSpotCos: uniform(Math.cos(THREE.MathUtils.degToRad(26))),
    uSpotRange: uniform(98.0),
    uSpotIntensity: uniform(1.0),

    // Twin Red Stern Navigation Lights
    uSternLightL: uniform(new THREE.Vector3(-2, 3, 6)),
    uSternLightR: uniform(new THREE.Vector3(2, 3, 6)),

    // Lighthouse sweeping golden beam
    uLighthousePos: uniform(new THREE.Vector3(-190, 34, -270)),
    uLighthouseDir: uniform(new THREE.Vector3(0.7, -0.1, 0.7).normalize()),

    // Up to 4 nearest marine waypoint buoys (xyz = world pos, w = strength)
    uBuoyPos0: uniform(new THREE.Vector3(0, -100, 0)),
    uBuoyCol0: uniform(new THREE.Vector3(0.12, 1.0, 0.48)),
    uBuoyPos1: uniform(new THREE.Vector3(0, -100, 0)),
    uBuoyCol1: uniform(new THREE.Vector3(0.15, 0.86, 1.0)),
    uBuoyPos2: uniform(new THREE.Vector3(0, -100, 0)),
    uBuoyCol2: uniform(new THREE.Vector3(0.12, 1.0, 0.48)),
    uBuoyPos3: uniform(new THREE.Vector3(0, -100, 0)),
    uBuoyCol3: uniform(new THREE.Vector3(0.15, 0.86, 1.0)),

    // 4 nearest rock columns for shoreline surf foam (xy = xz, z = radius)
    uRock0: uniform(new THREE.Vector3(9999, 9999, 1)),
    uRock1: uniform(new THREE.Vector3(9999, 9999, 1)),
    uRock2: uniform(new THREE.Vector3(9999, 9999, 1)),
    uRock3: uniform(new THREE.Vector3(9999, 9999, 1)),

    // Lightning state
    uLightningPos: uniform(new THREE.Vector3(0, 0, -240)),
    uLightningIntensity: uniform(0.0),

    // Wake DataTexture reference
    uWakeTex: wakeTexture,
  };
}

// ============================================================================
// Ocean TSL NodeMaterial Builder
// ============================================================================
export function createOceanMaterial(uniforms) {
  const mat = new THREE.MeshBasicNodeMaterial();
  mat.side = THREE.FrontSide;
  mat.depthWrite = true;

  // Explicit vertex -> fragment varyings (12-wave Gerstner runs strictly in vertex stage!)
  const vWorldPos = varyingProperty('vec3', 'vOceanWorldPos');
  const vMacroNormal = varyingProperty('vec3', 'vOceanMacroNormal');
  const vJacobian = varyingProperty('float', 'vOceanJacobian');
  const vWaveHeight = varyingProperty('float', 'vOceanWaveHeight');
  const vDistToCam = varyingProperty('float', 'vOceanDistToCam');

  // ------------------------------------------------------------------
  // VERTEX STAGE: 12-Wave Directional Storm Gerstner + Hull Wake Bump
  // ------------------------------------------------------------------
  const oceanVertexNode = Fn(() => {
    const baseXZ = positionLocal.xz.add(uniforms.uGridCenterXZ);
    const distCam = length(baseXZ.sub(cameraPosition.xz));
    const t = uniforms.uTime;

    // Exact match to CPU evalSwellEnvelope()
    const swellEnv = float(0.84).add(
      sin(baseXZ.x.mul(0.009).add(baseXZ.y.mul(0.011)).sub(t.mul(0.28))).mul(0.22)
    );
    const ampMul = uniforms.uWaveScale.mul(swellEnv);

    const dispX = float(0.0).toVar();
    const dispY = float(0.0).toVar();
    const dispZ = float(0.0).toVar();

    const dxdx = float(1.0).toVar();
    const dxdz = float(0.0).toVar();
    const dydx = float(0.0).toVar();
    const dydz = float(0.0).toVar();
    const dzdz = float(1.0).toVar();

    // Unroll all 12 Gerstner storm waves with Nyquist distance attenuation
    for (let i = 0; i < STORM_WAVES.length; i++) {
      const w = STORM_WAVES[i];
      const atten = invSmooth(float(w.wavelength * 26.0), float(w.wavelength * 4.5), distCam);
      const a = float(w.amplitude).mul(ampMul).mul(atten);
      const qa = a.mul(w.q);
      const ka = a.mul(w.k);
      const qka = ka.mul(w.q);

      const dir = vec2(w.dx, w.dz);
      const theta = dot(dir, baseXZ).mul(w.k).sub(t.mul(w.omega)).add(w.phase);
      const c = cos(theta);
      const s = sin(theta);

      dispX.addAssign(c.mul(qa).mul(w.dx));
      dispZ.addAssign(c.mul(qa).mul(w.dz));
      dispY.addAssign(s.mul(a));

      dxdx.subAssign(s.mul(qka).mul(w.dx * w.dx));
      dxdz.subAssign(s.mul(qka).mul(w.dx * w.dz));
      dzdz.subAssign(s.mul(qka).mul(w.dz * w.dz));

      dydx.addAssign(c.mul(ka).mul(w.dx));
      dydz.addAssign(c.mul(ka).mul(w.dz));
    }

    // Dynamic local hull depression & bow piling wave crest
    const relBoat = baseXZ.sub(uniforms.uBoatPos.xz);
    const fwdXZ = normalize(uniforms.uBoatForward.xz);
    const rightXZ = vec2(fwdXZ.y.negate(), fwdXZ.x);
    const along = dot(relBoat, fwdXZ);
    const across = dot(relBoat, rightXZ);
    const speedFactor = clamp(uniforms.uBoatSpeed.div(8.0), 0.15, 1.3);

    // Subtle bow ridge wave ahead of hull
    const bowDistSq = along.sub(6.2).mul(along.sub(6.2)).div(18.0)
      .add(across.mul(across).div(22.0));
    const bowWave = exp(bowDistSq.negate()).mul(0.42).mul(speedFactor);

    // Subtle trough right under hull centerline
    const hullDistSq = along.mul(along).div(42.0).add(across.mul(across).div(9.0));
    const hullDepress = exp(hullDistSq.negate()).mul(-0.34);

    dispY.addAssign(bowWave.add(hullDepress));

    // Exact analytic tangent / bitangent -> upward normal
    const T = vec3(dxdx, dydx, dxdz);
    const B = vec3(dxdz, dydz, dzdz);
    const Nraw = cross(B, T);
    const N = normalize(mix(Nraw, vec3(0.0, 1.0, 0.0), float(0.02)));
    const jac = dxdx.mul(dzdz).sub(dxdz.mul(dxdz));

    const localOut = vec3(
      positionLocal.x.add(dispX),
      dispY,
      positionLocal.z.add(dispZ)
    );
    const worldOut = vec3(
      baseXZ.x.add(dispX),
      dispY,
      baseXZ.y.add(dispZ)
    );

    vWorldPos.assign(worldOut);
    vMacroNormal.assign(N);
    vJacobian.assign(jac);
    vWaveHeight.assign(dispY);
    vDistToCam.assign(distCam);

    return localOut;
  });

  mat.positionNode = oceanVertexNode();

  // ------------------------------------------------------------------
  // FRAGMENT STAGE: Micro-Normals, SSS, Dynamic Lights, Foam & Fog
  // ------------------------------------------------------------------
  const oceanFragmentNode = Fn(() => {
    const wp = vWorldPos;
    const dist = vDistToCam;
    const t = uniforms.uTime;
    const V = normalize(cameraPosition.sub(wp));

    // Sample persistent toroidal boat wake (fade smoothly before 145m so 320m wrap never repeats)
    const wakeUV = fract(wp.xz.div(WAKE_WORLD_SIZE));
    const wakeRaw = texture(uniforms.uWakeTex, wakeUV);
    const wakeRangeMask = invSmooth(float(145.0), float(92.0), length(wp.xz.sub(uniforms.uBoatPos.xz)));
    const wakeProp = wakeRaw.r.mul(wakeRangeMask);   // R: propeller & hull foam
    const wakeKelvin = wakeRaw.g.mul(wakeRangeMask); // G: angled bow Kelvin arms
    const wakeDamp = wakeRaw.b.mul(wakeRangeMask);   // B: surfactant ripple damping

    // --------------------------------------------------------------
    // 1. Single-Pass Analytic Gradient Capillary Micro-Normals (5 Octaves)
    // --------------------------------------------------------------
    const aaDist = invSmooth(float(250.0), float(6.0), dist);
    const microDamp = float(1.0).sub(wakeDamp.mul(0.45));
    const microGrad = vec2(0.0, 0.0).toVar();

    const octaves = [
      { scale: 0.45,  amp: 0.24, vx: -0.52, vz: -0.34 },
      { scale: 1.05,  amp: 0.19, vx: -0.78, vz:  0.42 },
      { scale: 2.35,  amp: 0.14, vx:  0.65, vz: -0.88 },
      { scale: 5.40,  amp: 0.10, vx: -1.15, vz: -0.72 },
      { scale: 11.80, amp: 0.07, vx:  0.94, vz:  1.12 },
    ];

    for (let i = 0; i < octaves.length; i++) {
      const o = octaves[i];
      const gate = clamp(uniforms.uMicroOctaves.sub(float(i)), 0.0, 1.0);
      const octDist = invSmooth(float(240.0 / (i * 0.72 + 1.0)), float(4.0), dist);
      const p = wp.xz.mul(o.scale).add(vec2(t.mul(o.vx), t.mul(o.vz)));
      const ng = valueNoiseGrad2D(p);
      microGrad.addAssign(ng.yz.mul(o.amp).mul(gate).mul(octDist));
    }

    microGrad.mulAssign(aaDist.mul(microDamp).mul(1.05));

    const N = normalize(
      vec3(
        vMacroNormal.x.sub(microGrad.x),
        max(vMacroNormal.y, float(0.22)),
        vMacroNormal.z.sub(microGrad.y)
      )
    );

    const NdotV = max(dot(N, V), 0.001);
    const R = reflect(V.negate(), N);
    const Rsky = normalize(vec3(R.x, max(R.y, float(0.015)), R.z));

    // --------------------------------------------------------------
    // 2. Water Body Color & Subsurface Scattering (SSS)
    // --------------------------------------------------------------
    const waveScaleNorm = max(uniforms.uWaveScale, float(0.45));
    const crestFactor = smoothstep(float(-1.4), float(3.4), vWaveHeight.div(waveScaleNorm));
    const steepness = float(1.0).sub(clamp(N.y, 0.0, 1.0));
    const skyLightDir = normalize(uniforms.uSkyLightDir);
    const sssView = safePow(clamp(dot(V, skyLightDir.negate()).mul(0.5).add(0.5), 0.0, 1.0), float(2.5));

    // Deep dark North-Atlantic storm palette (linear HDR)
    const troughCol = vec3(0.006, 0.015, 0.024);
    const bodyCol   = vec3(0.014, 0.042, 0.062);
    const sssCol    = vec3(0.055, 0.165, 0.195);

    const waterBody = mix(troughCol, bodyCol, crestFactor.mul(0.75).add(steepness.mul(0.35))).toVar();
    const sssAmt = crestFactor.mul(float(0.35).add(sssView.mul(0.65))).mul(float(0.32).add(steepness.mul(0.9)));
    waterBody.addAssign(sssCol.mul(sssAmt));

    // --------------------------------------------------------------
    // 3. Fresnel Sky Reflection & Dual-Lobe GGX Cloud-Break Glitter
    // --------------------------------------------------------------
    const skyRefl = evalStormSkyTSL(Rsky, uniforms);
    const fresnelRaw = float(0.03).add(float(0.97).mul(safePow(clamp(float(1.0).sub(NdotV), 0.0, 1.0), float(5.0))));
    const fresnel = clamp(fresnelRaw.mul(mix(float(1.0), float(0.80), smoothstep(float(40.0), float(500.0), dist))), 0.03, 0.98);

    // Dual-lobe crisp wet glitter from storm sky breaks
    const glitMicro = evalGGX(N, V, skyLightDir, float(0.036)).mul(1.15);
    const glitMacro = evalGGX(N, V, skyLightDir, float(0.20)).mul(0.34);
    const skyGlitter = vec3(0.76, 0.88, 1.00).mul(glitMicro.add(glitMacro));

    // Extra omnidirectional micro-facet sparkle in steep near waves
    const microSparkle = safePow(max(dot(Rsky, skyLightDir), 0.0), float(38.0)).mul(aaDist).mul(1.20);

    const color = mix(waterBody, skyRefl, fresnel).add(skyGlitter).add(vec3(0.78, 0.88, 1.0).mul(microSparkle)).toVar();

    // --------------------------------------------------------------
    // 4. Dynamic Multi-Light Ocean Reflections & Searchlight SSS
    // --------------------------------------------------------------
    const dynScale = uniforms.uDynamicLightsScale;
    const dynAccum = vec3(0.0, 0.0, 0.0).toVar();

    // 4a. Tugboat Forward Warm-Amber Searchlight (cone SSS + glittering GGX beam)
    const toFragSpot = wp.sub(uniforms.uSpotPos);
    const spotDist = max(length(toFragSpot), float(0.1));
    const spotRay = toFragSpot.div(spotDist);
    const spotCos = dot(spotRay, normalize(uniforms.uSpotDir));
    const spotCone = smoothstep(uniforms.uSpotCos.sub(0.085), uniforms.uSpotCos.add(0.12), spotCos);
    const spotAtten = safePow(clamp(float(1.0).sub(spotDist.div(uniforms.uSpotRange)), 0.0, 1.0), float(1.75));
    const spotPower = spotCone.mul(spotAtten).mul(uniforms.uSpotIntensity);

    const Lspot = spotRay.negate();
    const spotDiffuse = max(dot(N, Lspot), 0.0).mul(0.65).add(0.22);
    const spotSpecSharp = evalGGX(N, V, Lspot, float(0.055)).mul(2.45);
    const spotSpecBroad = evalGGX(N, V, Lspot, float(0.24)).mul(0.95);
    const spotSSS = safePow(max(dot(V, spotRay), 0.0), float(2.2)).mul(crestFactor.mul(0.8).add(0.25)).mul(0.95);
    const spotColor = vec3(1.0, 0.64, 0.24);
    dynAccum.addAssign(spotColor.mul(spotPower.mul(spotDiffuse.add(spotSpecSharp).add(spotSpecBroad).add(spotSSS))));

    // 4b. Twin Red Stern Navigation Lights (crimson wet sheen behind hull)
    const evalPointWaterLight = (lightPos, lightCol, radius, specBoost) => {
      const toL = lightPos.sub(wp);
      const dL = max(length(toL), float(0.5));
      const L = toL.div(dL);
      const att = float(1.0).div(float(1.0).add(dL.mul(dL).div(radius * radius)));
      const diff = max(dot(N, L), 0.0).mul(0.32).add(0.06);
      const spec = evalGGX(N, V, L, float(0.068)).mul(specBoost);
      const broad = evalGGX(N, V, L, float(0.26)).mul(specBoost * 0.28);
      return lightCol.mul(att.mul(diff.add(spec).add(broad)));
    };

    dynAccum.addAssign(evalPointWaterLight(uniforms.uSternLightL, vec3(1.0, 0.14, 0.08), 11.0, 1.35));
    dynAccum.addAssign(evalPointWaterLight(uniforms.uSternLightR, vec3(1.0, 0.14, 0.08), 11.0, 1.35));

    // 4c. Lighthouse Sweeping Golden Trail
    const toLH = uniforms.uLighthousePos.sub(wp);
    const lhDist = max(length(toLH), float(1.0));
    const lhL = toLH.div(lhDist);
    const lhSweepCos = max(dot(lhL.negate(), normalize(uniforms.uLighthouseDir)), 0.0);
    const lhBeam = safePow(lhSweepCos, float(8.0)).mul(0.95).add(0.22);
    const lhAtt = float(1.0).div(float(1.0).add(lhDist.mul(lhDist).div(220.0 * 220.0)));
    const lhSpec = evalGGX(N, V, lhL, float(0.055)).mul(2.4).add(evalGGX(N, V, lhL, float(0.22)).mul(0.6));
    dynAccum.addAssign(vec3(1.0, 0.78, 0.36).mul(lhAtt.mul(lhBeam).mul(lhSpec.add(0.06))));

    // 4d. Nearest 4 Marine Waypoint Buoys (emerald & cyan water glows)
    dynAccum.addAssign(evalPointWaterLight(uniforms.uBuoyPos0, uniforms.uBuoyCol0, 14.0, 1.8));
    dynAccum.addAssign(evalPointWaterLight(uniforms.uBuoyPos1, uniforms.uBuoyCol1, 14.0, 1.8));
    dynAccum.addAssign(evalPointWaterLight(uniforms.uBuoyPos2, uniforms.uBuoyCol2, 14.0, 1.8));
    dynAccum.addAssign(evalPointWaterLight(uniforms.uBuoyPos3, uniforms.uBuoyCol3, 14.0, 1.8));

    // 4e. Blinding Forked Lightning Specular Streak across ocean facets
    const toBolt = uniforms.uLightningPos.add(vec3(0.0, 48.0, 0.0)).sub(wp);
    const boltDist = max(length(toBolt), float(1.0));
    const boltL = toBolt.div(boltDist);
    const boltAtt = float(1.0).div(float(1.0).add(boltDist.mul(boltDist).div(280.0 * 280.0)));
    const boltSpec = evalGGX(N, V, boltL, float(0.048)).mul(3.4).add(evalGGX(N, V, boltL, float(0.22)).mul(0.9));
    const boltDiff = max(dot(N, boltL), 0.0).mul(0.32).add(0.10);
    dynAccum.addAssign(
      vec3(0.76, 0.89, 1.15).mul(uniforms.uLightningIntensity.mul(boltAtt.mul(0.65).add(0.35)).mul(boltSpec.add(boltDiff)))
    );

    color.addAssign(dynAccum.mul(dynScale));

    // --------------------------------------------------------------
    // 5. Cellular Breaking Crest Foam, Shoreline Surf & Boat Wake
    // --------------------------------------------------------------
    const foamNoiseA = evalFoamNoise(wp.xz.mul(0.62), t);
    const foamDetailGate = smoothstep(float(0.0), float(1.5), uniforms.uFoamQuality);
    const foamNoiseB = evalFoamNoise(wp.xz.mul(1.85).add(vec2(17.3, -9.1)), t.mul(1.25));
    const foamTex = mix(foamNoiseA, foamNoiseA.mul(0.55).add(foamNoiseB.mul(0.62)), foamDetailGate);

    // Jacobian compression + high crest factor breaking whitecaps
    const crestBreak = invSmooth(float(0.78), float(0.30), vJacobian)
      .mul(smoothstep(float(0.24), float(0.90), crestFactor));
    const whitecapMask = clamp(crestBreak.mul(foamTex.mul(1.55).add(0.18)), 0.0, 1.0);
    const whitecap = smoothstep(float(0.22), float(0.76), whitecapMask).mul(mix(float(0.45), float(1.0), smoothstep(float(0.0), float(2.0), uniforms.uFoamQuality)));

    // Wind-streaked spume trails on upper slopes
    const spume = smoothstep(float(0.46), float(0.95), crestFactor)
      .mul(smoothstep(float(0.54), float(0.88), foamTex))
      .mul(0.32);

    // Shoreline surf rings around closest 4 rock columns
    const dR0 = length(wp.xz.sub(uniforms.uRock0.xy)).sub(uniforms.uRock0.z);
    const dR1 = length(wp.xz.sub(uniforms.uRock1.xy)).sub(uniforms.uRock1.z);
    const dR2 = length(wp.xz.sub(uniforms.uRock2.xy)).sub(uniforms.uRock2.z);
    const dR3 = length(wp.xz.sub(uniforms.uRock3.xy)).sub(uniforms.uRock3.z);
    const dRockMin = min(min(dR0, dR1), min(dR2, dR3));
    const rockPulse = sin(dRockMin.mul(0.45).sub(t.mul(2.1))).mul(0.25).add(0.75);
    const shoreSurf = invSmooth(float(22.0), float(1.5), dRockMin)
      .mul(rockPulse)
      .mul(foamTex.mul(1.35).add(0.25));

    // Boat Kelvin V-wake & persistent curved propeller wash (lacy frothy breakup)
    const wakeStrength = clamp(wakeProp.mul(0.95).add(wakeKelvin.mul(0.88)), 0.0, 1.15);
    const wakeFoam = smoothstep(float(0.18), float(0.88), wakeStrength.mul(foamTex.mul(1.15).add(0.14))).mul(0.72);

    const totalFoam = clamp(whitecap.add(spume).add(shoreSurf.mul(0.85)).add(wakeFoam), 0.0, 1.0);

    // Physically illuminated foam albedo (catches storm sky, golden searchlight, red stern, lightning!)
    const foamAmbient = vec3(0.19, 0.25, 0.31)
      .add(vec3(0.58, 0.72, 0.90).mul(uniforms.uLightningIntensity.mul(0.72)));
    const foamSpot = vec3(1.0, 0.65, 0.26).mul(spotPower.mul(dynScale).mul(1.35));
    const dSternL = max(length(uniforms.uSternLightL.sub(wp)), float(0.8));
    const dSternR = max(length(uniforms.uSternLightR.sub(wp)), float(0.8));
    const sternFoamAtt = float(1.0).div(float(1.0).add(min(dSternL, dSternR).mul(0.16).mul(min(dSternL, dSternR).mul(0.16))));
    const foamRed = vec3(1.0, 0.12, 0.06).mul(sternFoamAtt.mul(dynScale).mul(0.45));

    const foamCol = foamAmbient.add(foamSpot).add(foamRed);
    color.assign(mix(color, foamCol, totalFoam.mul(0.74)));

    // --------------------------------------------------------------
    // 6. Seamless Atmospheric Storm Mist matching Sky Dome Horizon
    // --------------------------------------------------------------
    const fogAmt = float(1.0).sub(exp(safePow(dist.mul(uniforms.uFogDensity), float(1.38)).negate()));
    const horizDir = normalize(vec3(wp.x.sub(cameraPosition.x), float(0.045), wp.z.sub(cameraPosition.z)));
    const fogCol = evalStormSkyTSL(horizDir, uniforms);

    const finalRgb = mix(color, fogCol, clamp(fogAmt, 0.0, 1.0));
    return vec4(finalRgb, 1.0);
  });

  mat.colorNode = oceanFragmentNode();
  return mat;
}
