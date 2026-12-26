// Shared CPU <-> GPU 12-Wave Directional North-Atlantic Storm Gerstner Spectrum

const G = 9.81;

// Primary storm wind heads roughly from +X/+Z toward -X/-Z (azimuth ~ 215 deg)
const RAW_WAVES = [
  // 4 Primary North-Atlantic Storm Swells (coherent directional spread ~25°)
  { wavelength: 112.0, amplitude: 2.02, angleDeg: 212, steep: 0.056, phase: 0.42 },
  { wavelength: 82.0,  amplitude: 1.54, angleDeg: 224, steep: 0.054, phase: 1.91 },
  { wavelength: 61.0,  amplitude: 1.14, angleDeg: 201, steep: 0.050, phase: 3.17 },
  { wavelength: 46.0,  amplitude: 0.86, angleDeg: 233, steep: 0.048, phase: 0.88 },

  // 4 Cross-Swell & Medium Waves (wider directional spread ±55°)
  { wavelength: 31.0,  amplitude: 0.54, angleDeg: 174, steep: 0.042, phase: 2.55 },
  { wavelength: 22.0,  amplitude: 0.37, angleDeg: 266, steep: 0.040, phase: 4.72 },
  { wavelength: 15.5,  amplitude: 0.25, angleDeg: 156, steep: 0.036, phase: 1.14 },
  { wavelength: 11.2,  amplitude: 0.17, angleDeg: 282, steep: 0.032, phase: 5.31 },

  // 4 Brisk Chop Waves (crisp close-up 3D hull wave geometry)
  { wavelength: 7.8,   amplitude: 0.105, angleDeg: 206, steep: 0.028, phase: 3.84 },
  { wavelength: 5.4,   amplitude: 0.072, angleDeg: 248, steep: 0.024, phase: 0.53 },
  { wavelength: 3.9,   amplitude: 0.048, angleDeg: 185, steep: 0.020, phase: 2.19 },
  { wavelength: 2.8,   amplitude: 0.030, angleDeg: 260, steep: 0.018, phase: 4.06 },
];

// Build precomputed spectrum constants and normalize steepness so
// sum(Q_i * k_i * A_i) <= 0.48 at waveScale=1.0 (<= 0.744 even at waveScale=1.55)
const _rawSum = RAW_WAVES.reduce((acc, w) => acc + w.steep, 0);
const _steepNorm = _rawSum > 0.47 ? 0.47 / _rawSum : 1.0;

export const STORM_WAVES = RAW_WAVES.map((w) => {
  const k = (Math.PI * 2) / w.wavelength;
  const omega = Math.sqrt(G * k);
  const rad = (w.angleDeg * Math.PI) / 180;
  const dx = Math.cos(rad);
  const dz = Math.sin(rad);
  const targetQKA = w.steep * _steepNorm;
  const q = targetQKA / (k * w.amplitude);
  return {
    wavelength: w.wavelength,
    amplitude: w.amplitude,
    k,
    omega,
    dx,
    dz,
    q,
    qa: q * w.amplitude,
    ka: k * w.amplitude,
    qka: targetQKA,
    phase: w.phase,
  };
});

/**
 * Low-frequency swell group envelope (exact match with GPU TSL code).
 * Creates occasional dramatic heavy wave sets rolling across the sea.
 */
export function evalSwellEnvelope(x, z, time) {
  return 0.84 + 0.22 * Math.sin(x * 0.009 + z * 0.011 - time * 0.28);
}

// Forward Gerstner evaluation at resting horizontal coordinate (rx, rz)
function _evalGerstnerRaw(rx, rz, time, waveScale, out) {
  const env = evalSwellEnvelope(rx, rz, time);
  const ampMul = waveScale * env;

  let dispX = 0;
  let dispY = 0;
  let dispZ = 0;
  let velX = 0;
  let velY = 0;
  let velZ = 0;

  let dxdx = 1;
  let dxdz = 0;
  let dydx = 0;
  let dydz = 0;
  let dzdz = 1;

  for (let i = 0; i < STORM_WAVES.length; i++) {
    const w = STORM_WAVES[i];
    const theta = w.k * (w.dx * rx + w.dz * rz) - w.omega * time + w.phase;
    const c = Math.cos(theta);
    const s = Math.sin(theta);

    const a = w.amplitude * ampMul;
    const qa = w.q * a;
    const ka = w.k * a;
    const qka = w.q * ka;

    // Horizontal & vertical displacement
    dispX += w.dx * qa * c;
    dispZ += w.dz * qa * c;
    dispY += a * s;

    // Particle velocity (derivative w.r.t. time; dtheta/dt = -omega)
    velX += w.dx * qa * s * w.omega;
    velZ += w.dz * qa * s * w.omega;
    velY += -a * c * w.omega;

    // Tangent / bitangent partial derivatives
    dxdx -= w.dx * w.dx * qka * s;
    dxdz -= w.dx * w.dz * qka * s;
    dzdz -= w.dz * w.dz * qka * s;

    dydx += w.dx * ka * c;
    dydz += w.dz * ka * c;
  }

  out.dispX = dispX;
  out.dispY = dispY;
  out.dispZ = dispZ;
  out.velX = velX;
  out.velY = velY;
  out.velZ = velZ;
  out.dxdx = dxdx;
  out.dxdz = dxdz;
  out.dydx = dydx;
  out.dydz = dydz;
  out.dzdz = dzdz;
}

const _tmpEval = {
  dispX: 0, dispY: 0, dispZ: 0,
  velX: 0, velY: 0, velZ: 0,
  dxdx: 1, dxdz: 0, dydx: 0, dydz: 0, dzdz: 1,
};

/**
 * Sample ocean surface at exact world horizontal coordinate (worldX, worldZ)
 * using 2-iteration fixed-point Gerstner horizontal inversion so CPU boat
 * buoyancy matches GPU-displaced 3D wave crests closely.
 */
export function sampleOceanCPU(worldX, worldZ, time, waveScale = 1.0, out = null) {
  const res = out || {
    height: 0,
    normal: { x: 0, y: 1, z: 0 },
    velocity: { x: 0, y: 0, z: 0 },
    jacobian: 1,
    dispX: 0,
    dispZ: 0,
  };

  let sx = worldX;
  let sz = worldZ;

  // 2 fixed-point inversion passes
  _evalGerstnerRaw(sx, sz, time, waveScale, _tmpEval);
  sx = worldX - _tmpEval.dispX;
  sz = worldZ - _tmpEval.dispZ;

  _evalGerstnerRaw(sx, sz, time, waveScale, _tmpEval);
  sx = worldX - _tmpEval.dispX;
  sz = worldZ - _tmpEval.dispZ;

  _evalGerstnerRaw(sx, sz, time, waveScale, _tmpEval);

  // Tangent T = (dxdx, dydx, dxdz), Bitangent B = (dxdz, dydz, dzdz)
  // Normal N = normalize(B x T) so Y points upward (+Y)
  const tx = _tmpEval.dxdx;
  const ty = _tmpEval.dydx;
  const tz = _tmpEval.dxdz;
  const bx = _tmpEval.dxdz;
  const by = _tmpEval.dydz;
  const bz = _tmpEval.dzdz;

  let nx = by * tz - bz * ty;
  let ny = bz * tx - bx * tz;
  let nz = bx * ty - by * tx;
  const len = Math.hypot(nx, ny, nz) || 1;
  if (ny < 0) { nx = -nx; ny = -ny; nz = -nz; }

  const jacobian = tx * bz - tz * bx;

  res.height = _tmpEval.dispY;
  res.normal.x = nx / len;
  res.normal.y = ny / len;
  res.normal.z = nz / len;
  res.velocity.x = _tmpEval.velX;
  res.velocity.y = _tmpEval.velY;
  res.velocity.z = _tmpEval.velZ;
  res.jacobian = jacobian;
  res.dispX = _tmpEval.dispX;
  res.dispZ = _tmpEval.dispZ;

  return res;
}
