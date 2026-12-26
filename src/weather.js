import * as THREE from 'three/webgpu';
import {
  Fn,
  float,
  vec3,
  vec4,
  uniform,
  attribute,
  positionLocal,
  cameraPosition,
  uv,
  fract,
  length,
  dot,
  normalize,
  smoothstep,
  max,
  pow,
  clamp,
} from 'three/tsl';

const RAIN_MAX_COUNT = 4500;
const SPRAY_MAX_COUNT = 340;

const PARTICLE_LEVELS = {
  off:    { rain: 0,    spray: 0 },
  low:    { rain: 900,  spray: 80 },
  medium: { rain: 1900, spray: 160 },
  high:   { rain: 3200, spray: 250 },
  ultra:  { rain: 4500, spray: 340 },
};

const LIGHTNING_INTERVALS = {
  off:     Infinity,
  rare:    [18, 30],
  normal:  [8, 16],
  extreme: [3, 6.5],
};

/**
 * Storm Weather System:
 *  - Recursive forked jagged 3D lightning bolts with multi-pulse flash envelope
 *  - GPU-animated wind-slanted rain streaks (zero per-frame CPU updates!)
 *  - Dynamic bow sea-spray & diesel exhaust mist billboards
 */
export class StormWeather {
  constructor(scene, oceanUniforms, audioEngine) {
    this.scene = scene;
    this.oceanUniforms = oceanUniforms;
    this.audio = audioEngine;

    this.lightningFreq = 'normal';
    this.lightningTimer = 4.5; // First dramatic bolt arrives shortly after start
    this.lightningActive = false;
    this.lightningElapsed = 0;
    this.lightningDuration = 0.56;
    this.lightningPeak = 0;
    this.lightningPos = new THREE.Vector3(12, 0, -210);

    this._buildLightning();
    this._buildGPURain();
    this._buildSprayPool();
  }

  _buildLightning() {
    this.boltGroup = new THREE.Group();
    this.boltGroup.visible = false;
    this.scene.add(this.boltGroup);

    this.boltMat = new THREE.MeshBasicNodeMaterial({
      color: new THREE.Color('#eef7ff').multiplyScalar(11.5),
      transparent: true,
      opacity: 1.0,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    this.boltHaloMat = new THREE.MeshBasicNodeMaterial({
      color: new THREE.Color('#6dbdff').multiplyScalar(4.0),
      transparent: true,
      opacity: 0.45,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });

    // Flash directional illumination
    this.flashLight = new THREE.DirectionalLight(0xc8e4ff, 0);
    this.flashLight.position.set(20, 180, -220);
    this.scene.add(this.flashLight);
  }

  _subdivideBolt(start, end, jitter, depth, outSegments) {
    if (depth === 0) {
      outSegments.push([start, end]);
      return;
    }
    const mid = start.clone().add(end).multiplyScalar(0.5);
    mid.x += (Math.random() - 0.5) * jitter;
    mid.z += (Math.random() - 0.5) * jitter;
    mid.y += (Math.random() - 0.5) * jitter * 0.25;
    this._subdivideBolt(start, mid, jitter * 0.56, depth - 1, outSegments);
    this._subdivideBolt(mid, end, jitter * 0.56, depth - 1, outSegments);
  }

  _addBoltRibbon(p0, p1, radius, mat) {
    const dir = new THREE.Vector3().subVectors(p1, p0);
    const len = dir.length();
    if (len < 0.05) return;
    const geom = new THREE.CylinderGeometry(radius * 0.85, radius, len, 5, 1, true);
    const mesh = new THREE.Mesh(geom, mat);
    mesh.position.copy(p0).addScaledVector(dir, 0.5);
    mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir.normalize());
    this.boltGroup.add(mesh);
  }

  triggerLightning(boatPos, boatForward) {
    // Clear previous bolt meshes
    while (this.boltGroup.children.length > 0) {
      const ch = this.boltGroup.children.pop();
      ch.geometry.dispose();
    }

    // Strike 130m - 360m ahead of boat with lateral drama
    const dist = 130 + Math.random() * 230;
    const lateral = (Math.random() - 0.5) * 185;
    const rightX = -boatForward.z;
    const rightZ = boatForward.x;

    const gx = boatPos.x + boatForward.x * dist + rightX * lateral;
    const gz = boatPos.z + boatForward.z * dist + rightZ * lateral;
    this.lightningPos.set(gx, 0, gz);

    const skyTop = new THREE.Vector3(
      gx + (Math.random() - 0.5) * 70,
      260,
      gz + (Math.random() - 0.5) * 60
    );
    const hitBottom = new THREE.Vector3(gx, -1.5, gz);

    // Main jagged trunk
    const trunk = [];
    this._subdivideBolt(skyTop, hitBottom, 52, 4, trunk);
    for (const [a, b] of trunk) {
      this._addBoltRibbon(a, b, 1.35, this.boltMat);
      this._addBoltRibbon(a, b, 4.2, this.boltHaloMat);
    }

    // 4 forked side branches
    for (let f = 0; f < 4; f++) {
      const idx = Math.floor(trunk.length * (0.18 + Math.random() * 0.52));
      const rootPt = trunk[idx][0].clone();
      const tip = rootPt.clone().add(
        new THREE.Vector3(
          (Math.random() - 0.5) * 85,
          -(45 + Math.random() * 75),
          (Math.random() - 0.5) * 85
        )
      );
      const branch = [];
      this._subdivideBolt(rootPt, tip, 24, 3, branch);
      for (const [a, b] of branch) {
        this._addBoltRibbon(a, b, 0.55, this.boltMat);
        this._addBoltRibbon(a, b, 1.9, this.boltHaloMat);
      }
    }

    this.boltGroup.visible = true;
    this.lightningActive = true;
    this.lightningElapsed = 0;
    this.oceanUniforms.uLightningPos.value.copy(this.lightningPos);
    this.flashLight.position.set(gx, 220, gz);

    // Schedule delayed thunder crack scaled by strike distance
    if (this.audio) {
      const delaySec = Math.min(2.2, dist / 180.0);
      this.audio.triggerThunder(delaySec, 0.85 + Math.random() * 0.35);
    }

    this._scheduleNextLightning();
  }

  _scheduleNextLightning() {
    const range = LIGHTNING_INTERVALS[this.lightningFreq];
    if (!Array.isArray(range)) {
      this.lightningTimer = Infinity;
      return;
    }
    this.lightningTimer = range[0] + Math.random() * (range[1] - range[0]);
  }

  _buildGPURain() {
    const baseGeom = new THREE.PlaneGeometry(0.042, 2.15);
    const seedArr = new Float32Array(RAIN_MAX_COUNT * 4);
    for (let i = 0; i < RAIN_MAX_COUNT; i++) {
      seedArr[i * 4 + 0] = Math.random(); // x phase
      seedArr[i * 4 + 1] = Math.random(); // y phase
      seedArr[i * 4 + 2] = Math.random(); // z phase
      seedArr[i * 4 + 3] = 0.75 + Math.random() * 0.55; // speed multiplier
    }
    baseGeom.setAttribute('aRainSeed', new THREE.InstancedBufferAttribute(seedArr, 4));

    this.uRainTime = uniform(0);
    this.uRainCamPos = uniform(new THREE.Vector3());

    const rainMat = new THREE.MeshBasicNodeMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      side: THREE.DoubleSide,
    });

    const boxW = float(72.0);
    const boxH = float(46.0);

    // 100% GPU modular 3D wrapping rain streaks centered on camera
    rainMat.positionNode = Fn(() => {
      const seed = attribute('aRainSeed', 'vec4');
      const t = this.uRainTime.mul(seed.w);

      // Slanted heavy storm fall vector
      const fallY = fract(seed.y.sub(t.mul(0.86))).mul(boxH).sub(boxH.mul(0.35));
      const driftX = fract(seed.x.add(t.mul(0.14))).mul(boxW).sub(boxW.mul(0.5));
      const driftZ = fract(seed.z.add(t.mul(0.09))).mul(boxW).sub(boxW.mul(0.5));

      const dropCenter = this.uRainCamPos.add(vec3(driftX, fallY, driftZ));

      // Slant quad along wind vector
      const local = positionLocal;
      const slanted = vec3(
        local.x.sub(local.y.mul(0.16)),
        local.y,
        local.z.sub(local.y.mul(0.10))
      );

      // Keep rain strictly vertical billboard-ish relative to camera XZ
      const toCam = normalize(vec3(this.uRainCamPos.x.sub(dropCenter.x), float(0.0), this.uRainCamPos.z.sub(dropCenter.z)));
      const right = normalize(vec3(toCam.z.negate(), float(0.0), toCam.x));

      return dropCenter.add(right.mul(slanted.x)).add(vec3(float(0.0), slanted.y, float(0.0))).add(toCam.mul(slanted.z.negate().mul(0.05)));
    })();

    rainMat.colorNode = Fn(() => {
      const vUv = uv();
      const streakFade = smoothstep(float(0.0), float(0.3), vUv.y).mul(float(1.0).sub(smoothstep(float(0.55), float(1.0), vUv.y)));
      const sideFade = smoothstep(float(0.0), float(0.45), vUv.x).mul(float(1.0).sub(smoothstep(float(0.55), float(1.0), vUv.x)));
      const alpha = streakFade.mul(sideFade).mul(0.30);

      // Ambient blue-silver storm rain + lightning flash brightness
      const baseCol = vec3(0.48, 0.58, 0.68).add(
        vec3(0.85, 0.95, 1.15).mul(this.oceanUniforms.uLightningIntensity.mul(1.25))
      );
      return vec4(baseCol.mul(alpha), alpha);
    })();

    this.rainMesh = new THREE.InstancedMesh(baseGeom, rainMat, RAIN_MAX_COUNT);
    this.rainMesh.frustumCulled = false;
    this.rainMesh.count = PARTICLE_LEVELS.high.rain;
    // Set identity instance matrices since GPU positionNode handles full world transform
    const ident = new THREE.Matrix4();
    for (let i = 0; i < RAIN_MAX_COUNT; i++) {
      this.rainMesh.setMatrixAt(i, ident);
    }
    this.rainMesh.instanceMatrix.needsUpdate = true;
    this.scene.add(this.rainMesh);
  }

  _buildSprayPool() {
    const geom = new THREE.PlaneGeometry(1.0, 1.0);
    const mat = new THREE.MeshBasicNodeMaterial({
      transparent: true,
      depthWrite: false,
      side: THREE.DoubleSide,
    });

    mat.colorNode = Fn(() => {
      const centered = uv().sub(0.5).mul(2.0);
      const r = length(centered);
      const puff = pow(max(clamp(float(1.0).sub(r), 0.0, 1.0), float(0.0001)), float(1.85));
      const alpha = puff.mul(0.28);
      const col = vec3(0.56, 0.66, 0.74).add(
        vec3(0.85, 0.92, 1.05).mul(this.oceanUniforms.uLightningIntensity.mul(0.8))
      );
      return vec4(col, alpha);
    })();

    this.sprayMesh = new THREE.InstancedMesh(geom, mat, SPRAY_MAX_COUNT);
    this.sprayMesh.frustumCulled = false;
    this.sprayMesh.count = 0;
    this.scene.add(this.sprayMesh);

    this.sprayCap = PARTICLE_LEVELS.high.spray;
    this.sprayParticles = [];
    for (let i = 0; i < SPRAY_MAX_COUNT; i++) {
      this.sprayParticles.push({
        active: false,
        life: 0,
        maxLife: 1,
        pos: new THREE.Vector3(),
        vel: new THREE.Vector3(),
        size: 1.5,
      });
    }
    this._sprayCursor = 0;
    this._spawnAccum = 0;
    this._exhaustAccum = 0;
    this._tmpObj = new THREE.Object3D();
  }

  _spawnSpray(x, y, z, vx, vy, vz, size, maxLife) {
    if (this.sprayCap <= 0) return;
    const p = this.sprayParticles[this._sprayCursor % this.sprayCap];
    this._sprayCursor = (this._sprayCursor + 1) % this.sprayCap;
    p.active = true;
    p.life = 0;
    p.maxLife = maxLife;
    p.pos.set(x, y, z);
    p.vel.set(vx, vy, vz);
    p.size = size;
  }

  setParticleLevel(levelName) {
    const cfg = PARTICLE_LEVELS[levelName] || PARTICLE_LEVELS.high;
    this.rainMesh.count = cfg.rain;
    this.rainMesh.visible = cfg.rain > 0;
    this.sprayCap = cfg.spray;
    this.sprayMesh.visible = cfg.spray > 0;
  }

  setLightningFrequency(freqName) {
    this.lightningFreq = freqName;
    this._scheduleNextLightning();
  }

  update(dt, time, camera, boat) {
    const safeDt = Math.min(Math.max(dt, 0.001), 0.05);

    // 1. Update GPU rain uniforms
    this.uRainTime.value = time;
    this.uRainCamPos.value.copy(camera.position);

    // 2. Lightning lifecycle & realistic multi-pulse flicker envelope
    if (this.lightningFreq !== 'off') {
      this.lightningTimer -= safeDt;
      if (this.lightningTimer <= 0 && !this.lightningActive) {
        this.triggerLightning(boat.position, boat.forward);
      }
    }

    if (this.lightningActive) {
      this.lightningElapsed += safeDt;
      const u = this.lightningElapsed / this.lightningDuration;
      if (u >= 1.0) {
        this.lightningActive = false;
        this.boltGroup.visible = false;
        this.oceanUniforms.uLightningIntensity.value = 0.0;
        this.flashLight.intensity = 0.0;
      } else {
        // Primary flash + sharp secondary re-strike + exponential decay
        const p1 = Math.exp(-Math.pow((u - 0.08) / 0.06, 2));
        const p2 = 0.85 * Math.exp(-Math.pow((u - 0.34) / 0.045, 2));
        const p3 = 0.45 * Math.exp(-Math.pow((u - 0.62) / 0.09, 2));
        const env = Math.max(0, p1 + p2 + p3);
        this.oceanUniforms.uLightningIntensity.value = env * 1.45;
        this.flashLight.intensity = env * 4.5;
        this.boltMat.opacity = Math.min(1.0, env * 1.35);
        this.boltHaloMat.opacity = Math.min(0.65, env * 0.72);
      }
    }

    // 3. Dynamic bow sea-spray & exhaust mist particles
    if (this.sprayCap > 0) {
      const speedNorm = Math.min(1.4, Math.abs(boat.speed) / 7.5);
      const sprayRate = (8 + speedNorm * 28 + boat.bowSlamIntensity * 64) * (this.sprayCap / 250);
      this._spawnAccum += safeDt * sprayRate;

      while (this._spawnAccum >= 1.0) {
        this._spawnAccum -= 1.0;
        const side = Math.random() < 0.5 ? -1 : 1;
        const bx = boat.bowWorldPos.x + boat.right.x * side * (1.2 + Math.random() * 1.6);
        const bz = boat.bowWorldPos.z + boat.right.z * side * (1.2 + Math.random() * 1.6);
        const by = boat.bowWorldPos.y + (Math.random() - 0.4) * 1.2;

        const outSpeed = 2.8 + Math.random() * 4.2 + boat.bowSlamIntensity * 5.2;
        this._spawnSpray(
          bx, by, bz,
          boat.right.x * side * outSpeed - boat.forward.x * (1.2 + Math.random() * 2.5) - 1.5,
          2.2 + Math.random() * 3.8 + boat.bowSlamIntensity * 4.0,
          boat.right.z * side * outSpeed - boat.forward.z * (1.2 + Math.random() * 2.5) - 1.0,
          1.4 + Math.random() * 2.2,
          0.65 + Math.random() * 0.65
        );
      }

      // Subtle exhaust diesel smoke puffs from twin stacks
      this._exhaustAccum += safeDt * 9.0;
      if (this._exhaustAccum >= 1.0) {
        this._exhaustAccum -= 1.0;
        this._spawnSpray(
          boat.exhaustWorldPos.x + (Math.random() - 0.5) * 0.8,
          boat.exhaustWorldPos.y,
          boat.exhaustWorldPos.z + (Math.random() - 0.5) * 0.8,
          -1.8 + (Math.random() - 0.5) * 1.0,
          2.0 + Math.random() * 1.4,
          -1.2 + (Math.random() - 0.5) * 1.0,
          1.2 + Math.random() * 0.9,
          1.25 + Math.random() * 0.55
        );
      }

      let liveCount = 0;
      for (let i = 0; i < this.sprayCap; i++) {
        const p = this.sprayParticles[i];
        if (!p.active) continue;
        p.life += safeDt;
        if (p.life >= p.maxLife) {
          p.active = false;
          continue;
        }
        p.vel.y -= 3.8 * safeDt; // gravity pull
        p.vel.multiplyScalar(1.0 - safeDt * 1.15); // wind drag
        p.pos.addScaledVector(p.vel, safeDt);

        const t = p.life / p.maxLife;
        const sc = p.size * (0.7 + t * 1.65) * Math.sin(t * Math.PI);
        this._tmpObj.position.copy(p.pos);
        this._tmpObj.quaternion.copy(camera.quaternion);
        this._tmpObj.scale.setScalar(Math.max(0.05, sc));
        this._tmpObj.updateMatrix();
        this.sprayMesh.setMatrixAt(liveCount++, this._tmpObj.matrix);
      }
      this.sprayMesh.count = liveCount;
      this.sprayMesh.instanceMatrix.needsUpdate = true;
    }
  }
}
