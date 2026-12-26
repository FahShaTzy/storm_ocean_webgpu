import * as THREE from 'three/webgpu';
import {
  Fn,
  float,
  vec3,
  vec4,
  positionLocal,
  positionWorld,
  normalWorld,
  cameraPosition,
  sin,
  cos,
  pow,
  exp,
  max,
  clamp,
  mix,
  length,
  dot,
  normalize,
  smoothstep,
} from 'three/tsl';
import { evalStormSkyTSL } from './oceanMaterial.js';
import { sampleOceanCPU } from './oceanSpectrum.js';

// WGSL-safe math helpers (avoid pow(0.0, y) and reversed smoothstep)
const safePow = (base, expNode) => pow(max(base, float(0.00002)), expNode);
const invSmooth = (high, low, x) => float(1.0).sub(smoothstep(low, high, x));

// Smooth continuous pseudo-fBM crag noise (avoids flat faceted stepping)
function cragNoise(x, y, z, seed) {
  let n = 0;
  n += 0.50 * Math.sin(x * 2.1 + seed * 1.7) * Math.cos(z * 2.3 - y * 1.8 + seed);
  n += 0.28 * Math.sin(z * 4.4 + y * 3.9 + seed * 2.3) * Math.cos(x * 4.1 - seed * 1.1);
  n += 0.14 * Math.sin(x * 8.3 - z * 7.6 + y * 6.5 + seed * 3.7);
  n += 0.08 * Math.cos(x * 14.5 + y * 12.2 + z * 13.8 - seed * 4.1);
  return n;
}

/**
 * Generates a towering sculpted craggy basalt sea stack / cliff rock geometry
 * using an indexed SphereGeometry so vertex normals are smooth and natural.
 */
function createBasaltRockGeometry(radius, height, detail = 3, seed = 1.0, spireFactor = 1.0) {
  const segW = detail >= 3 ? 34 : 24;
  const segH = detail >= 3 ? 24 : 18;
  const geom = new THREE.SphereGeometry(1.0, segW, segH);
  const pos = geom.attributes.position;

  for (let i = 0; i < pos.count; i++) {
    let x = pos.getX(i);
    let y = pos.getY(i);
    let z = pos.getZ(i);

    const hNorm = (y + 1.0) * 0.5;
    const taper = Math.pow(Math.max(0.14, 1.0 - hNorm * 0.62 * spireFactor), 0.78);

    // Continuous vertical basalt column fluting + stepped strata + fBM crags
    const angle = Math.atan2(z, x);
    const fluting = 0.88 + 0.15 * Math.sin(angle * 7.0 + seed * 3.1) + 0.08 * Math.cos(angle * 13.0 - seed);
    const strata = 0.92 + 0.09 * Math.sin(hNorm * 16.0 + seed * 2.0 + Math.sin(angle * 3.0) * 1.2);
    const crag = 0.92 + 0.22 * cragNoise(x, y, z, seed);

    const rMul = radius * taper * fluting * strata * crag;
    x *= rMul;
    z *= rMul;
    y = (hNorm - 0.18) * height * (0.94 + 0.12 * cragNoise(x * 0.04, hNorm * 2.0, z * 0.04, seed + 5.0));

    pos.setXYZ(i, x, y, z);
  }

  geom.computeVertexNormals();
  return geom;
}

/**
 * Custom TSL Wet Basalt Cliff Material:
 * Dark charcoal basalt rock with glossy wet splash zone catching searchlight,
 * ambient storm sky, lightning flashes, and seamless horizon fog fade.
 */
function createWetBasaltMaterial(oceanUniforms) {
  const mat = new THREE.MeshBasicNodeMaterial();

  mat.colorNode = Fn(() => {
    const wp = positionWorld;
    const N = normalize(normalWorld);
    const V = normalize(cameraPosition.sub(wp));
    const dist = length(wp.sub(cameraPosition));

    // Stratified wet rock base albedo
    const strata = sin(wp.y.mul(0.32).add(sin(wp.x.mul(0.08).add(wp.z.mul(0.08))).mul(1.8))).mul(0.5).add(0.5);
    const rockBase = mix(vec3(0.014, 0.018, 0.024), vec3(0.036, 0.044, 0.052), strata);

    // Lower splash zone is darker and glossier (wet basalt up to y = 16m)
    const wetness = invSmooth(float(20.0), float(2.0), wp.y);
    const albedo = rockBase.mul(mix(float(1.0), float(0.62), wetness)).toVar();

    // Storm sky diffuse & subtle rim highlight
    const skyDir = normalize(oceanUniforms.uSkyLightDir);
    const ndl = max(dot(N, skyDir), 0.0);
    const lit = albedo.mul(vec3(0.45, 0.56, 0.68).mul(ndl.mul(0.85).add(0.32))).toVar();

    // Wet specular sheen from storm sky
    const H = normalize(skyDir.add(V));
    const wetSpec = safePow(max(dot(N, H), 0.0), float(24.0)).mul(wetness.mul(0.32).add(0.05));
    lit.addAssign(vec3(0.55, 0.68, 0.82).mul(wetSpec));

    // Tugboat golden searchlight illumination on sheer wet cliff face
    const toFrag = wp.sub(oceanUniforms.uSpotPos);
    const spotDist = max(length(toFrag), float(0.1));
    const spotRay = toFrag.div(spotDist);
    const spotCos = dot(spotRay, normalize(oceanUniforms.uSpotDir));
    const spotCone = smoothstep(oceanUniforms.uSpotCos.sub(0.12), oceanUniforms.uSpotCos.add(0.14), spotCos);
    const spotAtt = safePow(clamp(float(1.0).sub(spotDist.div(oceanUniforms.uSpotRange.mul(1.45))), 0.0, 1.0), float(1.5));
    const spotNdl = max(dot(N, spotRay.negate()), 0.0).mul(0.85).add(0.18);
    const spotPow = spotCone.mul(spotAtt).mul(oceanUniforms.uSpotIntensity);
    lit.addAssign(vec3(1.0, 0.66, 0.28).mul(spotPow.mul(spotNdl).mul(float(0.65).add(wetness.mul(0.9)))));

    // Dynamic lightning flash illuminating rock silhouettes
    const toBolt = oceanUniforms.uLightningPos.add(vec3(0.0, 60.0, 0.0)).sub(wp);
    const boltL = normalize(toBolt);
    const boltNdl = max(dot(N, boltL), 0.0).mul(0.75).add(0.28);
    lit.addAssign(vec3(0.68, 0.84, 1.08).mul(oceanUniforms.uLightningIntensity.mul(boltNdl).mul(0.45)));

    // Seamless storm mist matching Ocean & Sky Dome
    const fogAmt = float(1.0).sub(exp(safePow(dist.mul(oceanUniforms.uFogDensity), float(1.38)).negate()));
    const horizDir = normalize(vec3(wp.x.sub(cameraPosition.x), float(0.045), wp.z.sub(cameraPosition.z)));
    const fogCol = evalStormSkyTSL(horizDir, oceanUniforms);

    return vec4(mix(lit, fogCol, clamp(fogAmt, 0.0, 1.0)), 1.0);
  })();

  return mat;
}

/**
 * Builds Storm Sky Dome, towering wet sea stacks, distant fjord canyon walls
 * with dramatic sea-gate gap, headland lighthouse, and 6 floating marine buoys.
 */
export class StormWorld {
  constructor(scene, oceanUniforms) {
    this.scene = scene;
    this.oceanUniforms = oceanUniforms;
    this.rockColliders = []; // { x, z, radius }
    this.buoys = [];
    this.activeBuoyIndex = 0;

    this._buildSkyDome();
    this._buildSeaStacksAndFjord();
    this._buildLighthouse();
    this._buildBuoys();
  }

  _buildSkyDome() {
    const skyGeom = new THREE.SphereGeometry(3400, 48, 28);
    const skyMat = new THREE.MeshBasicNodeMaterial({
      side: THREE.BackSide,
      depthWrite: false,
      fog: false,
    });
    skyMat.colorNode = Fn(() => vec4(evalStormSkyTSL(normalize(positionLocal), this.oceanUniforms), 1.0))();
    this.skyDome = new THREE.Mesh(skyGeom, skyMat);
    this.scene.add(this.skyDome);
  }

  _buildSeaStacksAndFjord() {
    const basaltMat = createWetBasaltMaterial(this.oceanUniforms);

    const stacks = [
      // Hero towering sea stack framing the opening shot (ahead-starboard, ~108m)
      { x:   26, z: -112, r: 16, h: 68, detail: 3, seed: 1.7, spire: 1.15 },
      { x:   58, z: -145, r: 28, h: 86, detail: 3, seed: 3.1, spire: 0.72 },
      // Companion dark cliff ridge on starboard side
      { x:   98, z: -195, r: 44, h: 110, detail: 2, seed: 5.4, spire: 0.55 },
      // Mid-range jagged stacks
      { x:  -92, z: -215, r: 22, h: 64, detail: 3, seed: 2.3, spire: 1.25 },
      { x:  142, z: -310, r: 36, h: 98, detail: 2, seed: 6.8, spire: 0.85 },
      { x:  -38, z: -385, r: 20, h: 72, detail: 2, seed: 4.5, spire: 1.30 },
      { x: -165, z: -120, r: 26, h: 58, detail: 2, seed: 8.2, spire: 0.90 },
      { x:  195, z:  -50, r: 30, h: 66, detail: 2, seed: 9.1, spire: 0.95 },
    ];

    for (const s of stacks) {
      const mesh = new THREE.Mesh(createBasaltRockGeometry(s.r, s.h, s.detail, s.seed, s.spire), basaltMat);
      mesh.position.set(s.x, 0, s.z);
      this.scene.add(mesh);
      this.rockColliders.push({ x: s.x, z: s.z, radius: s.r * 0.92 });
    }

    // Colossal distant misty fjord canyon walls with dramatic central sea-gate gap (frames 00:04.5-00:06.5)
    const fjordWalls = [
      { x: -490, z: -760, sx: 680, sy: 250, sz: 180, seed: 11.2 },
      { x:  490, z: -760, sx: 680, sy: 265, sz: 190, seed: 13.7 },
      { x: -960, z: -220, sx: 260, sy: 220, sz: 780, seed: 17.5 },
      { x:  980, z: -240, sx: 280, sy: 235, sz: 820, seed: 19.3 },
      { x:   15, z:  840, sx: 920, sy: 190, sz: 240, seed: 23.1 },
    ];
    for (const fw of fjordWalls) {
      const g = createBasaltRockGeometry(1.0, 1.0, 2, fw.seed, 0.25);
      g.scale(fw.sx, fw.sy, fw.sz);
      const wall = new THREE.Mesh(g, basaltMat);
      wall.position.set(fw.x, -12, fw.z);
      this.scene.add(wall);
    }
  }

  _buildLighthouse() {
    const lhX = -195;
    const lhZ = -255;
    this.lighthouseGroup = new THREE.Group();
    this.lighthouseGroup.position.set(lhX, 0, lhZ);
    this.scene.add(this.lighthouseGroup);

    // Craggy headland rock island
    const basaltMat = createWetBasaltMaterial(this.oceanUniforms);
    const island = new THREE.Mesh(createBasaltRockGeometry(28, 30, 3, 7.3, 0.45), basaltMat);
    island.position.y = -2;
    this.lighthouseGroup.add(island);
    this.rockColliders.push({ x: lhX, z: lhZ, radius: 26 });

    // Cylindrical weathered tower
    const towerMat = new THREE.MeshStandardNodeMaterial({
      color: new THREE.Color('#6b6e70'),
      roughness: 0.72,
      metalness: 0.12,
    });
    const bandMat = new THREE.MeshStandardNodeMaterial({
      color: new THREE.Color('#6b221a'),
      roughness: 0.65,
      metalness: 0.12,
    });
    const tower = new THREE.Mesh(new THREE.CylinderGeometry(3.1, 4.7, 26, 16), towerMat);
    tower.position.y = 26;
    this.lighthouseGroup.add(tower);

    const stripe = new THREE.Mesh(new THREE.CylinderGeometry(3.65, 4.1, 7.5, 16), bandMat);
    stripe.position.y = 26;
    this.lighthouseGroup.add(stripe);

    const gallery = new THREE.Mesh(new THREE.CylinderGeometry(4.2, 4.2, 1.4, 16), new THREE.MeshStandardNodeMaterial({ color: '#1b2025', roughness: 0.5 }));
    gallery.position.y = 39.2;
    this.lighthouseGroup.add(gallery);

    const cap = new THREE.Mesh(new THREE.ConeGeometry(3.8, 3.6, 14), new THREE.MeshStandardNodeMaterial({ color: '#161b20', roughness: 0.5 }));
    cap.position.y = 44.5;
    this.lighthouseGroup.add(cap);

    // Bright HDR Golden Lantern Core
    const lampMat = new THREE.MeshBasicNodeMaterial({
      color: new THREE.Color('#ffd373').multiplyScalar(8.0),
    });
    this.lhLamp = new THREE.Mesh(new THREE.SphereGeometry(2.1, 14, 14), lampMat);
    this.lhLamp.position.y = 41.6;
    this.lighthouseGroup.add(this.lhLamp);

    // Rotating Dual Sweeping Volumetric Beam Cones
    this.lhRotor = new THREE.Group();
    this.lhRotor.position.y = 41.6;
    this.lighthouseGroup.add(this.lhRotor);

    const beamGeom = new THREE.ConeGeometry(28, 290, 22, 1, true);
    beamGeom.translate(0, -145, 0);
    beamGeom.rotateX(Math.PI / 2);

    const beamMat = new THREE.MeshBasicNodeMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      side: THREE.DoubleSide,
      color: new THREE.Color('#ffbe5e').multiplyScalar(0.32),
      opacity: 0.24,
    });
    const beamA = new THREE.Mesh(beamGeom, beamMat);
    const beamB = new THREE.Mesh(beamGeom, beamMat);
    beamB.rotation.y = Math.PI;
    this.lhRotor.add(beamA, beamB);

    this.lhWorldPos = new THREE.Vector3(lhX, 41.6, lhZ);
    this.lhSweepDir = new THREE.Vector3(1, -0.1, 0);
  }

  _buildBuoys() {
    // 6-buoy scenic channel circuit passing hero sea stack & lighthouse
    const layout = [
      { x:    2, z:  -66, colorHex: 0x2ae2ff, label: '01' }, // Cyan (opening frame)
      { x:  -46, z: -152, colorHex: 0x22ff7a, label: '02' }, // Emerald
      { x:   54, z: -232, colorHex: 0x22ff7a, label: '03' }, // Emerald
      { x:   14, z: -330, colorHex: 0x2ae2ff, label: '04' }, // Cyan
      { x: -115, z: -268, colorHex: 0x22ff7a, label: '05' }, // Emerald near lighthouse
      { x: -108, z: -108, colorHex: 0x2ae2ff, label: '06' }, // Cyan return leg
    ];

    const steelMat = new THREE.MeshStandardNodeMaterial({ color: '#1b2229', roughness: 0.55, metalness: 0.5 });

    layout.forEach((cfg, idx) => {
      const grp = new THREE.Group();
      grp.position.set(cfg.x, 0, cfg.z);

      const base = new THREE.Mesh(new THREE.CylinderGeometry(1.15, 1.35, 1.4, 12), steelMat);
      base.position.y = 0.2;
      grp.add(base);

      const cage = new THREE.Mesh(new THREE.CylinderGeometry(0.45, 0.95, 3.2, 6, 1, true), steelMat);
      cage.position.y = 2.4;
      grp.add(cage);

      const col = new THREE.Color(cfg.colorHex);
      const beaconMat = new THREE.MeshBasicNodeMaterial({
        color: col.clone().multiplyScalar(5.5),
      });
      const lamp = new THREE.Mesh(new THREE.SphereGeometry(0.36, 12, 12), beaconMat);
      lamp.position.y = 4.25;
      grp.add(lamp);

      // Iconic floating holographic channel marker ring above the buoy (matches frames 00:01-00:05)
      const ringMat = new THREE.MeshBasicNodeMaterial({
        color: col.clone().multiplyScalar(2.6),
        transparent: true,
        opacity: 0.72,
        side: THREE.DoubleSide,
        depthWrite: false,
        blending: THREE.AdditiveBlending,
      });
      const ring = new THREE.Mesh(new THREE.RingGeometry(1.25, 1.65, 24), ringMat);
      ring.position.y = 6.2;
      grp.add(ring);

      const stem = new THREE.Mesh(new THREE.CylinderGeometry(0.06, 0.06, 2.0, 6), ringMat);
      stem.position.y = 5.1;
      grp.add(stem);

      this.scene.add(grp);
      this.buoys.push({
        group: grp,
        lamp,
        ring,
        ringMat,
        baseX: cfg.x,
        baseZ: cfg.z,
        color: col,
        label: cfg.label,
        index: idx,
        phase: idx * 1.15,
        _sample: { height: 0, normal: { x: 0, y: 1, z: 0 }, velocity: { x: 0, y: 0, z: 0 }, jacobian: 1, dispX: 0, dispZ: 0 },
      });
    });
  }

  getActiveBuoy() {
    return this.buoys[this.activeBuoyIndex] || null;
  }

  update(dt, time, waveScale, camera, boatPos, onWaypointReached) {
    // Keep sky dome centered on camera
    this.skyDome.position.copy(camera.position);

    // Rotate lighthouse sweeping beam
    const lhAngle = time * 0.42 + 0.65;
    this.lhRotor.rotation.y = lhAngle;
    this.lhSweepDir.set(Math.sin(lhAngle), -0.10, Math.cos(lhAngle)).normalize();
    this.oceanUniforms.uLighthousePos.value.copy(this.lhWorldPos);
    this.oceanUniforms.uLighthouseDir.value.copy(this.lhSweepDir);

    // Animate bobbing marine buoys & check waypoint proximity
    for (let i = 0; i < this.buoys.length; i++) {
      const b = this.buoys[i];
      const s = sampleOceanCPU(b.baseX, b.baseZ, time, waveScale, b._sample);
      b.group.position.set(b.baseX, s.height - 0.15, b.baseZ);
      b.group.rotation.z = THREE.MathUtils.clamp(-s.normal.x * 0.72, -0.42, 0.42);
      b.group.rotation.x = THREE.MathUtils.clamp(s.normal.z * 0.72, -0.42, 0.42);

      // Face marker ring toward camera
      b.ring.lookAt(camera.position);
      const isTarget = i === this.activeBuoyIndex;
      const pulse = 0.65 + 0.35 * Math.sin(time * (isTarget ? 4.8 : 2.2) + b.phase);
      const ringScale = isTarget ? 1.25 + 0.18 * Math.sin(time * 4.2) : 0.85;
      b.ring.scale.setScalar(ringScale);
      b.ringMat.opacity = isTarget ? 0.92 * pulse : 0.42 * pulse;
      b.lamp.scale.setScalar(0.85 + 0.32 * pulse);

      if (isTarget) {
        const dBoat = Math.hypot(boatPos.x - b.baseX, boatPos.z - b.baseZ);
        if (dBoat < 26.0) {
          this.activeBuoyIndex = (this.activeBuoyIndex + 1) % this.buoys.length;
          if (onWaypointReached) onWaypointReached(b, this.buoys[this.activeBuoyIndex]);
        }
      }
    }

    // Feed 4 nearest buoys into ocean dynamic reflection uniforms
    const sortedBuoys = [...this.buoys].sort(
      (a, b) => Math.hypot(a.baseX - boatPos.x, a.baseZ - boatPos.z) - Math.hypot(b.baseX - boatPos.x, b.baseZ - boatPos.z)
    );
    const bPosU = [this.oceanUniforms.uBuoyPos0, this.oceanUniforms.uBuoyPos1, this.oceanUniforms.uBuoyPos2, this.oceanUniforms.uBuoyPos3];
    const bColU = [this.oceanUniforms.uBuoyCol0, this.oceanUniforms.uBuoyCol1, this.oceanUniforms.uBuoyCol2, this.oceanUniforms.uBuoyCol3];
    for (let i = 0; i < 4; i++) {
      const bb = sortedBuoys[i];
      if (bb) {
        const pulse = 0.72 + 0.28 * Math.sin(time * 3.0 + bb.phase);
        bPosU[i].value.set(bb.baseX, bb.group.position.y + 4.25, bb.baseZ);
        bColU[i].value.set(bb.color.r * pulse, bb.color.g * pulse, bb.color.b * pulse);
      }
    }

    // Feed 4 nearest rock columns for shoreline surf foam rings
    const sortedRocks = [...this.rockColliders].sort(
      (a, b) => Math.hypot(a.x - boatPos.x, a.z - boatPos.z) - Math.hypot(b.x - boatPos.x, b.z - boatPos.z)
    );
    const rU = [this.oceanUniforms.uRock0, this.oceanUniforms.uRock1, this.oceanUniforms.uRock2, this.oceanUniforms.uRock3];
    for (let i = 0; i < 4; i++) {
      const rc = sortedRocks[i];
      if (rc) {
        rU[i].value.set(rc.x, rc.z, rc.radius);
      }
    }
  }
}
