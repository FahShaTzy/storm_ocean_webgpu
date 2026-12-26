import * as THREE from 'three/webgpu';
import {
  Fn,
  float,
  vec3,
  vec4,
  uniform,
  normalView,
  positionViewDirection,
  positionWorld,
  uv,
  sin,
  abs,
  max,
  pow,
  smoothstep,
  clamp,
} from 'three/tsl';
import { sampleOceanCPU } from './oceanSpectrum.js';

/**
 * Creates a smooth lofted steel tugboat hull BufferGeometry.
 * Local space: bow at -Z (-7.2m), stern at +Z (+6.8m), beam ~5.2m.
 */
function createLoftedHullGeometry() {
  // Stations from bow (-7.2) to stern (+6.8)
  const stations = [
    { z: -7.2, w: 0.08, yBot: -0.25, yDeck: 2.35 },
    { z: -6.3, w: 0.95, yBot: -0.95, yDeck: 2.15 },
    { z: -4.8, w: 1.88, yBot: -1.55, yDeck: 1.92 },
    { z: -2.8, w: 2.48, yBot: -1.78, yDeck: 1.72 },
    { z: -0.4, w: 2.62, yBot: -1.80, yDeck: 1.56 },
    { z:  2.2, w: 2.58, yBot: -1.68, yDeck: 1.48 },
    { z:  4.6, w: 2.36, yBot: -1.35, yDeck: 1.44 },
    { z:  6.4, w: 1.92, yBot: -0.92, yDeck: 1.42 },
    { z:  6.8, w: 1.65, yBot: -0.78, yDeck: 1.42 },
  ];

  // Cross-section profile angles (starboard deck -> bottom keel -> port deck)
  const profSteps = 10;
  const ringVerts = profSteps * 2 + 1;
  const positions = [];
  const uvs = [];
  const indices = [];

  for (let s = 0; s < stations.length; s++) {
    const st = stations[s];
    const v = s / (stations.length - 1);
    const height = st.yDeck - st.yBot;

    for (let p = 0; p < ringVerts; p++) {
      // -1 (port deck) to 0 (keel) to +1 (starboard deck)
      const uNorm = (p / (ringVerts - 1)) * 2 - 1;
      const absU = Math.abs(uNorm);
      // Fuller tugboat bilge curve
      const x = Math.sign(uNorm) * st.w * Math.pow(absU, 0.56);
      const y = st.yBot + height * Math.pow(absU, 2.15);
      positions.push(x, y, st.z);
      uvs.push((uNorm + 1) * 0.5, v);
    }
  }

  for (let s = 0; s < stations.length - 1; s++) {
    const r0 = s * ringVerts;
    const r1 = (s + 1) * ringVerts;
    for (let p = 0; p < ringVerts - 1; p++) {
      const a = r0 + p;
      const b = r0 + p + 1;
      const c = r1 + p;
      const d = r1 + p + 1;
      indices.push(a, c, b);
      indices.push(b, c, d);
    }
  }

  // Flat deck cap closing top
  const deckStart = positions.length / 3;
  for (let s = 0; s < stations.length; s++) {
    const st = stations[s];
    positions.push(-st.w, st.yDeck, st.z);
    uvs.push(0, s / (stations.length - 1));
    positions.push(st.w, st.yDeck, st.z);
    uvs.push(1, s / (stations.length - 1));
  }
  for (let s = 0; s < stations.length - 1; s++) {
    const l0 = deckStart + s * 2;
    const r0 = l0 + 1;
    const l1 = deckStart + (s + 1) * 2;
    const r1 = l1 + 1;
    indices.push(l0, r0, l1);
    indices.push(r0, r1, l1);
  }

  // Stern transom cap
  const sLast = (stations.length - 1) * ringVerts;
  const centerIdx = positions.length / 3;
  const lastSt = stations[stations.length - 1];
  positions.push(0, (lastSt.yBot + lastSt.yDeck) * 0.5, lastSt.z);
  uvs.push(0.5, 1.0);
  for (let p = 0; p < ringVerts - 1; p++) {
    indices.push(centerIdx, sLast + p, sLast + p + 1);
  }

  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geom.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geom.setIndex(indices);
  geom.computeVertexNormals();
  return geom;
}

/**
 * Heavy North-Atlantic Storm Tugboat with 6-point Archimedes buoyancy physics,
 * volumetric searchlight mist cone, glowing amber cabin windows, and red stern lights.
 */
export class StormTugboat {
  constructor(scene) {
    this.group = new THREE.Group();
    scene.add(this.group);

    this.searchlightOn = true;
    this.volumetricEnabled = true;
    this.autopilot = true;

    // Physics state
    this.position = new THREE.Vector3(0, 0, 0);
    this.velocity = new THREE.Vector3(0, 0, 0);
    this.heading = 0; // 0 => facing -Z
    this.yawRate = 0;
    this.pitch = 0;
    this.roll = 0;
    this.pitchVel = 0;
    this.rollVel = 0;
    this.throttle = 0.62;
    this.speed = 6.2;
    this.bowSlamIntensity = 0;
    this._prevBowRelY = 0;

    this.forward = new THREE.Vector3(0, 0, -1);
    this.right = new THREE.Vector3(1, 0, 0);

    // Light world-space anchors exposed for Ocean & Weather shaders
    this.spotWorldPos = new THREE.Vector3();
    this.spotWorldDir = new THREE.Vector3(0, -0.18, -0.98);
    this.sternLeftWorld = new THREE.Vector3();
    this.sternRightWorld = new THREE.Vector3();
    this.exhaustWorldPos = new THREE.Vector3();
    this.bowWorldPos = new THREE.Vector3();

    // 6-point pontoon offsets in boat local frame
    this.pontoons = [
      { x:  0.0, z: -5.8, weight: 1.15 }, // bow tip
      { x: -2.0, z: -2.0, weight: 1.00 }, // port forward
      { x:  2.0, z: -2.0, weight: 1.00 }, // starboard forward
      { x: -2.1, z:  2.4, weight: 1.05 }, // port aft
      { x:  2.1, z:  2.4, weight: 1.05 }, // starboard aft
      { x:  0.0, z:  5.8, weight: 1.10 }, // stern
    ];
    this._tmpSample = {
      height: 0,
      normal: { x: 0, y: 1, z: 0 },
      velocity: { x: 0, y: 0, z: 0 },
      jacobian: 1,
      dispX: 0,
      dispZ: 0,
    };
    this._tmpVec = new THREE.Vector3();

    this._buildMesh();
  }

  _buildMesh() {
    const hullDarkMat = new THREE.MeshStandardNodeMaterial({
      color: new THREE.Color('#131920'),
      roughness: 0.42,
      metalness: 0.48,
    });
    const hullRedMat = new THREE.MeshStandardNodeMaterial({
      color: new THREE.Color('#421712'),
      roughness: 0.52,
      metalness: 0.30,
    });
    const deckMat = new THREE.MeshStandardNodeMaterial({
      color: new THREE.Color('#23201d'),
      roughness: 0.72,
      metalness: 0.18,
    });
    const cabinMat = new THREE.MeshStandardNodeMaterial({
      color: new THREE.Color('#202830'),
      roughness: 0.45,
      metalness: 0.38,
    });
    const rustTrimMat = new THREE.MeshStandardNodeMaterial({
      color: new THREE.Color('#5a301f'),
      roughness: 0.65,
      metalness: 0.25,
    });
    const rubberMat = new THREE.MeshStandardNodeMaterial({
      color: new THREE.Color('#0c0f12'),
      roughness: 0.88,
      metalness: 0.05,
    });
    const orangeRingMat = new THREE.MeshStandardNodeMaterial({
      color: new THREE.Color('#e45524'),
      roughness: 0.55,
      metalness: 0.05,
    });
    const windowGlowMat = new THREE.MeshBasicNodeMaterial({
      color: new THREE.Color('#ffb952').multiplyScalar(2.4), // HDR warm amber for Bloom
    });
    const redLampMat = new THREE.MeshBasicNodeMaterial({
      color: new THREE.Color('#ff2214').multiplyScalar(3.8),
    });
    const greenLampMat = new THREE.MeshBasicNodeMaterial({
      color: new THREE.Color('#1dff7a').multiplyScalar(2.8),
    });
    const mastLampMat = new THREE.MeshBasicNodeMaterial({
      color: new THREE.Color('#dceeff').multiplyScalar(3.4),
    });
    const searchBulbMat = new THREE.MeshBasicNodeMaterial({
      color: new THREE.Color('#ffe0a8').multiplyScalar(5.5),
    });

    // Main lofted hull (upper dark weathered steel)
    const hull = new THREE.Mesh(createLoftedHullGeometry(), hullDarkMat);
    this.group.add(hull);

    // Lower oxide-red anti-fouling hull band
    const lowerBand = new THREE.Mesh(new THREE.BoxGeometry(4.3, 1.0, 10.6), hullRedMat);
    lowerBand.position.set(0, -1.12, 0.3);
    this.group.add(lowerBand);

    // Bulwark rim along sides & aft work deck
    const deckPlane = new THREE.Mesh(new THREE.BoxGeometry(4.65, 0.16, 8.2), deckMat);
    deckPlane.position.set(0, 1.56, 2.2);
    this.group.add(deckPlane);

    const railGeom = new THREE.BoxGeometry(0.14, 0.62, 11.4);
    const railL = new THREE.Mesh(railGeom, rustTrimMat);
    railL.position.set(-2.34, 1.88, 0.7);
    const railR = railL.clone();
    railR.position.x = 2.34;
    this.group.add(railL, railR);

    const sternRail = new THREE.Mesh(new THREE.BoxGeometry(3.8, 0.56, 0.16), rustTrimMat);
    sternRail.position.set(0, 1.72, 6.65);
    this.group.add(sternRail);

    // Black rubber tire fenders along both gunwales
    const tireGeom = new THREE.TorusGeometry(0.42, 0.16, 7, 14);
    for (const side of [-1, 1]) {
      for (const zOff of [-3.2, -1.2, 0.9, 3.0, 4.9]) {
        const tire = new THREE.Mesh(tireGeom, rubberMat);
        tire.rotation.y = Math.PI / 2;
        tire.position.set(side * (zOff < -2.2 ? 2.42 : 2.66), 0.78, zOff);
        this.group.add(tire);
      }
    }
    // Big bow push fender
    const bowFender = new THREE.Mesh(new THREE.CylinderGeometry(0.42, 0.42, 1.75, 10), rubberMat);
    bowFender.rotation.z = Math.PI / 2;
    bowFender.position.set(0, 1.35, -7.15);
    this.group.add(bowFender);

    // Aft towing winch & bollards
    const winch = new THREE.Mesh(new THREE.CylinderGeometry(0.46, 0.46, 1.55, 12), rustTrimMat);
    winch.rotation.z = Math.PI / 2;
    winch.position.set(0, 1.98, 4.15);
    this.group.add(winch);

    // 2-Tier Cabin / Wheelhouse
    const lowerCabin = new THREE.Mesh(new THREE.BoxGeometry(3.35, 1.65, 4.95), cabinMat);
    lowerCabin.position.set(0, 2.45, -0.35);
    this.group.add(lowerCabin);

    const upperBridge = new THREE.Mesh(new THREE.BoxGeometry(2.75, 1.52, 3.15), cabinMat);
    upperBridge.position.set(0, 3.98, -0.95);
    this.group.add(upperBridge);

    // Bridge overhang roof
    const bridgeRoof = new THREE.Mesh(new THREE.BoxGeometry(3.15, 0.18, 3.55), rustTrimMat);
    bridgeRoof.position.set(0, 4.82, -0.95);
    this.group.add(bridgeRoof);

    // Glowing warm amber wheelhouse windows (front, sides, aft)
    const winFront = new THREE.Mesh(new THREE.BoxGeometry(2.25, 0.56, 0.12), windowGlowMat);
    winFront.position.set(0, 4.12, -2.53);
    this.group.add(winFront);

    const winSideGeom = new THREE.BoxGeometry(0.12, 0.54, 1.95);
    const winL = new THREE.Mesh(winSideGeom, windowGlowMat);
    winL.position.set(-1.38, 4.12, -1.05);
    const winR = winL.clone();
    winR.position.x = 1.38;
    this.group.add(winL, winR);

    const winAft = new THREE.Mesh(new THREE.BoxGeometry(1.45, 0.44, 0.12), windowGlowMat);
    winAft.position.set(0, 4.10, 0.62);
    this.group.add(winAft);

    // Lower deck portholes
    for (const side of [-1, 1]) {
      for (const zOff of [-1.8, -0.2, 1.1]) {
        const port = new THREE.Mesh(new THREE.CylinderGeometry(0.20, 0.20, 0.12, 10), windowGlowMat);
        port.rotation.z = Math.PI / 2;
        port.position.set(side * 1.69, 2.55, zOff);
        this.group.add(port);
      }
    }

    // Orange lifebuoy rings
    const lifeGeom = new THREE.TorusGeometry(0.32, 0.085, 8, 14);
    const lifeL = new THREE.Mesh(lifeGeom, orangeRingMat);
    lifeL.rotation.y = Math.PI / 2;
    lifeL.position.set(-1.72, 2.65, 1.9);
    const lifeR = lifeL.clone();
    lifeR.position.x = 1.72;
    this.group.add(lifeL, lifeR);

    // Twin angled exhaust stacks
    const stackGeom = new THREE.CylinderGeometry(0.30, 0.36, 2.25, 10);
    for (const side of [-1, 1]) {
      const stack = new THREE.Mesh(stackGeom, rustTrimMat);
      stack.position.set(side * 0.92, 4.15, 1.65);
      stack.rotation.x = 0.12;
      this.group.add(stack);
    }

    // Tall lattice mast & rotating radar bar
    const mastPole = new THREE.Mesh(new THREE.CylinderGeometry(0.09, 0.15, 4.35, 8), cabinMat);
    mastPole.position.set(0, 6.85, -0.65);
    this.group.add(mastPole);

    const mastCross = new THREE.Mesh(new THREE.BoxGeometry(2.35, 0.10, 0.10), cabinMat);
    mastCross.position.set(0, 7.65, -0.65);
    this.group.add(mastCross);

    this.radarBar = new THREE.Mesh(new THREE.BoxGeometry(1.65, 0.14, 0.24), hullDarkMat);
    this.radarBar.position.set(0, 6.45, -1.05);
    this.group.add(this.radarBar);

    // Masthead white strobe beacon
    this.mastStrobe = new THREE.Mesh(new THREE.SphereGeometry(0.18, 10, 10), mastLampMat);
    this.mastStrobe.position.set(0, 9.05, -0.65);
    this.group.add(this.mastStrobe);

    // Starboard green / Port red bridge navigation lamps
    const portLamp = new THREE.Mesh(new THREE.SphereGeometry(0.14, 8, 8), redLampMat);
    portLamp.position.set(-1.58, 4.92, -1.35);
    const stbdLamp = new THREE.Mesh(new THREE.SphereGeometry(0.14, 8, 8), greenLampMat);
    stbdLamp.position.set(1.58, 4.92, -1.35);
    this.group.add(portLamp, stbdLamp);

    // Twin Bright Red Stern Navigation Lamps (iconic reflections in frames 00:05.0-00:05.5)
    const sternL = new THREE.Mesh(new THREE.SphereGeometry(0.20, 10, 10), redLampMat);
    sternL.position.set(-1.72, 2.25, 6.45);
    const sternR = new THREE.Mesh(new THREE.SphereGeometry(0.20, 10, 10), redLampMat);
    sternR.position.set(1.72, 2.25, 6.45);
    this.group.add(sternL, sternR);
    this._sternLocalL = sternL.position;
    this._sternLocalR = sternR.position;

    // Warm stern deck glow point light
    this.sternPointLight = new THREE.PointLight(0xff2c1a, 24, 24, 1.8);
    this.sternPointLight.position.set(0, 2.4, 6.7);
    this.group.add(this.sternPointLight);

    // Warm bridge cabin spill light on deck
    this.cabinLight = new THREE.PointLight(0xffa845, 20, 18, 1.8);
    this.cabinLight.position.set(0, 3.6, -2.9);
    this.group.add(this.cabinLight);

    // Forward Searchlight Housing + Real SpotLight
    this.searchlightHousing = new THREE.Mesh(new THREE.CylinderGeometry(0.26, 0.30, 0.62, 12), hullDarkMat);
    this.searchlightHousing.rotation.x = Math.PI / 2;
    this.searchlightHousing.position.set(0, 5.18, -2.25);
    this.group.add(this.searchlightHousing);

    this.searchBulb = new THREE.Mesh(new THREE.SphereGeometry(0.24, 10, 10), searchBulbMat);
    this.searchBulb.position.set(0, 5.18, -2.56);
    this.group.add(this.searchBulb);

    this.spotLight = new THREE.SpotLight(0xffc370, 320, 120, THREE.MathUtils.degToRad(26), 0.52, 1.35);
    this.spotLight.position.set(0, 5.18, -2.58);
    this.spotTarget = new THREE.Object3D();
    this.spotTarget.position.set(0, -10.5, -52);
    this.group.add(this.spotLight, this.spotTarget);
    this.spotLight.target = this.spotTarget;

    // Custom TSL Additive Volumetric Searchlight Mist Cone
    this.volTime = uniform(0);
    this.volIntensity = uniform(1.0);
    const coneLen = 62.0;
    const coneGeom = new THREE.CylinderGeometry(0.32, 19.5, coneLen, 28, 1, true);
    coneGeom.translate(0, -coneLen * 0.5, 0);
    coneGeom.rotateX(Math.PI / 2);

    const volMat = new THREE.MeshBasicNodeMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      side: THREE.DoubleSide,
    });

    volMat.colorNode = Fn(() => {
      const vUv = uv();
      // Axial fade: strongest near lamp, soft fade toward far end (WGSL-safe pow)
      const axial = smoothstep(float(0.0), float(0.08), float(1.0).sub(vUv.y))
        .mul(pow(max(clamp(vUv.y, 0.0, 1.0), float(0.0001)), float(1.65)));
      // Soft Fresnel edge feathering so cone never looks hard-edged
      const edge = pow(max(abs(normalView.normalize().dot(positionViewDirection.normalize())), float(0.0001)), float(1.85));
      // Animated storm mist wisps slicing through the beam
      const wp = positionWorld;
      const wisp1 = sin(wp.x.mul(0.24).add(this.volTime.mul(1.8))).mul(0.5).add(0.5);
      const wisp2 = sin(wp.z.mul(0.18).sub(wp.y.mul(0.32)).add(this.volTime.mul(2.4))).mul(0.5).add(0.5);
      const mist = float(0.62).add(wisp1.mul(wisp2).mul(0.55));
      const strength = axial.mul(edge).mul(mist).mul(0.24).mul(this.volIntensity);
      return vec4(vec3(1.0, 0.72, 0.34).mul(strength), strength);
    })();

    this.volumetricCone = new THREE.Mesh(coneGeom, volMat);
    this.volumetricCone.position.set(0, 5.18, -2.56);
    this.volumetricCone.rotation.x = -0.18; // tilt slightly downward onto the waves
    this.group.add(this.volumetricCone);
  }

  toggleSearchlight() {
    this.searchlightOn = !this.searchlightOn;
    return this.searchlightOn;
  }

  setVolumetricEnabled(enabled) {
    this.volumetricEnabled = enabled;
  }

  setAutopilot(enabled) {
    this.autopilot = enabled;
  }

  /**
   * Steps 6-point buoyancy physics, controls, autopilot & cliff collision.
   */
  update(dt, time, waveScale, input, targetBuoyPos, rockColliders) {
    const safeDt = Math.min(Math.max(dt, 0.001), 0.05);

    // Steering & throttle (manual overrides autopilot immediately)
    let steerCmd = 0;
    let throttleCmd = 0;
    const manualInput = input.forward || input.back || input.left || input.right;
    if (manualInput && this.autopilot) {
      this.autopilot = false;
    }

    if (this.autopilot && targetBuoyPos) {
      const dx = targetBuoyPos.x - this.position.x;
      const dz = targetBuoyPos.z - this.position.z;
      const desiredHeading = Math.atan2(-dx, -dz); // 0 => -Z
      let deltaAng = desiredHeading - this.heading;
      while (deltaAng > Math.PI) deltaAng -= Math.PI * 2;
      while (deltaAng < -Math.PI) deltaAng += Math.PI * 2;

      steerCmd = THREE.MathUtils.clamp(deltaAng * 1.45, -1, 1);
      throttleCmd = 0.68 - Math.abs(steerCmd) * 0.22;
    } else {
      if (input.forward) throttleCmd += 1.0;
      if (input.back) throttleCmd -= 0.55;
      if (input.left) steerCmd += 1.0;
      if (input.right) steerCmd -= 1.0;
    }

    // Smooth throttle & heading dynamics
    this.throttle += (throttleCmd - this.throttle) * Math.min(1, safeDt * 2.2);
    const maxSpeed = 10.6;
    const targetSpeed = this.throttle * maxSpeed;
    this.speed += (targetSpeed - this.speed) * Math.min(1, safeDt * 1.65);

    const turnAuthority = 0.42 + Math.min(1.0, Math.abs(this.speed) / 7.0) * 0.58;
    const targetYawRate = steerCmd * 0.62 * turnAuthority;
    this.yawRate += (targetYawRate - this.yawRate) * Math.min(1, safeDt * 3.0);
    this.heading += this.yawRate * safeDt;

    // Update horizontal heading basis
    this.forward.set(-Math.sin(this.heading), 0, -Math.cos(this.heading)).normalize();
    this.right.set(Math.cos(this.heading), 0, -Math.sin(this.heading)).normalize();

    // Advance world XZ position
    this.velocity.x = this.forward.x * this.speed;
    this.velocity.z = this.forward.z * this.speed;
    this.position.x += this.velocity.x * safeDt;
    this.position.z += this.velocity.z * safeDt;

    // Soft rock & cliff shoreline repulsion
    if (rockColliders) {
      for (let i = 0; i < rockColliders.length; i++) {
        const rc = rockColliders[i];
        const minDist = rc.radius + 11.5;
        const dx = this.position.x - rc.x;
        const dz = this.position.z - rc.z;
        const d = Math.hypot(dx, dz);
        if (d < minDist && d > 0.001) {
          const push = (minDist - d) * 0.35;
          const nx = dx / d;
          const nz = dz / d;
          this.position.x += nx * push;
          this.position.z += nz * push;
          this.speed *= 0.94;
        }
      }
    }

    // 6-Point Archimedes Buoyancy Sampling
    let avgHeight = 0;
    let avgVelY = 0;
    let pitchTorque = 0;
    let rollTorque = 0;
    let weightSum = 0;
    let bowSampleY = 0;

    for (let i = 0; i < this.pontoons.length; i++) {
      const p = this.pontoons[i];
      const wx = this.position.x + this.right.x * p.x + this.forward.x * (-p.z);
      const wz = this.position.z + this.right.z * p.x + this.forward.z * (-p.z);
      const s = sampleOceanCPU(wx, wz, time, waveScale, this._tmpSample);

      avgHeight += s.height * p.weight;
      avgVelY += s.velocity.y * p.weight;
      weightSum += p.weight;

      if (i === 0) bowSampleY = s.height;

      // Local vertical height difference across hull length (pitch) & beam (roll)
      pitchTorque += s.height * (-p.z) * p.weight * 0.048;
      rollTorque += s.height * (-p.x) * p.weight * 0.072;
    }

    avgHeight /= weightSum;
    avgVelY /= weightSum;

    // Heave spring toward wave height with hydrodynamic damping
    const targetY = avgHeight - 0.18;
    const heaveForce = (targetY - this.position.y) * 14.0 + (avgVelY * 0.45 - this.velocity.y) * 4.2;
    this.velocity.y += heaveForce * safeDt;
    this.position.y += this.velocity.y * safeDt;

    // Pitch & roll restoring + dynamic turn banking
    const bankRoll = this.yawRate * this.speed * 0.022;
    const targetPitch = THREE.MathUtils.clamp(pitchTorque * 0.52 + this.throttle * 0.032, -0.44, 0.44);
    const targetRoll = THREE.MathUtils.clamp(rollTorque * 0.65 - bankRoll, -0.52, 0.52);

    this.pitchVel += ((targetPitch - this.pitch) * 11.5 - this.pitchVel * 3.8) * safeDt;
    this.rollVel += ((targetRoll - this.roll) * 10.5 - this.rollVel * 3.6) * safeDt;
    this.pitch += this.pitchVel * safeDt;
    this.roll += this.rollVel * safeDt;

    // Bow slam metric for spray bursts & splash wake ring
    const bowWorldY = this.position.y + Math.sin(this.pitch) * 6.0;
    const bowRelY = bowSampleY - bowWorldY;
    const bowVelRel = (bowRelY - this._prevBowRelY) / safeDt;
    this._prevBowRelY = bowRelY;
    const rawSlam = Math.max(0, (bowVelRel - 1.2) * 0.18) * Math.min(1.2, Math.abs(this.speed) / 5.5);
    this.bowSlamIntensity += (Math.min(1.0, rawSlam) - this.bowSlamIntensity) * Math.min(1, safeDt * 7.5);

    // Apply transform
    this.group.position.copy(this.position);
    this.group.rotation.order = 'YXZ';
    this.group.rotation.y = this.heading;
    this.group.rotation.x = this.pitch;
    this.group.rotation.z = this.roll;
    this.group.updateMatrixWorld(true);

    // Animate radar spinner & masthead strobe
    this.radarBar.rotation.y = time * 2.8;
    const strobeOn = Math.sin(time * 4.5) > 0.72;
    this.mastStrobe.visible = strobeOn;

    // Update searchlight & volumetric cone visibility
    const spotLevel = this.searchlightOn ? 1.0 : 0.0;
    this.spotLight.intensity = 320 * spotLevel;
    this.searchBulb.visible = this.searchlightOn;
    this.volTime.value = time;
    this.volIntensity.value = this.searchlightOn && this.volumetricEnabled ? 1.0 : 0.0;
    this.volumetricCone.visible = this.searchlightOn && this.volumetricEnabled;

    // Export world-space light anchors for ocean shader & particle spawners
    this.spotLight.getWorldPosition(this.spotWorldPos);
    this.spotTarget.getWorldPosition(this._tmpVec);
    this.spotWorldDir.subVectors(this._tmpVec, this.spotWorldPos).normalize();

    this.sternLeftWorld.copy(this._sternLocalL).applyMatrix4(this.group.matrixWorld);
    this.sternRightWorld.copy(this._sternLocalR).applyMatrix4(this.group.matrixWorld);
    this.exhaustWorldPos.set(0, 5.25, 1.75).applyMatrix4(this.group.matrixWorld);
    this.bowWorldPos.set(0, 1.1, -6.5).applyMatrix4(this.group.matrixWorld);

    // Update real forward vector in XZ for wakes
    this.forward.set(-Math.sin(this.heading), 0, -Math.cos(this.heading)).normalize();
  }
}
