import * as THREE from 'three/webgpu';
import { pass, uv, vec4, length, smoothstep, float, mix } from 'three/tsl';
import { bloom } from 'three/addons/tsl/display/BloomNode.js';

import { sampleOceanCPU } from './oceanSpectrum.js';
import { WakeSystem } from './wakeSystem.js';
import {
  createOceanGeometry,
  createOceanUniforms,
  createOceanMaterial,
} from './oceanMaterial.js';
import { StormTugboat } from './boat.js';
import { StormWorld } from './world.js';
import { StormWeather } from './weather.js';
import { StormAudioEngine } from './audio.js';
import { SettingsManager } from './settings.js';

const loaderEl = document.getElementById('loader');
const loaderStatusEl = document.getElementById('loader-status');
const loaderErrorEl = document.getElementById('loader-error');
const backendBadgeEl = document.getElementById('backend-badge');
const hudRootEl = document.getElementById('hud-root');
const hudRevealEl = document.getElementById('hud-reveal');
const toastEl = document.getElementById('toast');

const statFpsEl = document.getElementById('stat-fps');
const statMsEl = document.getElementById('stat-ms');
const statTrisEl = document.getElementById('stat-tris');
const statSpeedEl = document.getElementById('stat-speed');
const statHeadingEl = document.getElementById('stat-heading');
const statBuoyEl = document.getElementById('stat-buoy');

let toastTimer = null;
function showToast(msg) {
  toastEl.textContent = msg;
  toastEl.classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => toastEl.classList.remove('show'), 2600);
}

async function boot() {
  try {
    loaderStatusEl.textContent = 'Menginisialisasi Three.js WebGPURenderer...';

    const container = document.getElementById('canvas-container');
    const renderer = new THREE.WebGPURenderer({
      antialias: true,
      alpha: false,
      powerPreference: 'high-performance',
    });
    renderer.setSize(window.innerWidth, window.innerHeight);
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.08;
    container.appendChild(renderer.domElement);

    await renderer.init();

    const isWebGPU = renderer.backend?.isWebGPUBackend === true;
    backendBadgeEl.textContent = isWebGPU ? 'WEBGPU · TSL' : 'WEBGL2 FALLBACK';
    if (!isWebGPU) {
      backendBadgeEl.classList.add('fallback');
    }

    loaderStatusEl.textContent = 'Membangun spektrum ombak badai & shader TSL...';

    // Scene & Camera
    const scene = new THREE.Scene();
    scene.background = new THREE.Color('#060b11');

    const camera = new THREE.PerspectiveCamera(
      54,
      window.innerWidth / window.innerHeight,
      0.35,
      4600
    );

    // Subtle stormy ambient & sky key illumination for boat / buoys / lighthouse
    const hemiLight = new THREE.HemisphereLight(0x6e87a1, 0x0b1622, 1.35);
    scene.add(hemiLight);

    const moonKey = new THREE.DirectionalLight(0xaec8e0, 1.45);
    moonKey.position.set(160, 140, -340);
    scene.add(moonKey);

    // Core subsystems
    const audio = new StormAudioEngine();
    const wakeSystem = new WakeSystem();
    const oceanUniforms = createOceanUniforms(wakeSystem.texture);
    const oceanMaterial = createOceanMaterial(oceanUniforms);
    const oceanMesh = new THREE.Mesh(createOceanGeometry('high'), oceanMaterial);
    oceanMesh.frustumCulled = false;
    scene.add(oceanMesh);

    const world = new StormWorld(scene, oceanUniforms);
    const boat = new StormTugboat(scene);
    const weather = new StormWeather(scene, oceanUniforms, audio);

    // Post-Processing: HDR Bloom + subtle cinematic storm vignette
    // (PostProcessing in three@0.175.0 applies ACESFilmicToneMapping + sRGB automatically)
    const postProcessing = new THREE.PostProcessing(renderer);
    const scenePass = pass(scene, camera);
    const sceneColor = scenePass.getTextureNode('output');
    const bloomPass = bloom(sceneColor, 0.42, 0.55, 0.78);

    const distFromCenter = length(uv().sub(0.5));
    const vignette = float(1.0).sub(smoothstep(float(0.28), float(0.86), distFromCenter));
    const vigMul = mix(float(0.76), float(1.0), vignette);

    postProcessing.outputNode = vec4(sceneColor.rgb.add(bloomPass.rgb).mul(vigMul), 1.0);

    // Track current ocean mesh preset to avoid rebuilding unnecessarily
    let currentOceanMeshPreset = 'high';

    const updatePixelRatio = (renderScale) => {
      const baseDpr = Math.min(window.devicePixelRatio || 1, 2);
      renderer.setPixelRatio(Math.max(0.5, Math.min(2.2, baseDpr * renderScale)));
      renderer.setSize(window.innerWidth, window.innerHeight);
    };

    const applySettings = (s, changedKey) => {
      if (changedKey === 'init' || changedKey === 'preset' || changedKey === 'renderScale') {
        updatePixelRatio(s.renderScale);
      }

      if (s.oceanMesh !== currentOceanMeshPreset) {
        const nextGeom = createOceanGeometry(s.oceanMesh);
        oceanMesh.geometry.dispose();
        oceanMesh.geometry = nextGeom;
        currentOceanMeshPreset = s.oceanMesh;
      }

      oceanUniforms.uMicroOctaves.value = s.microOctaves;
      oceanUniforms.uFoamQuality.value =
        s.foamQuality === 'low' ? 0.0 : s.foamQuality === 'medium' ? 1.0 : 2.0;
      oceanUniforms.uDynamicLightsScale.value = s.dynamicLights ? s.dynamicLightsIntensity : 0.0;
      oceanUniforms.uWaveScale.value = s.waveScale;

      boat.setVolumetricEnabled(s.volumetric);
      weather.setParticleLevel(s.particles);
      weather.setLightningFrequency(s.lightningFreq);

      if (bloomPass.strength && typeof bloomPass.strength.value === 'number') {
        bloomPass.strength.value = s.bloomStrength;
      }
      renderer.toneMappingExposure = s.exposure;

      // Refresh triangle count stat
      const tris = oceanMesh.geometry.index
        ? Math.round(oceanMesh.geometry.index.count / 3)
        : 0;
      statTrisEl.textContent = `${(tris / 1000).toFixed(0)}k`;
    };

    const settingsMgr = new SettingsManager(applySettings, () => {
      weather.triggerLightning(boat.position, boat.forward);
    });
    applySettings(settingsMgr.settings, 'init');

    // =========================================================================
    // Camera Controls (Smooth Damped Orbit Chase + Wave-Surface Clearance)
    // =========================================================================
    const camState = {
      yaw: 0.24,           // slightly starboard aft dramatic 3/4 view
      pitch: 0.26,         // low heroic storm wave horizon angle
      distance: 28.0,
      targetYaw: 0.24,
      targetPitch: 0.26,
      targetDist: 28.0,
      dragging: false,
      lastX: 0,
      lastY: 0,
      lastDragTime: -10,
      smoothY: 8.5,
    };

    const dom = renderer.domElement;
    dom.addEventListener('pointerdown', (e) => {
      if (e.button !== 0 && e.pointerType === 'mouse') return;
      camState.dragging = true;
      camState.lastX = e.clientX;
      camState.lastY = e.clientY;
      camState.lastDragTime = performance.now() * 0.001;
      dom.setPointerCapture?.(e.pointerId);
    });
    dom.addEventListener('pointermove', (e) => {
      if (!camState.dragging) return;
      const dx = e.clientX - camState.lastX;
      const dy = e.clientY - camState.lastY;
      camState.lastX = e.clientX;
      camState.lastY = e.clientY;
      camState.targetYaw -= dx * 0.0055;
      camState.targetPitch = THREE.MathUtils.clamp(camState.targetPitch + dy * 0.0045, 0.04, 1.18);
      camState.lastDragTime = performance.now() * 0.001;
    });
    const endDrag = () => { camState.dragging = false; };
    dom.addEventListener('pointerup', endDrag);
    dom.addEventListener('pointercancel', endDrag);
    dom.addEventListener('wheel', (e) => {
      e.preventDefault();
      camState.targetDist = THREE.MathUtils.clamp(
        camState.targetDist + e.deltaY * 0.032,
        11.0,
        65.0
      );
    }, { passive: false });

    // =========================================================================
    // Keyboard & Action Bar Controls
    // =========================================================================
    const input = { forward: false, back: false, left: false, right: false };
    const btnAutopilot = document.getElementById('btn-autopilot');
    const btnAudio = document.getElementById('btn-audio');
    const audioLabelEl = document.getElementById('audio-label');

    const syncAutopilotBtn = () => {
      btnAutopilot.classList.toggle('active', boat.autopilot);
    };

    const toggleHud = () => {
      const hidden = hudRootEl.classList.toggle('hud-hidden');
      hudRevealEl.classList.toggle('visible', hidden);
    };

    const toggleAudio = () => {
      const on = audio.toggle();
      btnAudio.classList.toggle('active', on);
      audioLabelEl.textContent = on ? 'Suara ON' : 'Suara';
      showToast(on ? 'Suara badai aktif' : 'Suara badai senyap');
    };

    document.getElementById('btn-settings').addEventListener('click', () => settingsMgr.toggle());
    document.getElementById('btn-lightning').addEventListener('click', () => {
      weather.triggerLightning(boat.position, boat.forward);
    });
    btnAutopilot.addEventListener('click', () => {
      boat.setAutopilot(!boat.autopilot);
      syncAutopilotBtn();
      showToast(boat.autopilot ? 'Autopilot aktif mengikuti pelampung' : 'Kemudi manual aktif (WASD)');
    });
    btnAudio.addEventListener('click', toggleAudio);
    document.getElementById('btn-hud').addEventListener('click', toggleHud);
    hudRevealEl.addEventListener('click', toggleHud);

    window.addEventListener('keydown', (e) => {
      const code = e.code;
      if (code === 'KeyW' || code === 'ArrowUp') { input.forward = true; syncAutopilotBtn(); }
      if (code === 'KeyS' || code === 'ArrowDown') { input.back = true; syncAutopilotBtn(); }
      if (code === 'KeyA' || code === 'ArrowLeft') { input.left = true; syncAutopilotBtn(); }
      if (code === 'KeyD' || code === 'ArrowRight') { input.right = true; syncAutopilotBtn(); }
      if (code === 'KeyL') {
        const on = boat.toggleSearchlight();
        showToast(on ? 'Lampu sorot menyala' : 'Lampu sorot dimatikan');
      }
      if (code === 'KeyK') {
        weather.triggerLightning(boat.position, boat.forward);
      }
      if (code === 'KeyP') {
        boat.setAutopilot(!boat.autopilot);
        syncAutopilotBtn();
        showToast(boat.autopilot ? 'Autopilot aktif' : 'Kemudi manual aktif');
      }
      if (code === 'KeyM') {
        toggleAudio();
      }
      if (code === 'KeyH') {
        toggleHud();
      }
      if (code === 'KeyG') {
        settingsMgr.toggle();
      }
      if (code === 'KeyF') {
        if (!audio.enabled) toggleAudio();
        audio.playFoghorn();
        showToast('Klakson kabut kapal dibunyikan');
      }
    });

    window.addEventListener('keyup', (e) => {
      const code = e.code;
      if (code === 'KeyW' || code === 'ArrowUp') input.forward = false;
      if (code === 'KeyS' || code === 'ArrowDown') input.back = false;
      if (code === 'KeyA' || code === 'ArrowLeft') input.left = false;
      if (code === 'KeyD' || code === 'ArrowRight') input.right = false;
    });

    window.addEventListener('resize', () => {
      camera.aspect = window.innerWidth / window.innerHeight;
      camera.updateProjectionMatrix();
      updatePixelRatio(settingsMgr.settings.renderScale);
    });

    // Place camera at initial dramatic chase shot
    const camLookTarget = new THREE.Vector3();
    const camWaveSample = { height: 0, normal: { x: 0, y: 1, z: 0 }, velocity: { x: 0, y: 0, z: 0 }, jacobian: 1, dispX: 0, dispZ: 0 };

    // Fade out splash loader once first frame renders
    loaderStatusEl.textContent = 'Siap berlayar!';
    let simTime = 0;
    let lastNow = performance.now();
    let fpsAccum = 0;
    let fpsFrames = 0;
    let firstFrameDone = false;

    const animate = (now) => {
      const dt = Math.min((now - lastNow) * 0.001, 0.05);
      lastNow = now;
      simTime += dt;

      const s = settingsMgr.settings;
      const waveScale = s.waveScale;

      // 1. Update Tugboat physics & autopilot toward active marine buoy
      const activeBuoy = world.getActiveBuoy();
      const targetPos = activeBuoy ? { x: activeBuoy.baseX, z: activeBuoy.baseZ } : null;
      const prevAuto = boat.autopilot;
      boat.update(dt, simTime, waveScale, input, targetPos, world.rockColliders);
      if (prevAuto !== boat.autopilot) syncAutopilotBtn();

      // 2. Update Persistent Toroidal Boat Wake Field
      wakeSystem.update(dt, boat, s.foamQuality);

      // 3. Smooth third-person orbit chase camera + lazy follow + wave clearance
      const sinceDrag = now * 0.001 - camState.lastDragTime;
      if (!camState.dragging && sinceDrag > 2.8) {
        // Gentle follow slightly off starboard aft so searchlight & bow stay heroic
        const desiredYaw = boat.heading + 0.22;
        let diff = desiredYaw - camState.targetYaw;
        while (diff > Math.PI) diff -= Math.PI * 2;
        while (diff < -Math.PI) diff += Math.PI * 2;
        camState.targetYaw += diff * Math.min(1, dt * 1.15);
      }

      const damp = Math.min(1, dt * 6.5);
      camState.yaw += (camState.targetYaw - camState.yaw) * damp;
      camState.pitch += (camState.targetPitch - camState.pitch) * damp;
      camState.distance += (camState.targetDist - camState.distance) * damp;

      const horiz = Math.cos(camState.pitch) * camState.distance;
      const desiredCamX = boat.position.x + Math.sin(camState.yaw) * horiz;
      const desiredCamZ = boat.position.z + Math.cos(camState.yaw) * horiz;
      const desiredCamY = boat.position.y + 3.0 + Math.sin(camState.pitch) * camState.distance;

      // Wave-surface clearance clamp so swells roll under the lens without clipping underwater
      const cw = sampleOceanCPU(desiredCamX, desiredCamZ, simTime, waveScale, camWaveSample);
      const minCamY = cw.height + 1.45;
      const safeY = Math.max(desiredCamY, minCamY);
      camState.smoothY += (safeY - camState.smoothY) * Math.min(1, dt * 10.0);
      camera.position.set(desiredCamX, Math.max(camState.smoothY, cw.height + 1.15), desiredCamZ);

      camLookTarget.set(
        boat.position.x + boat.forward.x * 5.2,
        boat.position.y + 2.4,
        boat.position.z + boat.forward.z * 5.2
      );
      camera.lookAt(camLookTarget);

      // 4. Center concentric ocean radial mesh on camera XZ (exact world coord via uGridCenterXZ)
      oceanMesh.position.set(camera.position.x, 0, camera.position.z);
      oceanUniforms.uGridCenterXZ.value.set(camera.position.x, camera.position.z);
      oceanUniforms.uTime.value = simTime;
      oceanUniforms.uBoatPos.value.copy(boat.position);
      oceanUniforms.uBoatForward.value.copy(boat.forward);
      oceanUniforms.uBoatSpeed.value = boat.speed;
      oceanUniforms.uSpotPos.value.copy(boat.spotWorldPos);
      oceanUniforms.uSpotDir.value.copy(boat.spotWorldDir);
      oceanUniforms.uSpotIntensity.value = boat.searchlightOn ? 1.0 : 0.0;
      oceanUniforms.uSternLightL.value.copy(boat.sternLeftWorld);
      oceanUniforms.uSternLightR.value.copy(boat.sternRightWorld);

      // 5. Update World (sky dome, lighthouse sweep, bobbing buoys, rock surf uniforms)
      world.update(dt, simTime, waveScale, camera, boat.position, (reached, next) => {
        audio.playWaypointChime();
        showToast(`Pelampung ${reached.label} dilewati — menuju Buoy ${next.label}`);
      });

      // 6. Update Weather (lightning bolt, GPU rain, dynamic bow spray)
      weather.update(dt, simTime, camera, boat);

      // 7. Update Procedural Storm Audio
      audio.update(simTime, boat.speed, boat.throttle, waveScale, boat.bowSlamIntensity);

      // 8. Render via PostProcessing (Bloom + Vignette + ACES) or direct WebGPU fast path
      if (s.postProcessing) {
        postProcessing.render();
      } else {
        renderer.render(scene, camera);
      }

      if (!firstFrameDone) {
        firstFrameDone = true;
        setTimeout(() => loaderEl.classList.add('hidden'), 180);
      }

      // 9. Update HUD telemetry (~4 times/sec)
      fpsAccum += dt;
      fpsFrames++;
      if (fpsAccum >= 0.25) {
        const fps = Math.round(fpsFrames / fpsAccum);
        const ms = (fpsAccum / fpsFrames) * 1000;
        statFpsEl.textContent = `${fps} FPS`;
        statMsEl.textContent = `${ms.toFixed(1)} ms`;
        fpsAccum = 0;
        fpsFrames = 0;

        const knots = Math.abs(boat.speed) * 1.94384;
        statSpeedEl.textContent = `${knots.toFixed(1)} kn`;

        let deg = Math.round(((-boat.heading * 180) / Math.PI) % 360);
        if (deg < 0) deg += 360;
        statHeadingEl.textContent = `${String(deg).padStart(3, '0')}°`;

        if (activeBuoy) {
          const dBuoy = Math.hypot(activeBuoy.baseX - boat.position.x, activeBuoy.baseZ - boat.position.z);
          statBuoyEl.textContent = `${Math.round(dBuoy)} m`;
        }
      }
    };

    renderer.setAnimationLoop(animate);
  } catch (err) {
    console.error('[StormOceanWebGPU] Init failed:', err);
    loaderStatusEl.textContent = 'Gagal menginisialisasi WebGPU Ocean Engine';
    loaderErrorEl.style.display = 'block';
    loaderErrorEl.textContent = String(err?.stack || err);
  }
}

boot();
