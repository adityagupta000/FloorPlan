"use client";

import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { createAssemblyCameraTour, sampleAssemblyCameraTour, type AssemblyCameraTour } from "@/lib/assembly-camera";
import { createStudioLighting } from "@/lib/viewer-lighting";
import { HostedOpening, Job, semanticPalette } from "@/lib/jobs";
import {
  ASSEMBLY_SURFACE_FADE_SECONDS,
  ASSEMBLY_CHAPTERS,
  advanceAssemblyTime,
  updateAssemblySurface,
  assemblyParticleVisibility,
  assemblyFragmentColor,
  assemblyRoleFromValue,
  AssemblyTargets,
  assemblySurfaceProgress,
  buildAssemblyTargets,
  createAssemblyParticleMaterial,
  createAssemblyPoseScratch,
  selectAssemblyProfile,
  updateAssemblyParticlePose,
} from "@/lib/assembly-reveal";

type ViewMode = "perspective" | "top" | "front";

type Runtime = {
  renderer: THREE.WebGLRenderer;
  scene: THREE.Scene;
  camera: THREE.PerspectiveCamera | THREE.OrthographicCamera;
  controls: OrbitControls;
  gltfScene: THREE.Group | null;
  indicators: THREE.Group;
  box: THREE.Box3;
  reveal: AssemblyReveal | null;
  skipReveal: (() => void) | null;
  replayReveal: (() => void) | null;
  cameraTour: AssemblyCameraTour | null;
};

type AssemblyReveal = {
  group: THREE.InstancedMesh;
  targets: AssemblyTargets;
  started: number;
  duration: number;
  gltfScene: THREE.Group;
  matrix: THREE.Matrix4;
  solidMeshes: THREE.Mesh[];
  frameIntervals: Float32Array;
  frameIndex: number;
  qualityCount: number;
  particleIndices: Uint32Array;
  qualityChanges: number;
  qualityLocked: boolean;
  previousFrame: number;
  completed: boolean;
  seek: (progress: number) => void;
  update: (now: number, seekFrame?: boolean) => void;
  finish: () => void;
  dispose: () => void;
};

function disposeObject(obj: THREE.Object3D) {
  obj.traverse((object) => {
    if (object instanceof THREE.Mesh) {
      object.geometry.dispose();
      for (const material of [object.material].flat()) material.dispose();
    }
  });
}

function createIndicators(openings: HostedOpening[], job: Job, view: ViewMode) {
  const indicators = new THREE.Group();
  indicators.name = "semantic-indicators";
  const scale = job.scale_m_per_px;
  for (const opening of openings) {
    if (opening.kind === "window" && view === "top") continue;
    const overlayDepth =
      opening.kind === "window"
        ? Math.max(0.025, Math.min(opening.depth_px * scale, 0.06))
        : opening.depth_px * scale;
    const indicator = new THREE.Mesh(
      new THREE.BoxGeometry(opening.width_px * scale, 0.008, overlayDepth),
      new THREE.MeshBasicMaterial({
        color:
          opening.kind === "door"
            ? semanticPalette.door
            : semanticPalette.window,
      }),
    );
    indicator.name =
      opening.kind === "door" ? "door-indicator" : "window-indicator";
    indicator.rotation.y = -Math.atan2(opening.axis[1], opening.axis[0]);
    indicator.position.set(
      opening.center[0] * scale,
      opening.kind === "door"
        ? 0.004
        : job.vertical_dimensions.wall_height + 0.004,
      opening.center[1] * scale,
    );
    indicators.add(indicator);
  }
  return indicators;
}

function applyPresentation(
  runtime: Runtime,
  node: HTMLDivElement,
  view: ViewMode,
  selectedOpening: string,
  openings: HostedOpening[],
  job: Job,
  dark: boolean,
) {
  runtime.cameraTour = null;
  node.dataset.cameraMotion = "manual";
  runtime.scene.background = new THREE.Color(
    dark ? semanticPalette.background.dark : semanticPalette.background.light,
  );
  const oldIndicators = runtime.indicators;
  runtime.scene.remove(oldIndicators);
  disposeObject(oldIndicators);
  runtime.indicators = createIndicators(openings, job, view);
  runtime.scene.add(runtime.indicators);
  runtime.indicators.visible = !runtime.reveal || runtime.reveal.completed;

  const box = runtime.box;
  const center = box.getCenter(new THREE.Vector3());
  const size = box.getSize(new THREE.Vector3());
  const radius = Math.max(size.length(), 0.001);
  let cameraTarget = center;
  runtime.controls.dispose();

  let camera: THREE.PerspectiveCamera | THREE.OrthographicCamera;
  let controls: OrbitControls;
  if (view === "top") {
    const aspect = node.clientWidth / Math.max(node.clientHeight, 1);
    const half = radius * 0.56;
    camera = new THREE.OrthographicCamera(
      -half * aspect,
      half * aspect,
      half,
      -half,
      radius / 1000,
      radius * 20,
    );
    camera.position.set(center.x, center.y + radius * 1.4, center.z);
    camera.up.set(0, 0, -1);
    camera.lookAt(center);
    controls = new OrbitControls(camera, runtime.renderer.domElement);
    controls.enableRotate = false;
  } else if (view === "front") {
    const aspect = node.clientWidth / Math.max(node.clientHeight, 1);
    const scale = job.scale_m_per_px;
    const selected = openings.find(
      (opening) => opening.opening_id === selectedOpening,
    );
    let half = radius * 0.58;
    let openingCenter = center;
    if (selected) {
      const dimensions = job.vertical_dimensions;
      const overrides = job.opening_overrides[selected.opening_id] || {};
      const bottom =
        selected.kind === "window"
          ? (overrides.window_sill_height ?? dimensions.window_sill_height)
          : 0;
      const top =
        selected.kind === "door"
          ? (overrides.door_head_height ?? dimensions.door_head_height)
          : (overrides.window_head_height ?? dimensions.window_head_height);
      const openingWidth = selected.width_px * scale;
      const openingHeight = top - bottom;
      half =
        Math.max(openingHeight, openingWidth / Math.max(aspect, 0.01)) * 0.7;
      openingCenter = new THREE.Vector3(
        selected.center[0] * scale,
        (bottom + top) / 2,
        selected.center[1] * scale,
      );
    }
    cameraTarget = openingCenter;
    camera = new THREE.OrthographicCamera(
      -half * aspect,
      half * aspect,
      half,
      -half,
      radius / 1000,
      radius * 20,
    );
    const tangent = selected
      ? new THREE.Vector3(selected.axis[0], 0, selected.axis[1]).normalize()
      : new THREE.Vector3(1, 0, 0);
    const normal = new THREE.Vector3(-tangent.z, 0, tangent.x).normalize();
    const wallDepth = selected ? selected.depth_px * scale : 0;
    if (selected) {
      const projections = [
        box.min.x * normal.x + box.min.z * normal.z,
        box.min.x * normal.x + box.max.z * normal.z,
        box.max.x * normal.x + box.min.z * normal.z,
        box.max.x * normal.x + box.max.z * normal.z,
      ];
      const centerProjection =
        openingCenter.x * normal.x + openingCenter.z * normal.z;
      if (
        centerProjection - Math.min(...projections) <
        Math.max(...projections) - centerProjection
      )
        normal.negate();
    }
    const offset = selected ? Math.max(wallDepth * 0.25, 0.05) : 0;
    const distance = selected ? wallDepth / 2 + offset : radius * 1.5;
    camera.position.copy(openingCenter).add(normal.multiplyScalar(distance));
    camera.far = selected ? offset + wallDepth + 0.01 : radius * 20;
    camera.updateProjectionMatrix();
    camera.up.set(0, 1, 0);
    camera.lookAt(openingCenter);
    controls = new OrbitControls(camera, runtime.renderer.domElement);
    controls.enableRotate = false;
  } else {
    const aspect = node.clientWidth / Math.max(node.clientHeight, 1);
    camera = new THREE.PerspectiveCamera(42, aspect, radius / 1000, radius * 20);
    camera.position
      .copy(center)
      .add(new THREE.Vector3(0.85, 0.9, 1).multiplyScalar(radius * Math.max(1, 1 / aspect)));
    camera.lookAt(center);
    controls = new OrbitControls(camera, runtime.renderer.domElement);
    controls.enableRotate = true;
  }

  runtime.camera = camera;
  runtime.controls = controls;
  runtime.controls.enableDamping = true;
  runtime.controls.dampingFactor = 0.08;
  runtime.controls.rotateSpeed = 0.7;
  runtime.controls.zoomSpeed = 0.8;
  runtime.controls.screenSpacePanning = true;
  runtime.controls.target.copy(cameraTarget);
  runtime.controls.update();
}

export function Model3DViewer({
  url,
  identity,
  openings,
  job,
}: {
  url: string;
  identity: string;
  openings: HostedOpening[];
  job: Job;
}) {
  const host = useRef<HTMLDivElement>(null);
  const runtimeRef = useRef<Runtime | null>(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(true);
  const [revealPlaying, setRevealPlaying] = useState(false);
  const [paused, setPaused] = useState(false);
  const [timelineReady, setTimelineReady] = useState(false);
  const [speed, setSpeed] = useState(1.25);
  const [assemblyStatus, setAssemblyStatus] = useState({ progress: 0, elapsed: 0 });
  const playback = useRef({ paused, speed });
  playback.current = { paused, speed };
  const [view, setView] = useState<ViewMode>("perspective");
  const [dark, setDark] = useState(false);
  const [selectedOpening, setSelectedOpening] = useState(
    openings[0]?.opening_id || "",
  );
  const presentation = useRef({ view, selectedOpening, openings, job, dark });
  presentation.current = { view, selectedOpening, openings, job, dark };

  useEffect(() => {
    if (!openings.some((opening) => opening.opening_id === selectedOpening))
      setSelectedOpening(openings[0]?.opening_id || "");
  }, [openings, selectedOpening]);

  useEffect(() => {
    const root = document.documentElement;
    const update = () => setDark(root.classList.contains("dark"));
    update();
    const observer = new MutationObserver(update);
    observer.observe(root, { attributes: true, attributeFilter: ["class"] });
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    const runtime = runtimeRef.current;
    if (!runtime) return;
    runtime.scene.background = new THREE.Color(
      dark ? semanticPalette.background.dark : semanticPalette.background.light,
    );
  }, [dark]);

  useEffect(() => {
    const runtime = runtimeRef.current;
    const node = host.current;
    if (!runtime || !node) return;
    applyPresentation(
      runtime,
      node,
      view,
      selectedOpening,
      openings,
      job,
      dark,
    );
  }, [view, selectedOpening, openings, job, dark]);

  useEffect(() => {
    const node = host.current;
    if (!node) return;
    node.setAttribute("aria-busy", "true");
    setError("");
    setLoading(true);
    setRevealPlaying(false);
    setTimelineReady(false);

    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true });
    } catch {
      setLoading(false);
      setError(
        "3D preview unavailable on this device. The model can still be downloaded.",
      );
      return;
    }
    renderer.localClippingEnabled = true;
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.05;
    const viewportArea = node.clientWidth * node.clientHeight;
    const deviceMemory = (
      navigator as Navigator & { deviceMemory?: number }
    ).deviceMemory;
    const profile = selectAssemblyProfile({
      hardwareConcurrency: navigator.hardwareConcurrency,
      deviceMemory,
      viewportArea,
      devicePixelRatio: window.devicePixelRatio,
    });
    renderer.setPixelRatio(profile.pixelRatio);

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(
      presentation.current.dark
        ? semanticPalette.background.dark
        : semanticPalette.background.light,
    );
    const camera = new THREE.PerspectiveCamera(42, 1, 0.01, 10000);
    let controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.screenSpacePanning = true;
    controls.mouseButtons.LEFT = THREE.MOUSE.ROTATE;
    controls.mouseButtons.RIGHT = THREE.MOUSE.PAN;
    controls.touches.ONE = THREE.TOUCH.ROTATE;
    controls.touches.TWO = THREE.TOUCH.DOLLY_PAN;
    node.appendChild(renderer.domElement);
    const fullscreenExitButton = document.createElement("button");
    fullscreenExitButton.type = "button";
    fullscreenExitButton.className = "viewer-fullscreen-exit";
    fullscreenExitButton.textContent = "Exit fullscreen";
    fullscreenExitButton.setAttribute("aria-label", "Exit fullscreen");
    const exitFullscreen = () => {
      if (document.fullscreenElement === node) {
        void document
          .exitFullscreen()
          .catch(() => setError("Could not exit fullscreen"));
      }
    };
    fullscreenExitButton.addEventListener("click", exitFullscreen);
    node.appendChild(fullscreenExitButton);

    const runtime: Runtime = {
      renderer,
      scene,
      camera,
      controls,
      gltfScene: null,
      indicators: new THREE.Group(),
      box: new THREE.Box3(),
      reveal: null,
      skipReveal: null,
      replayReveal: null,
      cameraTour: null,
    };
    runtimeRef.current = runtime;
    // Capture before OrbitControls handles input, so the tour cannot fight a gesture.
    const takeCameraControl = () => {
      runtime.cameraTour = null;
      node.dataset.cameraMotion = "manual";
    };
    renderer.domElement.addEventListener("pointerdown", takeCameraControl, true);
    renderer.domElement.addEventListener("wheel", takeCameraControl, { capture: true, passive: true });
    renderer.domElement.addEventListener("keydown", takeCameraControl, true);

    let active = true;
    const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");

    new GLTFLoader().load(
      url,
      (gltf) => {
        if (!active) {
          disposeObject(gltf.scene);
          return;
        }
        gltf.scene.traverse((object) => {
          if (!(object instanceof THREE.Mesh)) return;
          const name = object.name.toLowerCase();
          let color: THREE.ColorRepresentation = semanticPalette.wall;
          if (name.includes("window")) color = semanticPalette.window;
          else if (name.includes("door")) color = semanticPalette.door;
          else if (name.includes("floor")) color = semanticPalette.floor;
          for (const material of [object.material].flat()) material.dispose();
          object.material = new THREE.MeshStandardMaterial({
            color,
            roughness: name.includes("window") ? 0.26 : name.includes("floor") ? 0.7 : 0.86,
            metalness: 0,
            vertexColors: false,
            flatShading: true,
            side: THREE.DoubleSide,
            clipShadows: true,
          });
        });

        scene.add(gltf.scene);
        runtime.gltfScene = gltf.scene;
        runtime.box = new THREE.Box3().setFromObject(gltf.scene);
        const { studio } = createStudioLighting(runtime.box);
        scene.add(studio);
        applyPresentation(
          runtime,
          node,
          presentation.current.view,
          presentation.current.selectedOpening,
          presentation.current.openings,
          presentation.current.job,
          presentation.current.dark,
        );

        const startReveal = () => {
          if (runtime.reveal) {
            if (reducedMotion.matches) { runtime.reveal.finish(); return; }
            runtime.reveal.seek(0);
            playback.current.paused = false;
            setPaused(false);
            runtime.cameraTour = runtime.camera instanceof THREE.PerspectiveCamera
              ? createAssemblyCameraTour(runtime.camera.position, runtime.controls.target, runtime.box)
              : null;
            node.dataset.cameraMotion = runtime.cameraTour ? "guided" : "manual";
            return;
          }
          setPaused(false);
          playback.current.paused = false;
          setAssemblyStatus({ progress: 0, elapsed: 0 });
          const targets = buildAssemblyTargets(
            gltf.scene,
            profile.fragmentCount,
          );
          node.dataset.particleCount = String(targets.count);
          node.dataset.samplingSetupMs = targets.setupMs.toFixed(3);
          node.dataset.profile = profile.lightweight ? "lightweight" : "normal";
          node.dataset.fragmentBudget = String(profile.fragmentCount);
          node.dataset.pixelRatio = profile.pixelRatio.toFixed(2);
          node.dataset.frameQualityLocked = "false";
          if (!targets.count || reducedMotion.matches) {
            gltf.scene.visible = true;
            runtime.indicators.visible = true;
            gltf.scene.traverse((object) => {
              if (!(object instanceof THREE.Mesh)) return;
              object.visible = true;
              for (const material of [object.material].flat()) {
                material.clippingPlanes = [];
                material.depthWrite = true;
                material.transparent = false;
                material.opacity = 1;
              }
            });
            setRevealPlaying(false);
            setAssemblyStatus({ progress: 1, elapsed: targets.duration });
            return;
          }

          runtime.cameraTour = runtime.camera instanceof THREE.PerspectiveCamera
            ? createAssemblyCameraTour(runtime.camera.position, runtime.controls.target, runtime.box)
            : null;
          node.dataset.cameraMotion = runtime.cameraTour ? "guided" : "manual";
          gltf.scene.visible = true;
          gltf.scene.traverse((object) => {
            if (!(object instanceof THREE.Mesh)) return;
            object.visible = false;
            for (const material of [object.material].flat()) {
              material.transparent = true;
              material.opacity = 0;
              material.depthWrite = false;
            }
          });
          node.dataset.visibleMeshCount = "0";
          runtime.indicators.visible = false;

          const cubeSize = targets.cubeSize;
          const geometry = new THREE.BoxGeometry(cubeSize, cubeSize, cubeSize);
          const material = createAssemblyParticleMaterial();
          const particles = new THREE.InstancedMesh(
            geometry,
            material,
            targets.count,
          );
          particles.count = targets.count;
          particles.name = "assembly-reveal-cubes";
          particles.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
          particles.frustumCulled = false;
          for (let i = 0; i < targets.count; i++) {
            const role = targets.roles[i];
            particles.setColorAt(
              i,
              assemblyFragmentColor(assemblyRoleFromValue(role)),
            );
          }
          particles.instanceColor!.needsUpdate = true;
          scene.add(particles);

          const matrix = new THREE.Matrix4();
          const poseScratch = createAssemblyPoseScratch();
          const solidMeshes = targets.sourceMeshes;
          const surfaceProgressByMesh = new Float32Array(solidMeshes.length);
          const firstArrival = new Float32Array(solidMeshes.length).fill(Infinity);
          for (let i = 0; i < targets.count; i++) {
            const meshIndex = targets.meshIndices[i];
            firstArrival[meshIndex] = Math.min(firstArrival[meshIndex], targets.delays[i] + targets.durations[i]);
          }
          const formation = solidMeshes.map((mesh) => {
            const bounds = new THREE.Box3().setFromObject(mesh);
            const floor = mesh.name.toLowerCase().includes("floor");
            const plane = new THREE.Plane(new THREE.Vector3(floor ? -1 : 0, floor ? 0 : -1, 0), 0);
            for (const material of [mesh.material].flat()) material.clippingPlanes = [plane];
            return { plane, min: floor ? bounds.min.x : bounds.min.y, max: floor ? bounds.max.x : bounds.max.y };
          });
          const particleIndices = new Uint32Array(targets.count);
          for (let i = 0; i < targets.count; i++) particleIndices[i] = i;
          const frameIntervals = new Float32Array(60);
          const duration = targets.duration;
          let finished = false;
          let elapsed = 0;
          let lastStatusUpdate = 0;
          let visibleMeshCount = 0;

          const finish = () => {
            if (finished) return;
            finished = true;
            elapsed = duration;
            reveal.completed = true;
            takeCameraControl();
            gltf.scene.visible = true;
            gltf.scene.traverse((object) => {
              if (!(object instanceof THREE.Mesh)) return;
              object.visible = true;
              for (const material of [object.material].flat()) {
                material.clippingPlanes = [];
                material.transparent = false;
                material.opacity = 1;
                material.depthWrite = true;
              }
            });
            runtime.indicators.visible = true;
            // Keep the sampled assembly available for instant backwards scrubbing.
            particles.visible = false;

            node.dataset.gltfVisible = String(gltf.scene.visible);
            node.dataset.visibleMeshCount = String(
              solidMeshes.filter((mesh) => mesh.visible).length,
            );
            node.dataset.modelBounds =
              `${runtime.box.min.x},${runtime.box.min.y},${runtime.box.min.z};${runtime.box.max.x},${runtime.box.max.y},${runtime.box.max.z}`;
            setRevealPlaying(false);
            setPaused(false);
            setAssemblyStatus({ progress: 1, elapsed: duration });
          };

          const reveal: AssemblyReveal = {
            group: particles,
            targets,
            started: performance.now(),
            duration,
            gltfScene: gltf.scene,
            matrix,
            solidMeshes,
            particleIndices,
            frameIntervals,
            frameIndex: 0,
            qualityCount: targets.count,
            qualityChanges: 0,
            qualityLocked: false,
            previousFrame: performance.now(),
            completed: false,
            seek(progress) {
              if (!Number.isFinite(progress)) return;
              elapsed = THREE.MathUtils.clamp(progress, 0, 1) * duration;
              finished = false;
              reveal.completed = false;
              particles.visible = true;
              takeCameraControl();
              playback.current.paused = true;
              setPaused(true);
              setRevealPlaying(true);
              runtime.indicators.visible = false;
              visibleMeshCount = 0;
              for (let j = 0; j < solidMeshes.length; j++) {
                solidMeshes[j].visible = false;
                for (const material of [solidMeshes[j].material].flat()) {
                  material.clippingPlanes = [formation[j].plane];
                }
              }
              node.dataset.visibleMeshCount = "0";
              reveal.previousFrame = performance.now();
              reveal.frameIndex = 0;
              reveal.update(reveal.previousFrame, true);
            },
            update(now, seekFrame = false) {
              if (finished) return;
              const frameDelta =
                reveal.previousFrame > 0
                  ? (now - reveal.previousFrame) / 1000
                  : 1 / 60;
              reveal.previousFrame = now;
              if (!seekFrame) elapsed = advanceAssemblyTime(elapsed, frameDelta, playback.current.speed,
                playback.current.paused || document.hidden);
              if (seekFrame || now - lastStatusUpdate > 100) {
                setAssemblyStatus({ progress: Math.min(elapsed / duration, 1), elapsed });
                lastStatusUpdate = now;
              }
              if (!seekFrame && (playback.current.paused || document.hidden)) return;
              if (runtime.cameraTour) {
                const tour = sampleAssemblyCameraTour(runtime.cameraTour, elapsed / duration);
                runtime.camera.position.copy(tour.position);
                runtime.controls.target.copy(tour.target);
                runtime.camera.lookAt(tour.target);
                runtime.controls.update();
              }
              if (!seekFrame && frameDelta <= 0.1 && reveal.frameIndex < reveal.frameIntervals.length) {
                reveal.frameIntervals[reveal.frameIndex++] = frameDelta;
              }
              if (
                !seekFrame && reveal.frameIndex >= 60 &&
                elapsed >= 0.75 &&
                !reveal.qualityLocked
              ) {
                for (let sortA = 1; sortA < 60; sortA++) {
                  const value = reveal.frameIntervals[sortA];
                  let sortB = sortA - 1;
                  while (
                    sortB >= 0 &&
                    reveal.frameIntervals[sortB] > value
                  ) {
                    reveal.frameIntervals[sortB + 1] =
                      reveal.frameIntervals[sortB];
                    sortB--;
                  }
                  reveal.frameIntervals[sortB + 1] = value;
                }
                const p95 = reveal.frameIntervals[57] * 1000;
                const median =
                  ((reveal.frameIntervals[29] +
                    reveal.frameIntervals[30]) /
                    2) *
                  1000;
                let longest = 0;
                for (let frame = 0; frame < 60; frame++) {
                  longest = Math.max(
                    longest,
                    reveal.frameIntervals[frame] * 1000,
                  );
                }
                node.dataset.frameMedianMs = median.toFixed(1);
                node.dataset.frameLongestMs = longest.toFixed(1);
                node.dataset.frameP95Ms = p95.toFixed(1);
                const minimumCount = profile.lightweight ? 400 : 800;
                const reducedCount = Math.max(
                  minimumCount,
                  Math.floor(reveal.qualityCount * 0.7),
                );
                if (
                  p95 > 28 &&
                  reducedCount < reveal.qualityCount &&
                  reveal.qualityChanges < 3
                ) {
                  reveal.qualityCount = reducedCount;
                  reveal.qualityChanges++;
                  reveal.frameIndex = 0;
                  reveal.previousFrame = now;
                  particles.count = reveal.qualityCount;
                  for (let slot = 0; slot < reveal.qualityCount; slot++) {
                    const targetIndex = Math.floor(
                      ((slot + 0.5) * targets.count) / reveal.qualityCount,
                    );
                    reveal.particleIndices[slot] = targetIndex;
                    particles.setColorAt(
                      slot,
                      assemblyFragmentColor(
                        assemblyRoleFromValue(targets.roles[targetIndex]),
                      ),
                    );
                  }
                  particles.instanceColor!.needsUpdate = true;
                  node.dataset.particleCount = String(reveal.qualityCount);
                  node.dataset.frameQualityChanges = String(
                    reveal.qualityChanges,
                  );
                } else {
                  reveal.qualityLocked = true;
                  node.dataset.frameQualityLocked = "true";
                  if (p95 > 33.3 && reveal.qualityCount <= minimumCount) {
                    node.dataset.frameQualityFallback = "finished-model";
                    finish();
                    return;
                  }
                }
              }
              for (let j = 0; j < solidMeshes.length; j++) {
                const mesh = solidMeshes[j];
                const wasVisible = mesh.visible;
                surfaceProgressByMesh[j] = updateAssemblySurface(mesh, formation[j], elapsed,
                  firstArrival[j], targets.meshSettleTimes[j], targets.cubeSize);
                if (mesh.visible !== wasVisible) {
                  visibleMeshCount += mesh.visible ? 1 : -1;
                  node.dataset.visibleMeshCount = String(visibleMeshCount);
                }
              }

              for (let slot = 0; slot < reveal.qualityCount; slot++) {
                const i = reveal.particleIndices[slot];
                const sourceIndex = targets.meshIndices[i];
                const visibilityProgress = assemblyParticleVisibility(
                  elapsed,
                  targets.delays[i],
                  Math.max(surfaceProgressByMesh[sourceIndex], assemblySurfaceProgress(
                    elapsed, targets.delays[i] + targets.durations[i] + 0.25)),
                );
                updateAssemblyParticlePose(
                  targets,
                  i,
                  elapsed,
                  visibilityProgress,
                  poseScratch,
                );
                matrix.compose(
                  poseScratch.position,
                  poseScratch.quaternion,
                  poseScratch.scale,
                );
                particles.setMatrixAt(slot, matrix);
              }
              particles.instanceMatrix.needsUpdate = true;

              for (const indicator of runtime.indicators.children) {
                indicator.visible =
                  elapsed >= duration - ASSEMBLY_SURFACE_FADE_SECONDS ||
                  indicator.position.y <= runtime.box.max.y;
              }
              if (elapsed >= duration) finish();
            },
            finish,
            dispose() {
              finish();
              scene.remove(particles);
              particles.geometry.dispose();
              particles.material.dispose();
              runtime.reveal = null;
              runtime.skipReveal = null;
            },
          };
          runtime.reveal = reveal;
          runtime.skipReveal = finish;
          setTimelineReady(true);
          setRevealPlaying(true);
        };

        const onMotionChange = (event: MediaQueryListEvent) => {
          if (event.matches) runtime.skipReveal?.();
        };
        reducedMotion.addEventListener("change", onMotionChange);
        runtimeRef.current = runtime;
        runtime.replayReveal = startReveal;
        startReveal();
        setLoading(false);

        let previousRender = performance.now();
        renderer.setAnimationLoop(() => {
          const now = performance.now();
          const delta = Math.min(Math.max((now - previousRender) / 1000, 0), 0.1);
          previousRender = now;
          runtime.controls.dampingFactor = 1 - Math.exp(-8 * delta);
          runtime.controls.update();
          runtime.reveal?.update(now);
          renderer.render(scene, runtime.camera);
        });
        node.setAttribute("aria-busy", "false");

        (
          runtime as Runtime & {
            onMotionChange?: (event: MediaQueryListEvent) => void;
          }
        ).onMotionChange = onMotionChange;
        (
          runtime as Runtime & { reducedMotion?: MediaQueryList }
        ).reducedMotion = reducedMotion;
      },
      undefined,
      () => {
        if (active) {
          setLoading(false);
          node.setAttribute("aria-busy", "false");
          setError("Model preview could not be loaded.");
        }
      },
    );

    const restoreResponsiveSize = () => {
      if (document.fullscreenElement) return;
      node.style.height = window.matchMedia("(max-width: 640px)").matches
        ? "clamp(22rem, 62vh, 34rem)"
        : "clamp(22rem, 65vh, 44rem)";
      node.style.width = "100%";
      node.style.maxWidth = "100%";
    };
    const resize = new ResizeObserver(() => {
      restoreResponsiveSize();
      renderer.setSize(node.clientWidth, node.clientHeight);
      if (runtime.camera instanceof THREE.PerspectiveCamera) {
        runtime.camera.aspect =
          node.clientWidth / Math.max(node.clientHeight, 1);
      } else {
        const aspect = node.clientWidth / Math.max(node.clientHeight, 1);
        runtime.camera.left = -runtime.camera.top * aspect;
        runtime.camera.right = runtime.camera.top * aspect;
      }
      runtime.camera.updateProjectionMatrix();
    });
    resize.observe(node);
    window.addEventListener("resize", restoreResponsiveSize);
    const onFullscreenChange = () => {
      if (document.fullscreenElement === node) {
        node.style.width = "100vw";
        node.style.height = "100vh";
        node.style.maxWidth = "none";
      } else {
        restoreResponsiveSize();
      }
      requestAnimationFrame(() =>
        requestAnimationFrame(() => {
          renderer.setSize(node.clientWidth, node.clientHeight);
          if (runtime.camera instanceof THREE.PerspectiveCamera) {
            runtime.camera.aspect =
              node.clientWidth / Math.max(node.clientHeight, 1);
          } else {
            const aspect =
              node.clientWidth / Math.max(node.clientHeight, 1);
            runtime.camera.left = -runtime.camera.top * aspect;
            runtime.camera.right = runtime.camera.top * aspect;
          }
          runtime.camera.updateProjectionMatrix();
          renderer.render(scene, runtime.camera);
        }),
      );
    };
    document.addEventListener("fullscreenchange", onFullscreenChange);

    const keydown = (event: KeyboardEvent) => {
      if (
        !["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"].includes(event.key)
      )
        return;
      event.preventDefault();
      const pan = new THREE.Vector3();
      if (event.key === "ArrowLeft") pan.x -= 0.05;
      if (event.key === "ArrowRight") pan.x += 0.05;
      if (event.key === "ArrowUp") pan.y += 0.05;
      if (event.key === "ArrowDown") pan.y -= 0.05;
      runtime.camera.position.add(pan);
      runtime.controls.target.add(pan);
      runtime.controls.update();
    };
    renderer.domElement.tabIndex = 0;
    renderer.domElement.setAttribute(
      "aria-label",
      "Interactive 3D model preview",
    );
    renderer.domElement.addEventListener("keydown", keydown);

    return () => {
      active = false;
      runtime.skipReveal?.();
      if (runtime.reveal) runtime.reveal.dispose();
      const media = runtime as Runtime & {
        reducedMotion?: MediaQueryList;
        onMotionChange?: (event: MediaQueryListEvent) => void;
      };
      if (media.reducedMotion && media.onMotionChange)
        media.reducedMotion.removeEventListener("change", media.onMotionChange);
      document.removeEventListener("fullscreenchange", onFullscreenChange);
      window.removeEventListener("resize", restoreResponsiveSize);
      resize.disconnect();
      renderer.setAnimationLoop(null);
      runtime.controls.dispose();
      renderer.domElement.removeEventListener("pointerdown", takeCameraControl, true);
      renderer.domElement.removeEventListener("wheel", takeCameraControl, true);
      renderer.domElement.removeEventListener("keydown", takeCameraControl, true);
      disposeObject(scene);
      renderer.dispose();
      renderer.domElement.removeEventListener("keydown", keydown);
      renderer.domElement.remove();
      fullscreenExitButton.removeEventListener("click", exitFullscreen);
      fullscreenExitButton.remove();
      if (runtimeRef.current === runtime) runtimeRef.current = null;
    };
  }, [identity, url]);

  return (
    <>
      <div className="viewer-controls" aria-label="3D view controls">
        <button
          type="button"
          aria-pressed={view === "perspective"}
          onClick={() => setView("perspective")}
        >
          Perspective
        </button>
        <button
          type="button"
          aria-pressed={view === "top"}
          onClick={() => setView("top")}
        >
          Top-down
        </button>
        <button
          type="button"
          aria-pressed={view === "front"}
          onClick={() => setView("front")}
        >
          Opening front
        </button>
        {view === "front" && openings.length > 0 && (
          <label>
            Opening{" "}
            <select
              aria-label="Opening for front view"
              value={selectedOpening}
              onChange={(event) => setSelectedOpening(event.target.value)}
            >
              {openings.map((opening) => (
                <option key={opening.opening_id} value={opening.opening_id}>
                  {opening.kind} —{" "}
                  {(opening.width_px * job.scale_m_per_px).toFixed(3)} m{" "}
                  {job.scale_mode || "estimated"}
                </option>
              ))}
            </select>
          </label>
        )}
      </div>
      <div
        ref={host}
        className="model-viewer"
        aria-label="3D model preview"
        data-reveal-playing={revealPlaying ? "true" : "false"}
      />
      {loading && !error && (
        <p className="viewer-status" role="status">
          Preparing 3D preview…
        </p>
      )}
      {error && (
        <p className="viewer-error" role="alert">
          {error}
        </p>
      )}
      {!loading && !error && (
        <div className="assembly-playback">
          <div className="assembly-caption">
            <span className="assembly-label">ASSEMBLY STUDY</span>
            <strong>{!revealPlaying ? "Ready to explore" : assemblyStatus.elapsed < ASSEMBLY_CHAPTERS.walls ? "01 / Laying the floor" : assemblyStatus.elapsed < ASSEMBLY_CHAPTERS.doors ? "02 / Raising the walls" : "03 / Fitting doors & windows"}</strong>
            <span>{paused && revealPlaying ? "Paused · " : ""}{Math.round(assemblyStatus.progress * 100)}%</span>
          </div>
          <label className="assembly-timeline">
            <span className="assembly-timeline-heading"><span>Assembly timeline</span><span>Drag to inspect any stage</span></span>
            <input type="range" min={0} max={1000} step={1}
              value={Math.round(assemblyStatus.progress * 1000)}
              disabled={!timelineReady}
              aria-label="Assembly timeline"
              aria-valuetext={`${Math.round(assemblyStatus.progress * 100)} percent assembled`}
              onChange={(event) => runtimeRef.current?.reveal?.seek(Number(event.target.value) / 1000)} />
            <span className="assembly-timeline-labels" aria-hidden="true"><span>Start</span><span>Formation</span><span>Complete</span></span>
          </label>
          <div className="assembly-buttons">
            {revealPlaying ? <button type="button" className="secondary" onClick={() => { playback.current.paused = !paused; setPaused(!paused); }}>{paused ? "Resume assembly" : "Pause assembly"}</button>
              : <button type="button" className="secondary" onClick={() => runtimeRef.current?.replayReveal?.()}>Replay assembly</button>}
            <label>Playback speed <select value={speed} onChange={(event) => setSpeed(Number(event.target.value))} aria-label="Assembly playback speed">
              <option value={0.5}>0.5× · Slow</option><option value={1}>1× · Normal</option><option value={1.25}>1.25× · Brisk</option><option value={1.5}>1.5× · Fast</option>
            </select></label>
            <span className="assembly-hint">{revealPlaying ? "Drag to take camera control" : "Drag to orbit"} · Scroll to get closer</span>
          </div>
        </div>
      )}
      <div className="viewer-actions">
        {revealPlaying && (
          <button
            type="button"
            className="secondary"
            onClick={() => runtimeRef.current?.skipReveal?.()}
          >
            Skip animation
          </button>
        )}
        <button
          type="button"
          className="secondary"
          onClick={() => {
            const viewer = host.current;
            if (document.fullscreenElement === viewer) {
              void document
                .exitFullscreen()
                .catch(() => setError("Could not exit fullscreen"));
            } else {
              void viewer
                ?.requestFullscreen()
                .catch(() => setError("Fullscreen unavailable"));
            }
          }}
        >
          Fullscreen preview
        </button>
      </div>
    </>
  );
}
