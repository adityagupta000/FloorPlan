"use client";

import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { HostedOpening, Job, semanticPalette } from "@/lib/jobs";
import {
  ASSEMBLY_ROLE,
  assemblyFragmentColor,
  assemblyRoleFromValue,
  AssemblyTargets,
  assemblyProgress,
  buildAssemblyTargets,
  selectAssemblyProfile,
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
};

type AssemblyReveal = {
  group: THREE.InstancedMesh;
  targets: AssemblyTargets;
  started: number;
  duration: number;
  gltfScene: THREE.Group;
  matrix: THREE.Matrix4;
  quaternion: THREE.Quaternion;
  scale: THREE.Vector3;
  position: THREE.Vector3;
  euler: THREE.Euler;
  axis: THREE.Vector3;
  travelDirection: THREE.Vector3;
  solidMeshes: THREE.Mesh[];
  frameIntervals: Float32Array;
  frameIndex: number;
  qualityCount: number;
  qualityLocked: boolean;
  previousFrame: number;
  update: (now: number) => void;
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

function roleForMesh(object: THREE.Mesh) {
  const name = object.name.toLowerCase();
  if (name.includes("window")) return ASSEMBLY_ROLE.window;
  if (name.includes("door")) return ASSEMBLY_ROLE.door;
  if (name.includes("floor")) return ASSEMBLY_ROLE.floor;
  return ASSEMBLY_ROLE.wall;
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
  runtime.scene.background = new THREE.Color(
    dark ? semanticPalette.background.dark : semanticPalette.background.light,
  );
  const oldIndicators = runtime.indicators;
  runtime.scene.remove(oldIndicators);
  disposeObject(oldIndicators);
  runtime.indicators = createIndicators(openings, job, view);
  runtime.scene.add(runtime.indicators);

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
    camera = new THREE.PerspectiveCamera(42, 1, radius / 1000, radius * 20);
    camera.position
      .copy(center)
      .add(new THREE.Vector3(0.85, 0.9, 1).multiplyScalar(radius));
    camera.lookAt(center);
    controls = new OrbitControls(camera, runtime.renderer.domElement);
    controls.enableRotate = true;
  }

  runtime.camera = camera;
  runtime.controls = controls;
  runtime.controls.enableDamping = true;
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
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.NoToneMapping;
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
    scene.add(
      new THREE.HemisphereLight(
        0xffffff,
        presentation.current.dark ? 0x34404a : 0x9aa5ac,
        1.4,
      ),
    );
    const key = new THREE.DirectionalLight(0xffffff, 1.8);
    key.position.set(6, 10, 8);
    scene.add(key);
    const fill = new THREE.DirectionalLight(0xffffff, 0.6);
    fill.position.set(-8, 5, -6);
    scene.add(fill);

    const camera = new THREE.PerspectiveCamera(42, 1, 0.01, 10000);
    let controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.screenSpacePanning = true;
    controls.mouseButtons.LEFT = THREE.MOUSE.ROTATE;
    controls.mouseButtons.RIGHT = THREE.MOUSE.PAN;
    controls.touches.ONE = THREE.TOUCH.ROTATE;
    controls.touches.TWO = THREE.TOUCH.DOLLY_PAN;
    node.appendChild(renderer.domElement);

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
    };
    runtimeRef.current = runtime;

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
          object.material = new THREE.MeshStandardMaterial({
            color,
            roughness: name.includes("window") ? 0.62 : 0.82,
            metalness: 0,
            vertexColors: false,
            flatShading: true,
            side: THREE.DoubleSide,
          });
        });

        scene.add(gltf.scene);
        runtime.gltfScene = gltf.scene;
        runtime.box = new THREE.Box3().setFromObject(gltf.scene);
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
          if (runtime.reveal) return;
          const targets = buildAssemblyTargets(
            gltf.scene,
            profile.fragmentCount,
          );
          node.dataset.particleCount = String(targets.count);
          node.dataset.samplingSetupMs = targets.setupMs.toFixed(3);
          node.dataset.profile = profile.lightweight ? "lightweight" : "normal";
          node.dataset.fragmentBudget = String(profile.fragmentCount);
          node.dataset.pixelRatio = profile.pixelRatio.toFixed(2);
          if (!targets.count || reducedMotion.matches) {
            gltf.scene.visible = true;
            runtime.indicators.visible = false;
            runtime.indicators.visible = true;
            gltf.scene.traverse((object) => {
              if (!(object instanceof THREE.Mesh)) return;
              for (const material of [object.material].flat()) {
                material.transparent = false;
                material.opacity = 1;
              }
            });
            setRevealPlaying(false);
            return;
          }

          gltf.scene.visible = true;
          gltf.scene.traverse((object) => {
            if (!(object instanceof THREE.Mesh)) return;
            object.visible = false;
            for (const material of [object.material].flat()) {
              material.transparent = true;
              material.opacity = 0;
            }
          });
          runtime.indicators.visible = false;

          const box = runtime.box;
          const center = box.getCenter(new THREE.Vector3());
          const size = box.getSize(new THREE.Vector3());
          const radius = Math.max(size.length(), 0.001);
          const cubeSize = THREE.MathUtils.clamp(radius * 0.012, 0.018, 0.09);
          const geometry = new THREE.BoxGeometry(cubeSize, cubeSize, cubeSize);
          const material = new THREE.MeshBasicMaterial({
            color: 0xffffff,
            vertexColors: true,
            transparent: true,
            opacity: 1,
            toneMapped: false,
          });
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
          const quaternion = new THREE.Quaternion();
          const scaleVector = new THREE.Vector3();
          const position = new THREE.Vector3();
          const euler = new THREE.Euler();
          const axis = new THREE.Vector3();
          const travelDirection = new THREE.Vector3();
          const solidMeshes: THREE.Mesh[] = [];
          const solidRoles: Array<
            (typeof ASSEMBLY_ROLE)[keyof typeof ASSEMBLY_ROLE]
          > = [];
          const solidBounds: THREE.Box3[] = [];
          gltf.scene.updateWorldMatrix(true, true);
          gltf.scene.traverse((object) => {
            if (!(object instanceof THREE.Mesh)) return;
            solidMeshes.push(object);
            solidRoles.push(roleForMesh(object));
            solidBounds.push(new THREE.Box3().setFromObject(object));
          });
          const frameIntervals = new Float32Array(120);
          const duration = 5.6;
          let finished = false;
          let hiddenAt = 0;

          const finish = () => {
            if (finished) return;
            finished = true;
            gltf.scene.visible = true;
            gltf.scene.traverse((object) => {
              if (!(object instanceof THREE.Mesh)) return;
              object.visible = true;
              for (const material of [object.material].flat()) {
                material.transparent = false;
                material.opacity = 1;
              }
            });
            runtime.indicators.visible = true;
            scene.remove(particles);
            particles.geometry.dispose();
            particles.material.dispose();
            runtime.reveal = null;
            runtime.skipReveal = null;
            document.removeEventListener("visibilitychange", visibilityChange);
            node.dataset.gltfVisible = String(gltf.scene.visible);
            node.dataset.visibleMeshCount = String(
              solidMeshes.filter((mesh) => mesh.visible).length,
            );
            node.dataset.modelBounds =
              `${runtime.box.min.x},${runtime.box.min.y},${runtime.box.min.z};${runtime.box.max.x},${runtime.box.max.y},${runtime.box.max.z}`;
            setRevealPlaying(false);
          };

          const reveal: AssemblyReveal = {
            group: particles,
            targets,
            started: performance.now(),
            duration,
            gltfScene: gltf.scene,
            matrix,
            quaternion,
            scale: scaleVector,
            position,
            euler,
            axis,
            travelDirection,
            solidMeshes,
            frameIntervals,
            frameIndex: 0,
            qualityCount: targets.count,
            qualityLocked: false,
            previousFrame: performance.now(),
            update(now) {
              if (finished) return;
              const elapsed = (now - reveal.started) / 1000;
              const frameDelta =
                reveal.previousFrame > 0
                  ? (now - reveal.previousFrame) / 1000
                  : 1 / 60;
              reveal.previousFrame = now;
              if (reveal.frameIndex < reveal.frameIntervals.length) {
                reveal.frameIntervals[reveal.frameIndex++] = frameDelta;
              }
              if (
                reveal.frameIndex >= 60 &&
                elapsed >= 0.75 &&
                !reveal.qualityLocked
              ) {
                reveal.frameIndex = reveal.frameIntervals.length;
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
                if (p95 > 28) {
                  reveal.qualityCount = Math.max(
                    profile.lightweight ? 400 : 600,
                    Math.floor(reveal.qualityCount * 0.7),
                  );
                  reveal.qualityLocked = true;
                  particles.count = reveal.qualityCount;
                  node.dataset.particleCount = String(reveal.qualityCount);
                  node.dataset.frameP95Ms = p95.toFixed(1);
                }
              }
              for (let i = 0; i < targets.count; i++) {
                const ti = i * 3;
                const t = assemblyProgress(
                  elapsed,
                  targets.delays[i],
                  targets.durations[i],
                );
                const role = targets.roles[i];
                const roleStart =
                  role === ASSEMBLY_ROLE.floor
                    ? 0
                    : role === ASSEMBLY_ROLE.wall
                      ? 1.15
                      : 2.2;
                const roleActive = assemblyProgress(
                  elapsed,
                  roleStart,
                  0.32,
                );
                let px: number;
                let py: number;
                let pz: number;
                if (t < 0.58) {
                  const roll = t / 0.58;
                  const inverse = 1 - roll;
                  const controlX = targets.controls[ti];
                  const controlZ = targets.controls[ti + 2];
                  px =
                    inverse * inverse * targets.starts[ti] +
                    2 * inverse * roll * controlX +
                    roll * roll * targets.targets[ti];
                  pz =
                    inverse * inverse * targets.starts[ti + 2] +
                    2 * inverse * roll * controlZ +
                    roll * roll * targets.targets[ti + 2];

                  travelDirection.set(
                    targets.targets[ti] - targets.starts[ti],
                    0,
                    targets.targets[ti + 2] - targets.starts[ti + 2],
                  );
                  if (travelDirection.lengthSq() > 1e-8)
                    travelDirection.normalize();
                  axis.set(-travelDirection.z, 0, travelDirection.x).normalize();
                  const distance =
                    Math.sqrt(
                      Math.pow(
                        targets.targets[ti] - targets.starts[ti],
                        2,
                      ) +
                        Math.pow(
                          targets.targets[ti + 2] -
                            targets.starts[ti + 2],
                          2,
                        ),
                    );
                  quaternion.setFromAxisAngle(
                    axis,
                    (distance / Math.max(targets.cubeSize, 0.018)) *
                      roll,
                  );
                  scaleVector.setScalar(
                    i < reveal.qualityCount && roleActive > 0
                      ? targets.sizes[i]
                      : 0.001,
                  );
                  position.set(
                    px,
                    targets.groundY +
                      Math.sin(Math.PI * roll) * targets.cubeSize * 0.7,
                    pz,
                  );
                  matrix.compose(position, quaternion, scaleVector);
                  const supportY =
                    targets.cubeSize *
                    0.5 *
                    (Math.abs(matrix.elements[4]) +
                      Math.abs(matrix.elements[5]) +
                      Math.abs(matrix.elements[6]));
                  py = targets.groundY + supportY;
                  position.set(px, py, pz);
                } else {
                  const climb = (t - 0.58) / 0.42;
                  const steps = Math.max(
                    1,
                    targets.climbSteps[i],
                  );
                  const stepPosition = climb * steps;
                  const stepIndex = Math.floor(stepPosition);
                  const stepFraction = stepPosition - stepIndex;
                  const supportHeight =
                    targets.groundY +
                    targets.cubeSize * 0.5 +
                    stepIndex * targets.cubeSize;
                  const targetHeight = targets.targets[ti + 1];
                  py = THREE.MathUtils.clamp(
                    THREE.MathUtils.lerp(
                      supportHeight,
                      Math.min(
                        targetHeight,
                        supportHeight + targets.cubeSize,
                      ),
                      stepFraction,
                    ),
                    targets.groundY + targets.cubeSize * 0.5,
                    targetHeight,
                  );
                  py +=
                    Math.sin(Math.PI * stepFraction) *
                    targets.cubeSize *
                    0.12;
                  px = targets.targets[ti];
                  pz = targets.targets[ti + 2];
                  position.set(px, py, pz);
                  euler.set(
                    Math.sin(Math.PI * stepFraction) * 0.32,
                    targets.spins[i] * 0.12,
                    -Math.sin(Math.PI * stepFraction) * 0.32,
                  );
                  quaternion.setFromEuler(euler);
                }
                const finalScale =
                elapsed > 4.65
                    ? THREE.MathUtils.clamp(
                      targets.sizes[i] * (1 - (elapsed - 4.65) / 0.95),
                        0.08,
                        targets.sizes[i],
                      )
                    : targets.sizes[i];
                scaleVector.setScalar(
                  i < reveal.qualityCount && roleActive > 0
                    ? finalScale
                    : 0.001,
                );
                matrix.compose(position, quaternion, scaleVector);
                particles.setMatrixAt(i, matrix);
              }
              particles.instanceMatrix.needsUpdate = true;

              for (let j = 0; j < reveal.solidMeshes.length; j++) {
                const mesh = reveal.solidMeshes[j];
                const role = solidRoles[j];
                const bounds = solidBounds[j];
                const normalizedHeight =
                  runtime.box.max.y > runtime.box.min.y
                    ? THREE.MathUtils.clamp(
                        (bounds.max.y - runtime.box.min.y) /
                          (runtime.box.max.y - runtime.box.min.y),
                        0,
                        1,
                      )
                    : 0;
                const start =
                  role === ASSEMBLY_ROLE.floor
                    ? 0.45
                    : role === ASSEMBLY_ROLE.door ||
                        role === ASSEMBLY_ROLE.window
                      ? 2.15 + normalizedHeight * 1.05
                      : 1.15 + normalizedHeight * 2.35;
                const surfaceProgress = assemblyProgress(
                  elapsed,
                  start,
                  role === ASSEMBLY_ROLE.floor ? 0.82 : 0.72,
                );
                mesh.visible = surfaceProgress > 0.01;
                if (mesh.visible) {
                  for (const meshMaterial of [mesh.material].flat()) {
                    meshMaterial.transparent = true;
                    meshMaterial.opacity = surfaceProgress;
                  }
                }
              }
              for (const indicator of runtime.indicators.children) {
                indicator.visible =
                  elapsed >= 4.8 || indicator.position.y <= runtime.box.max.y;
              }
              material.opacity = THREE.MathUtils.clamp(
                1 - (elapsed - 4.65) / 0.95,
                0,
                1,
              );
              if (elapsed >= duration) finish();
            },
            finish,
            dispose: finish,
          };
          runtime.reveal = reveal;
          runtime.skipReveal = finish;
          const visibilityChange = () => {
            if (document.hidden) {
              hiddenAt = performance.now();
            } else if (hiddenAt > 0) {
              reveal.started += performance.now() - hiddenAt;
              hiddenAt = 0;
            }
          };
          document.addEventListener("visibilitychange", visibilityChange);
          setRevealPlaying(true);
        };

        const onMotionChange = (event: MediaQueryListEvent) => {
          if (event.matches) runtime.skipReveal?.();
        };
        reducedMotion.addEventListener("change", onMotionChange);
        runtimeRef.current = runtime;
        startReveal();
        setLoading(false);

        renderer.setAnimationLoop(() => {
          runtime.controls.update();
          runtime.reveal?.update(performance.now());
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
      disposeObject(scene);
      renderer.dispose();
      renderer.domElement.removeEventListener("keydown", keydown);
      renderer.domElement.remove();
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
          onClick={() =>
            host.current
              ?.requestFullscreen()
              .catch(() => setError("Fullscreen unavailable"))
          }
        >
          Fullscreen preview
        </button>
      </div>
    </>
  );
}
