import assert from "node:assert/strict";
import test from "node:test";
import * as THREE from "three";
import { createAssemblyCameraTour, sampleAssemblyCameraTour } from "./assembly-camera";
import { createStudioLighting } from "./viewer-lighting";
import {
  ASSEMBLY_PARTICLE_FADE_IN_SECONDS,
  advanceAssemblyTime,
  ASSEMBLY_ROLE,
  ASSEMBLY_SURFACE_FADE_SECONDS,
  assemblyParticleVisibility,
  assemblyFragmentColor,
  assemblyRoleFromValue,
  assemblyProgress,
  updateAssemblySurface,
  assemblySurfaceProgress,
  buildAssemblyTargets,
  createAssemblyParticleMaterial,
  createAssemblyPoseScratch,
  selectAssemblyProfile,
  updateAssemblyParticlePose,
} from "./assembly-reveal";

test("samples nested nonuniformly scaled meshes in world space", () => {
  const root = new THREE.Group();
  const nested = new THREE.Group();
  nested.position.set(2, 1, -3);
  nested.scale.set(3, 0.25, 2);
  nested.rotation.y = 0.35;

  const floor = new THREE.Mesh(
    new THREE.BoxGeometry(4, 0.1, 3),
    new THREE.MeshStandardMaterial({ color: "#E5D3B3" }),
  );
  floor.name = "floor";
  nested.add(floor);

  const window = new THREE.Mesh(
    new THREE.BoxGeometry(0.8, 0.08, 1.2),
    new THREE.MeshStandardMaterial({ color: "#38BDF8" }),
  );
  window.name = "window";
  window.position.set(-0.5, 1.2, 0.2);
  nested.add(window);
  root.add(nested);

  const targets = buildAssemblyTargets(root, 2500, 123456);
  assert.equal(targets.count, 2500);
  assert.equal(targets.targets.length, 2500 * 3);
  assert.equal(targets.meshIndices.length, targets.count);
  assert.equal(targets.meshSettleTimes.length, targets.sourceMeshes.length);
  assert.ok(targets.targets.every((value) => Number.isFinite(value)));
  assert.ok(targets.starts.every((value) => Number.isFinite(value)));
  assert.ok(targets.controls.every((value) => Number.isFinite(value)));
  assert.ok(targets.rollAxes.every((value) => Number.isFinite(value)));
  assert.ok(targets.rollAngles.every((value) => Number.isFinite(value)));
  assert.ok(targets.groundY < 1);
  assert.ok(targets.cubeSize > 0);
  const expectedMeshSettleTimes = new Float32Array(targets.sourceMeshes.length);
  let windowSamples = 0;
  for (let i = 0; i < targets.count; i++) {
    const offset = i * 3;
    const startHeight =
      targets.starts[offset + 1] -
      (targets.groundY + targets.cubeSize * targets.sizes[i] * 0.5);
    assert.ok(
      startHeight >= targets.cubeSize * 0.5 &&
        startHeight <= targets.cubeSize * 4,
    );
    if (targets.roles[i] === ASSEMBLY_ROLE.window) windowSamples++;
    const meshIndex = targets.meshIndices[i];
    expectedMeshSettleTimes[meshIndex] = Math.max(
      expectedMeshSettleTimes[meshIndex],
      targets.delays[i] + targets.durations[i],
    );
  }
  assert.ok(windowSamples >= 10);
  for (let i = 0; i < expectedMeshSettleTimes.length; i++) {
    assert.ok(
      targets.meshSettleTimes[i] + 1e-5 >= expectedMeshSettleTimes[i],
      `source mesh ${i} settles before its last particle`,
    );
    assert.equal(targets.sourceMeshes[i].name, i === 0 ? "floor" : "window");
  }
  assert.ok(
    targets.duration + 1e-5 >=
      Math.max(...expectedMeshSettleTimes) + ASSEMBLY_SURFACE_FADE_SECONDS,
  );
});

test("uses a floor-first role-aware timeline and caps fragments", () => {
  const root = new THREE.Group();
  const floor = new THREE.Mesh(
    new THREE.BoxGeometry(4, 0.1, 3),
    new THREE.MeshStandardMaterial({ color: "#E5D3B3" }),
  );
  floor.name = "floor";
  const wall = new THREE.Mesh(
    new THREE.BoxGeometry(4, 2.4, 0.12),
    new THREE.MeshStandardMaterial({ color: "#B8C0CC" }),
  );
  wall.name = "wall";
  const door = new THREE.Mesh(
    new THREE.BoxGeometry(0.9, 2.1, 0.12),
    new THREE.MeshStandardMaterial({ color: "#C76B43" }),
  );
  door.name = "door";
  const window = new THREE.Mesh(
    new THREE.BoxGeometry(1.2, 1.2, 0.12),
    new THREE.MeshStandardMaterial({ color: "#38BDF8" }),
  );
  window.name = "window";
  root.add(floor, wall, door, window);

  const targets = buildAssemblyTargets(root, 2500, 98765);
  const firstDelayByRole = new Map<number, number>();
  for (let i = 0; i < targets.count; i++) {
    const role = targets.roles[i];
    const delay = targets.delays[i];
    firstDelayByRole.set(role, Math.min(firstDelayByRole.get(role) ?? delay, delay));
  }

  assert.ok(
    (firstDelayByRole.get(ASSEMBLY_ROLE.floor) ?? Infinity) <
      (firstDelayByRole.get(ASSEMBLY_ROLE.wall) ?? -Infinity),
  );
  assert.ok(
    (firstDelayByRole.get(ASSEMBLY_ROLE.wall) ?? Infinity) <
      (firstDelayByRole.get(ASSEMBLY_ROLE.door) ?? -Infinity),
  );
  assert.ok(
    (firstDelayByRole.get(ASSEMBLY_ROLE.wall) ?? Infinity) <
      (firstDelayByRole.get(ASSEMBLY_ROLE.window) ?? -Infinity),
  );
  assert.ok(targets.delays.every((delay) => delay >= 0));
  assert.ok(targets.durations.every((duration) => duration > 0));
  assert.equal(targets.count, 2500);
  for (let i = 0; i < targets.count; i++) {
    const role = targets.roles[i];
    const startX = targets.starts[i * 3];
    const startZ = targets.starts[i * 3 + 2];
    if (role === ASSEMBLY_ROLE.floor) {
      assert.ok(
        startX >= targets.footprintMinX &&
          startX <= targets.footprintMaxX &&
          startZ >= targets.footprintMinZ &&
          startZ <= targets.footprintMaxZ,
      );
    } else {
      assert.ok(
        startX < targets.footprintMinX ||
          startX > targets.footprintMaxX ||
          startZ < targets.footprintMinZ ||
          startZ > targets.footprintMaxZ,
      );
    }
  }
});

test("selects conservative normal and lightweight profiles", () => {
  const normal = selectAssemblyProfile({
    hardwareConcurrency: 8,
    deviceMemory: 8,
    viewportArea: 700000,
    devicePixelRatio: 1,
  });
  const lightweight = selectAssemblyProfile({
    hardwareConcurrency: 4,
    deviceMemory: 4,
    viewportArea: 300000,
    devicePixelRatio: 2,
  });

  assert.deepEqual(normal, {
    fragmentCount: 1800,
    pixelRatio: 1,
    lightweight: false,
  });
  assert.deepEqual(lightweight, {
    fragmentCount: 750,
    pixelRatio: 1,
    lightweight: true,
  });
});

test("uses elapsed-time smoothing independent of frame rate", () => {
  assert.equal(assemblyProgress(0, 1, 2), 0);
  assert.equal(assemblyProgress(2, 1, 2), 0.5);
  assert.equal(assemblyProgress(4, 1, 2), 1);
});

test("fades particles in when they start and reveals source meshes after settling", () => {
  const delay = 1;
  const settleTime = 3;

  assert.equal(assemblyParticleVisibility(delay, delay, 0), 0);
  assert.equal(
    assemblyParticleVisibility(
      delay + ASSEMBLY_PARTICLE_FADE_IN_SECONDS,
      delay,
      0,
    ),
    1,
  );
  assert.equal(assemblySurfaceProgress(settleTime, settleTime), 0);
  assert.ok(
    Math.abs(
      assemblySurfaceProgress(
        settleTime + ASSEMBLY_SURFACE_FADE_SECONDS / 2,
        settleTime,
      ) - 0.5,
    ) < 1e-12,
  );
  assert.ok(
    Math.abs(
      assemblyParticleVisibility(
        settleTime + ASSEMBLY_SURFACE_FADE_SECONDS / 2,
        delay,
        0.5,
      ) - 0.5,
    ) < 1e-12,
  );
  assert.equal(
    assemblyParticleVisibility(
      settleTime + ASSEMBLY_SURFACE_FADE_SECONDS,
      delay,
      1,
    ),
    0,
  );
});

test("keeps the eased flight continuous at 240 Hz", (context) => {
  const root = new THREE.Group();
  const floor = new THREE.Mesh(new THREE.BoxGeometry(4, 0.1, 3));
  floor.name = "floor";
  const wall = new THREE.Mesh(new THREE.BoxGeometry(4, 2.4, 0.12));
  wall.name = "wall";
  wall.position.y = 1.25;
  root.add(floor, wall);

  const targets = buildAssemblyTargets(root, 2500, 24680);
  const indices = Array.from({ length: targets.count }, (_, index) => index)
    .filter((index) => targets.roles[index] === ASSEMBLY_ROLE.wall)
    .filter((_, index) => index % 20 === 0);
  const scratch = createAssemblyPoseScratch();
  const previous = indices.map(() => ({
    position: new THREE.Vector3(),
    quaternion: new THREE.Quaternion(),
    initialized: false,
  }));
  let maximumPositionStep = 0;
  let maximumRotationStep = 0;
  let maximumPositionContext = "";

  for (let frame = 0; frame <= targets.duration * 240; frame++) {
    const elapsed = frame / 240;
    for (let selected = 0; selected < indices.length; selected++) {
      const index = indices[selected];
      updateAssemblyParticlePose(
        targets,
        index,
        elapsed,
        1,
        scratch,
      );
      const previousPose = previous[selected];
      if (previousPose.initialized) {
        const positionStep =
          previousPose.position.distanceTo(scratch.position) / targets.cubeSize;
        if (positionStep > maximumPositionStep) {
          maximumPositionStep = positionStep;
          maximumPositionContext = `frame=${frame}, particle=${index}, progress=${assemblyProgress(
            elapsed,
            targets.delays[index],
            targets.durations[index],
          )}`;
        }
        maximumRotationStep = Math.max(
          maximumRotationStep,
          previousPose.quaternion.angleTo(scratch.quaternion),
        );
      } else {
        previousPose.initialized = true;
      }
      previousPose.position.copy(scratch.position);
      previousPose.quaternion.copy(scratch.quaternion);
    }
  }

  assert.ok(
    maximumPositionStep < 0.1,
    `position step was ${maximumPositionStep}; ${maximumPositionContext}`,
  );
  assert.ok(maximumRotationStep < 0.04, `rotation step was ${maximumRotationStep}`);
  context.diagnostic(
    `max per-frame displacement=${maximumPositionStep.toFixed(3)} cube edges; ` +
      `max angular step=${maximumRotationStep.toFixed(4)} rad`,
  );

  for (const index of indices) {
    updateAssemblyParticlePose(
      targets,
      index,
      targets.delays[index] + targets.durations[index],
      1,
      scratch,
    );
    assert.ok(
      scratch.position.distanceTo(
        new THREE.Vector3(
          targets.targets[index * 3],
          targets.targets[index * 3 + 1],
          targets.targets[index * 3 + 2],
        ),
      ) < 1e-6,
    );
    assert.ok(scratch.quaternion.angleTo(new THREE.Quaternion()) < 1e-6);
  }
});

test("uses the canonical semantic palette for fragment roles", () => {
  assert.equal(assemblyFragmentColor(ASSEMBLY_ROLE.wall).getHexString(), "b8c0cc");
  assert.equal(assemblyFragmentColor(ASSEMBLY_ROLE.door).getHexString(), "c76b43");
  assert.equal(assemblyFragmentColor(ASSEMBLY_ROLE.window).getHexString(), "38bdf8");
  assert.equal(assemblyFragmentColor(ASSEMBLY_ROLE.floor).getHexString(), "e5d3b3");
  assert.throws(() => assemblyRoleFromValue(99), RangeError);
});

test("uses instance colors without requiring missing vertex colors", () => {
  const material = createAssemblyParticleMaterial();
  const mesh = new THREE.InstancedMesh(
    new THREE.BoxGeometry(1, 1, 1),
    material,
    1,
  );
  mesh.setColorAt(0, assemblyFragmentColor(ASSEMBLY_ROLE.door));

  assert.equal(material.vertexColors, false);
  assert.ok(
    Math.abs(
      (mesh.instanceColor?.getX(0) ?? 0) -
        assemblyFragmentColor(ASSEMBLY_ROLE.door).r,
    ) < 1e-6,
  );
  material.dispose();
  mesh.geometry.dispose();
});


test("lands every role exactly on its sampled surface, including the floor underside", () => {
  const root = new THREE.Group();
  for (const [index, name] of ["floor", "wall", "door", "window"].entries()) {
    const mesh = new THREE.Mesh(new THREE.BoxGeometry(2, name === "floor" ? 0.1 : 2, 0.2));
    mesh.name = name;
    mesh.position.set(index, index * 0.5, 0);
    root.add(mesh);
  }
  const targets = buildAssemblyTargets(root, 750, 42);
  const scratch = createAssemblyPoseScratch();
  for (let i = 0; i < targets.count; i++) {
    updateAssemblyParticlePose(targets, i, targets.duration, 1, scratch);
    assert.ok(scratch.position.distanceTo(new THREE.Vector3().fromArray(targets.targets, i * 3)) < 1e-6);
    assert.ok(scratch.quaternion.angleTo(new THREE.Quaternion()) < 1e-6);
  }
});

test("finishes each structural chapter before beginning the next", () => {
  const root = new THREE.Group();
  for (const name of ["floor", "wall", "door", "window"]) {
    const mesh = new THREE.Mesh(new THREE.BoxGeometry(4, name === "floor" ? 0.1 : 2.4, 3));
    mesh.name = name;
    root.add(mesh);
  }
  const targets = buildAssemblyTargets(root, 750, 19);
  const first = new Map<number, number>();
  const last = new Map<number, number>();
  for (let i = 0; i < targets.count; i++) {
    const role = targets.roles[i];
    first.set(role, Math.min(first.get(role) ?? Infinity, targets.delays[i]));
    last.set(role, Math.max(last.get(role) ?? 0, targets.delays[i] + targets.durations[i] + ASSEMBLY_SURFACE_FADE_SECONDS));
  }
  assert.ok(last.get(ASSEMBLY_ROLE.floor)! < first.get(ASSEMBLY_ROLE.wall)!);
  assert.ok(last.get(ASSEMBLY_ROLE.wall)! < first.get(ASSEMBLY_ROLE.door)!);
  assert.ok(last.get(ASSEMBLY_ROLE.wall)! < first.get(ASSEMBLY_ROLE.window)!);
});

test("playback pauses, changes speed, and limits jumps after a stalled frame", () => {
  assert.equal(advanceAssemblyTime(2, 0.05, 1, true), 2);
  assert.equal(advanceAssemblyTime(2, 0.05, 0.5, false), 2.025);
  assert.equal(advanceAssemblyTime(2, 0.05, 1.5, false), 2.075);
  assert.equal(advanceAssemblyTime(2, 15, 1, false), 2.1);
  assert.equal(advanceAssemblyTime(2, -1, 1, false), 2);
  let slowFrames = 0, fastFrames = 0;
  for (let i = 0; i < 30; i++) slowFrames = advanceAssemblyTime(slowFrames, 1 / 30, 1, false);
  for (let i = 0; i < 144; i++) fastFrames = advanceAssemblyTime(fastFrames, 1 / 144, 1, false);
  assert.ok(Math.abs(slowFrames - fastFrames) < 1e-12);
});


test("studio lighting adds no shadow caster or ground plane", () => {
  const bounds = new THREE.Box3(new THREE.Vector3(10, 0, 20), new THREE.Vector3(18, 3, 27));
  const { studio, key } = createStudioLighting(bounds);
  assert.ok(key.intensity > 0);
  assert.ok(studio.children.every((child) => !child.castShadow && !child.receiveShadow));
  assert.ok(studio.children.every((child) => !(child instanceof THREE.Mesh)));
});

test("camera tour preserves its starting pose and ends centered without changing zoom", () => {
  const bounds = new THREE.Box3(new THREE.Vector3(10, 0, -8), new THREE.Vector3(16, 3, -2));
  const target = new THREE.Vector3(11, 1, -3);
  const start = new THREE.Vector3(20, 10, 8);
  const tour = createAssemblyCameraTour(start, target, bounds);
  sampleAssemblyCameraTour(tour, 0);
  assert.ok(tour.position.distanceTo(start) < 1e-12);
  assert.ok(tour.target.distanceTo(target) < 1e-12);
  const radius = start.distanceTo(target);
  for (let frame = 0; frame <= 1440; frame++) {
    sampleAssemblyCameraTour(tour, frame / 1440);
    assert.ok(Math.abs(tour.position.distanceTo(tour.target) - radius) < 1e-10);
    assert.ok(tour.position.y > tour.target.y);
  }
  assert.ok(tour.target.distanceTo(bounds.getCenter(new THREE.Vector3())) < 1e-12);
  const end = tour.position.clone();
  sampleAssemblyCameraTour(tour, 2);
  assert.ok(tour.position.distanceTo(end) < 1e-12);
});

test("camera tour eases to rest and sampling is independent of frame history", () => {
  const bounds = new THREE.Box3(new THREE.Vector3(-2, 0, -2), new THREE.Vector3(2, 3, 2));
  const tour = createAssemblyCameraTour(new THREE.Vector3(8, 9, 10), new THREE.Vector3(0, 1.5, 0), bounds);
  const first = sampleAssemblyCameraTour(tour, 0).position.clone();
  const early = sampleAssemblyCameraTour(tour, 0.0001).position.clone();
  assert.ok(early.distanceTo(first) < 1e-8);
  const late = sampleAssemblyCameraTour(tour, 0.9999).position.clone();
  const last = sampleAssemblyCameraTour(tour, 1).position.clone();
  assert.ok(last.distanceTo(late) < 1e-8);
  const middle = sampleAssemblyCameraTour(tour, 0.5).position.clone();
  sampleAssemblyCameraTour(tour, 0.1);
  sampleAssemblyCameraTour(tour, 0.9);
  assert.ok(sampleAssemblyCameraTour(tour, 0.5).position.distanceTo(middle) < 1e-12);
});


test("scrubbing backward restores surface clipping, opacity, and visibility after completion", () => {
  const material = new THREE.MeshStandardMaterial();
  const mesh = new THREE.Mesh(new THREE.BoxGeometry(2, 3, 0.1), material);
  const surface = { plane: new THREE.Plane(new THREE.Vector3(0, -1, 0), 0), min: 0, max: 3 };
  const sample = (time: number) => {
    updateAssemblySurface(mesh, surface, time, 2, 5, 0.1);
    return [mesh.visible, material.opacity, material.transparent, material.depthWrite, surface.plane.constant];
  };
  const mid = sample(2.3);
  sample(6);
  // Natural completion restores the opaque, unclipped model.
  material.clippingPlanes = [];
  material.opacity = 1;
  material.transparent = false;
  material.depthWrite = true;
  assert.deepEqual(sample(2.3), mid);
  assert.equal(material.clippingPlanes?.[0], surface.plane);
  assert.equal(sample(0)[0], false);
  assert.equal(sample(6)[0], true);
  assert.deepEqual(sample(2.3), mid);
  material.dispose();
  mesh.geometry.dispose();
});

test("fragment poses and visibility are reproducible when seeking out of order", () => {
  const root = new THREE.Group();
  const mesh = new THREE.Mesh(new THREE.BoxGeometry(4, 3, 2));
  mesh.name = "wall";
  root.add(mesh);
  const targets = buildAssemblyTargets(root, 300, 19);
  const scratch = createAssemblyPoseScratch();
  const sample = (time: number) => {
    const visibility = assemblyParticleVisibility(time, targets.delays[0],
      assemblySurfaceProgress(time, targets.delays[0] + targets.durations[0] + 0.25));
    updateAssemblyParticlePose(targets, 0, time, visibility, scratch);
    return [...scratch.position.toArray(), ...scratch.quaternion.toArray(), ...scratch.scale.toArray()];
  };
  const mid = sample(targets.delays[0] + targets.durations[0] / 2);
  sample(targets.duration);
  sample(0);
  assert.deepEqual(sample(targets.delays[0] + targets.durations[0] / 2), mid);
  mesh.geometry.dispose();
  (mesh.material as THREE.Material).dispose();
});
