import assert from "node:assert/strict";
import test from "node:test";
import * as THREE from "three";
import {
  ASSEMBLY_PARTICLE_FADE_IN_SECONDS,
  ASSEMBLY_ROLE,
  ASSEMBLY_SURFACE_FADE_SECONDS,
  assemblyParticleVisibility,
  assemblyFragmentColor,
  assemblyRoleFromValue,
  assemblyProgress,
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

test("keeps the rolling-to-climb trajectory continuous at 240 Hz", (context) => {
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
