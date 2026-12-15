import assert from "node:assert/strict";
import test from "node:test";
import * as THREE from "three";
import {
  ASSEMBLY_ROLE,
  assemblyFragmentColor,
  assemblyRoleFromValue,
  assemblyProgress,
  buildAssemblyTargets,
  createAssemblyParticleMaterial,
  selectAssemblyProfile,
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
  assert.equal(targets.count, 600);
  assert.equal(targets.targets.length, 600 * 3);
  assert.equal(targets.colors.length, 600 * 3);
  assert.ok(targets.targets.every((value) => Number.isFinite(value)));
  assert.ok(targets.starts.every((value) => Number.isFinite(value)));
  assert.ok(targets.controls.every((value) => Number.isFinite(value)));
  assert.ok(targets.groundY < 1);
  assert.ok(targets.cubeSize > 0);
  for (let i = 0; i < targets.count; i++) {
    assert.ok(
      Math.abs(
        targets.starts[i * 3 + 1] -
          (targets.groundY + targets.cubeSize * 0.5),
      ) < 1e-6,
    );
  }

  let windowSamples = 0;
  for (let i = 0; i < targets.count; i++) {
    const r = targets.colors[i * 3];
    const g = targets.colors[i * 3 + 1];
    const b = targets.colors[i * 3 + 2];
    if (r < 0.15 && g > 0.5 && b > 0.7) windowSamples++;
  }
  assert.ok(windowSamples >= 10);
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
  assert.equal(targets.count, 600);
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
    fragmentCount: 600,
    pixelRatio: 1,
    lightweight: false,
  });
  assert.deepEqual(lightweight, {
    fragmentCount: 400,
    pixelRatio: 1,
    lightweight: true,
  });
});

test("uses elapsed-time smoothing independent of frame rate", () => {
  assert.equal(assemblyProgress(0, 1, 2), 0);
  assert.equal(assemblyProgress(2, 1, 2), 0.5);
  assert.equal(assemblyProgress(4, 1, 2), 1);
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
