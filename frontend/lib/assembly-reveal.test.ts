import assert from "node:assert/strict";
import test from "node:test";
import * as THREE from "three";
import { buildAssemblyTargets } from "./assembly-reveal";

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
  assert.equal(targets.colors.length, 2500 * 3);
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
