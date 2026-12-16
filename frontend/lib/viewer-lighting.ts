import * as THREE from "three";

/** Fit the studio to model bounds, including plans far from the world origin. */
export function createStudioLighting(bounds: THREE.Box3) {
  const studio = new THREE.Group();
  studio.name = "viewer-studio";
  const center = bounds.getCenter(new THREE.Vector3());
  const span = Math.max(bounds.getSize(new THREE.Vector3()).length(), 0.01);

  const sky = new THREE.HemisphereLight(0xeaf2ff, 0xb5a58e, 1.15);
  const key = new THREE.DirectionalLight(0xffefd9, 3.0);
  key.position.copy(center).addScaledVector(new THREE.Vector3(-0.6, 1, 0.75).normalize(), span * 2);
  key.target.position.copy(center);
  const fill = new THREE.DirectionalLight(0xdceaff, 0.65);
  fill.position.copy(center).add(new THREE.Vector3(span, span * 0.5, -span));
  fill.target.position.copy(center);
  const rim = new THREE.DirectionalLight(0xffffff, 0.8);
  rim.position.copy(center).add(new THREE.Vector3(0, span, -span));
  rim.target.position.copy(center);

  studio.add(sky, key, key.target, fill, fill.target, rim, rim.target);
  return { studio, key };
}
