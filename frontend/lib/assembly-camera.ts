import * as THREE from "three";

export function createAssemblyCameraTour(position: THREE.Vector3, target: THREE.Vector3, bounds: THREE.Box3) {
  return {
    startOffset: new THREE.Spherical().setFromVector3(position.clone().sub(target)),
    startTarget: target.clone(),
    endTarget: bounds.getCenter(new THREE.Vector3()),
    position: new THREE.Vector3(),
    target: new THREE.Vector3(),
    spherical: new THREE.Spherical(),
  };
}

export type AssemblyCameraTour = ReturnType<typeof createAssemblyCameraTour>;

/** A restrained 100-degree orbit, easing to rest at both ends. No frame accumulation. */
export function sampleAssemblyCameraTour(tour: AssemblyCameraTour, progress: number) {
  const t = THREE.MathUtils.clamp(progress, 0, 1);
  const eased = t * t * t * (t * (t * 6 - 15) + 10);
  tour.target.lerpVectors(tour.startTarget, tour.endTarget, eased);
  tour.spherical.copy(tour.startOffset);
  tour.spherical.theta += THREE.MathUtils.degToRad(100) * eased;
  // Slightly higher in the middle reveals room interiors as the walls rise.
  tour.spherical.phi -= Math.min(tour.startOffset.phi * 0.2, 0.1) * Math.sin(Math.PI * eased);
  tour.position.setFromSpherical(tour.spherical).add(tour.target);
  return tour;
}
