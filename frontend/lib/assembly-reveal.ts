import * as THREE from "three";
import { semanticPalette } from "./jobs";

export const ASSEMBLY_PARTICLE_FADE_IN_SECONDS = 0.16;
export const ASSEMBLY_SURFACE_FADE_SECONDS = 0.55;

const ROLL_PHASE_END = 0.32;
const ROLL_RATE_RADIANS_PER_SECOND = 5.6 * Math.PI * 0.5;

export type AssemblyTargets = {
  targets: Float32Array;
  starts: Float32Array;
  controls: Float32Array;
  rollAxes: Float32Array;
  rollAngles: Float32Array;
  delays: Float32Array;
  durations: Float32Array;
  sizes: Float32Array;
  meshIndices: Uint32Array;
  meshSettleTimes: Float32Array;
  sourceMeshes: THREE.Mesh[];
  roles: Uint8Array;
  duration: number;
  groundY: number;
  cubeSize: number;
  footprintMinX: number;
  footprintMinZ: number;
  footprintMaxX: number;
  footprintMaxZ: number;
  count: number;
  setupMs: number;
};

export type AssemblyPoseScratch = {
  position: THREE.Vector3;
  quaternion: THREE.Quaternion;
  scale: THREE.Vector3;
  axis: THREE.Vector3;
  rollEndQuaternion: THREE.Quaternion;
  identityQuaternion: THREE.Quaternion;
};

export type AssemblyProfile = {
  fragmentCount: number;
  pixelRatio: number;
  lightweight: boolean;
};

export type AssemblyProfileInput = {
  hardwareConcurrency?: number;
  deviceMemory?: number;
  viewportArea: number;
  devicePixelRatio: number;
};

export const ASSEMBLY_ROLE = {
  wall: 0,
  door: 1,
  window: 2,
  floor: 3,
} as const;

export type AssemblyRole =
  (typeof ASSEMBLY_ROLE)[keyof typeof ASSEMBLY_ROLE];

export function assemblyRoleFromValue(value: number): AssemblyRole {
  if (
    value === ASSEMBLY_ROLE.wall ||
    value === ASSEMBLY_ROLE.door ||
    value === ASSEMBLY_ROLE.window ||
    value === ASSEMBLY_ROLE.floor
  ) {
    return value;
  }
  throw new RangeError(`Unknown assembly role: ${value}`);
}

export function assemblyFragmentColor(
  role: AssemblyRole,
) {
  return new THREE.Color(
    role === ASSEMBLY_ROLE.door
      ? semanticPalette.door
      : role === ASSEMBLY_ROLE.window
        ? semanticPalette.window
        : role === ASSEMBLY_ROLE.floor
          ? semanticPalette.floor
          : semanticPalette.wall,
  );
}

export function createAssemblyParticleMaterial() {
  return new THREE.MeshBasicMaterial({
    color: 0xffffff,
    vertexColors: false,
    transparent: true,
    opacity: 1,
    toneMapped: false,
  });
}

export function createAssemblyPoseScratch(): AssemblyPoseScratch {
  return {
    position: new THREE.Vector3(),
    quaternion: new THREE.Quaternion(),
    scale: new THREE.Vector3(),
    axis: new THREE.Vector3(),
    rollEndQuaternion: new THREE.Quaternion(),
    identityQuaternion: new THREE.Quaternion(),
  };
}

export function selectAssemblyProfile({
  hardwareConcurrency = 8,
  deviceMemory = 8,
  viewportArea,
  devicePixelRatio,
}: AssemblyProfileInput): AssemblyProfile {
  const lightweight =
    hardwareConcurrency <= 4 ||
    deviceMemory <= 4 ||
    viewportArea < 350000 ||
    devicePixelRatio >= 2;
  return {
    fragmentCount: lightweight ? 750 : 1800,
    pixelRatio: Math.min(devicePixelRatio, lightweight ? 1 : 1.25),
    lightweight,
  };
}

export function assemblyProgress(
  elapsed: number,
  delay: number,
  duration: number,
) {
  return smoothstep(THREE.MathUtils.clamp((elapsed - delay) / duration, 0, 1));
}

function smoothstep(value: number) {
  return value * value * (3 - 2 * value);
}

function supportHalfHeight(
  cubeSize: number,
  instanceScale: number,
  quaternion: THREE.Quaternion,
) {
  const { x, y, z, w } = quaternion;
  return (
    (cubeSize * instanceScale * 0.5) *
    (Math.abs(2 * (x * y + z * w)) +
      Math.abs(1 - 2 * (x * x + z * z)) +
      Math.abs(2 * (y * z - x * w)))
  );
}

export function updateAssemblyParticlePose(
  targets: AssemblyTargets,
  index: number,
  elapsed: number,
  visibilityProgress: number,
  scratch: AssemblyPoseScratch,
) {
  const offset = index * 3;
  const progress = assemblyProgress(
    elapsed,
    targets.delays[index],
    targets.durations[index],
  );
  const instanceScale = targets.sizes[index];
  const targetY = targets.targets[offset + 1];
  const groundY = targets.groundY;
  const { axis, position, quaternion } = scratch;
  axis.set(
    targets.rollAxes[offset],
    targets.rollAxes[offset + 1],
    targets.rollAxes[offset + 2],
  );
  scratch.rollEndQuaternion.setFromAxisAngle(axis, targets.rollAngles[index]);

  if (progress < ROLL_PHASE_END) {
    const roll = smoothstep(progress / ROLL_PHASE_END);
    const inverse = 1 - roll;
    const currentAngle = targets.rollAngles[index] * roll;
    quaternion.setFromAxisAngle(axis, currentAngle);

    position.x =
      inverse * inverse * targets.starts[offset] +
      2 * inverse * roll * targets.controls[offset] +
      roll * roll * targets.targets[offset];
    position.z =
      inverse * inverse * targets.starts[offset + 2] +
      2 * inverse * roll * targets.controls[offset + 2] +
      roll * roll * targets.targets[offset + 2];

    const support = supportHalfHeight(
      targets.cubeSize,
      instanceScale,
      quaternion,
    );
    const endSupport = supportHalfHeight(
      targets.cubeSize,
      instanceScale,
      scratch.rollEndQuaternion,
    );
    const endY = groundY + endSupport;
    const pathY =
      inverse * inverse * targets.starts[offset + 1] +
      2 * inverse * roll * targets.controls[offset + 1] +
      roll * roll * endY;
    position.y =
      Math.max(groundY + support, pathY) +
      Math.sin(Math.PI * roll) * targets.cubeSize * 0.18;
  } else {
    const climb = THREE.MathUtils.clamp(
      (progress - ROLL_PHASE_END) / (1 - ROLL_PHASE_END),
      0,
      1,
    );
    quaternion
      .copy(scratch.rollEndQuaternion)
      .slerp(scratch.identityQuaternion, climb);

    const support = supportHalfHeight(
      targets.cubeSize,
      instanceScale,
      quaternion,
    );
    const identitySupport = targets.cubeSize * instanceScale * 0.5;
    const totalRise = Math.max(0, targetY - groundY - identitySupport);
    const climbed = totalRise * smoothstep(climb);

    position.x = targets.targets[offset];
    position.y = groundY + support + climbed;
    position.z = targets.targets[offset + 2];
  }

  scratch.scale.setScalar(instanceScale * visibilityProgress);
}

export function assemblySurfaceProgress(elapsed: number, settleTime: number) {
  return assemblyProgress(elapsed, settleTime, ASSEMBLY_SURFACE_FADE_SECONDS);
}

export function assemblyParticleVisibility(
  elapsed: number,
  delay: number,
  surfaceProgress: number,
) {
  const fadeIn = assemblyProgress(
    elapsed,
    delay,
    ASSEMBLY_PARTICLE_FADE_IN_SECONDS,
  );
  return fadeIn * (1 - THREE.MathUtils.clamp(surfaceProgress, 0, 1));
}

type WeightedMesh = {
  mesh: THREE.Mesh;
  triangles: { a: THREE.Vector3; b: THREE.Vector3; c: THREE.Vector3; area: number }[];
  area: number;
  role: AssemblyRole;
};

function mulberry32(seed: number) {
  let value = seed >>> 0;
  return () => {
    value |= 0;
    value = (value + 0x6d2b79f5) | 0;
    let t = Math.imul(value ^ (value >>> 15), 1 | value);
    t = t + Math.imul(t ^ (t >>> 7), 61 | t) ^ t;
    value = t ^ (t >>> 14);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function buildAssemblyTargets(
  root: THREE.Object3D,
  requestedCount = 2500,
  seed = 0x13579bdf,
): AssemblyTargets {
  const started = performance.now();
  root.updateWorldMatrix(true, true);
  const weighted: WeightedMesh[] = [];
  const random = mulberry32(seed);
  const pointA = new THREE.Vector3();
  const pointB = new THREE.Vector3();
  const pointC = new THREE.Vector3();
  const edgeA = new THREE.Vector3();
  const edgeB = new THREE.Vector3();
  const normal = new THREE.Vector3();

  root.traverse((object) => {
    if (!(object instanceof THREE.Mesh) || !object.geometry) return;
    const geometry = object.geometry;
    const position = geometry.getAttribute("position");
    if (!position) return;
    const index = geometry.index;
    const triangleCount = index ? index.count / 3 : position.count / 3;
    const triangles: WeightedMesh["triangles"] = [];
    let meshArea = 0;
    for (let t = 0; t < triangleCount; t++) {
      const ia = index ? index.getX(t * 3) : t * 3;
      const ib = index ? index.getX(t * 3 + 1) : t * 3 + 1;
      const ic = index ? index.getX(t * 3 + 2) : t * 3 + 2;
      pointA.fromBufferAttribute(position, ia).applyMatrix4(object.matrixWorld);
      pointB.fromBufferAttribute(position, ib).applyMatrix4(object.matrixWorld);
      pointC.fromBufferAttribute(position, ic).applyMatrix4(object.matrixWorld);
      edgeA.subVectors(pointB, pointA);
      edgeB.subVectors(pointC, pointA);
      const area = normal.crossVectors(edgeA, edgeB).length() * 0.5;
      if (!Number.isFinite(area) || area <= 1e-10) continue;
      triangles.push({
        a: pointA.clone(),
        b: pointB.clone(),
        c: pointC.clone(),
        area,
      });
      meshArea += area;
    }
    if (!triangles.length) return;

    let role: WeightedMesh["role"] = ASSEMBLY_ROLE.wall;
    const name = object.name.toLowerCase();
    if (name.includes("window")) {
      role = ASSEMBLY_ROLE.window;
    } else if (name.includes("door")) {
      role = ASSEMBLY_ROLE.door;
    } else if (name.includes("floor")) {
      role = ASSEMBLY_ROLE.floor;
    }
    weighted.push({ mesh: object, triangles, area: meshArea, role });
  });

  const totalArea = weighted.reduce((sum, mesh) => sum + mesh.area, 0);
  if (!weighted.length || totalArea <= 0) {
    return {
      targets: new Float32Array(0),
      starts: new Float32Array(0),
      controls: new Float32Array(0),
      rollAxes: new Float32Array(0),
      rollAngles: new Float32Array(0),
      delays: new Float32Array(0),
      durations: new Float32Array(0),
      sizes: new Float32Array(0),
      meshIndices: new Uint32Array(0),
      meshSettleTimes: new Float32Array(0),
      sourceMeshes: [],
      roles: new Uint8Array(0),
      duration: 0,
      groundY: 0,
      cubeSize: 0,
      footprintMinX: 0,
      footprintMinZ: 0,
      footprintMaxX: 0,
      footprintMaxZ: 0,
      count: 0,
      setupMs: performance.now() - started,
    };
  }

  const count = Math.max(300, Math.min(requestedCount, 2500));
  const allocations = new Array(weighted.length).fill(0);
  const basePerMesh = Math.max(1, Math.min(10, Math.floor(count / weighted.length)));
  let allocated = 0;
  for (let i = 0; i < weighted.length && allocated < count; i++) {
    const meshCount = Math.min(basePerMesh, count - allocated);
    allocations[i] = meshCount;
    allocated += meshCount;
  }
  let remaining = count - allocated;
  if (remaining > 0) {
    const cumulative: number[] = [];
    let running = 0;
    for (const mesh of weighted) {
      running += mesh.area / totalArea;
      cumulative.push(running);
    }
    for (let i = 0; i < remaining; i++) {
      const pick = random();
      let meshIndex = weighted.length - 1;
      for (let j = 0; j < cumulative.length; j++) {
        if (pick <= cumulative[j]) {
          meshIndex = j;
          break;
        }
      }
      allocations[meshIndex]++;
    }
  }

  const box = new THREE.Box3();
  weighted.forEach((mesh) =>
    mesh.triangles.forEach((triangle) =>
      box.expandByPoint(triangle.a).expandByPoint(triangle.b).expandByPoint(triangle.c),
    ),
  );
  const center = box.getCenter(new THREE.Vector3());
  const size = box.getSize(new THREE.Vector3());
  const radius = Math.max(size.length(), 0.001);
  const cubeSize = THREE.MathUtils.clamp(radius * 0.015, 0.025, 0.11);
  const courseCount = THREE.MathUtils.clamp(
    Math.round(size.y / Math.max(cubeSize, 0.001)),
    11,
    40,
  );
  const targets = new Float32Array(count * 3);
  const starts = new Float32Array(count * 3);
  const controls = new Float32Array(count * 3);
  const rollAxes = new Float32Array(count * 3);
  const rollAngles = new Float32Array(count);
  const delays = new Float32Array(count);
  const durations = new Float32Array(count);
  const sizes = new Float32Array(count);
  const meshIndices = new Uint32Array(count);
  const meshSettleTimes = new Float32Array(weighted.length);
  const roles = new Uint8Array(count);
  let offset = 0;

  for (let meshIndex = 0; meshIndex < weighted.length; meshIndex++) {
    const mesh = weighted[meshIndex];
    let meshTriangleArea = 0;
    const triangleCumulative: number[] = [];
    for (const triangle of mesh.triangles) {
      meshTriangleArea += triangle.area;
      triangleCumulative.push(meshTriangleArea);
    }
    for (let i = 0; i < allocations[meshIndex]; i++) {
      const pick = random() * meshTriangleArea;
      let triangleIndex = mesh.triangles.length - 1;
      for (let j = 0; j < triangleCumulative.length; j++) {
        if (pick <= triangleCumulative[j]) {
          triangleIndex = j;
          break;
        }
      }
      const triangle = mesh.triangles[triangleIndex];
      const r1 = Math.sqrt(random());
      const r2 = random();
      const a = 1 - r1;
      const b = r1 * (1 - r2);
      const c = r1 * r2;
      const tx = triangle.a.x * a + triangle.b.x * b + triangle.c.x * c;
      const ty = triangle.a.y * a + triangle.b.y * b + triangle.c.y * c;
      const tz = triangle.a.z * a + triangle.b.z * b + triangle.c.z * c;
      const ti = offset * 3;
      targets[ti] = tx;
      targets[ti + 1] = ty;
      targets[ti + 2] = tz;
      roles[offset] = mesh.role;
      meshIndices[offset] = meshIndex;
      const role = mesh.role;

      const footprintX = size.x > 0
        ? THREE.MathUtils.clamp((tx - box.min.x) / size.x, 0, 1)
        : 0.5;
      const footprintZ = size.z > 0
        ? THREE.MathUtils.clamp((tz - box.min.z) / size.z, 0, 1)
        : 0.5;
      const outward = radius * (0.02 + random() * 0.03);
      const tangent = (random() - 0.5) * radius * 0.025;
      const instanceScale = 0.72 + random() * 0.56;
      sizes[offset] = instanceScale;
      let patchX = THREE.MathUtils.clamp(
        box.min.x +
          footprintX * size.x +
          (random() - 0.5) * radius * 0.04,
        box.min.x,
        box.max.x,
      );
      let patchZ = THREE.MathUtils.clamp(
        box.min.z +
          footprintZ * size.z +
          (random() - 0.5) * radius * 0.04,
        box.min.z,
        box.max.z,
      );
      if (role !== ASSEMBLY_ROLE.floor) {
        let edge = 0;
        let edgeDistance = tx - box.min.x;
        if (box.max.x - tx < edgeDistance) {
          edge = 1;
          edgeDistance = box.max.x - tx;
        }
        if (tz - box.min.z < edgeDistance) {
          edge = 2;
          edgeDistance = tz - box.min.z;
        }
        if (box.max.z - tz < edgeDistance) edge = 3;
        if (edge === 0) {
          patchX = box.min.x - outward;
          patchZ = THREE.MathUtils.clamp(tz + tangent, box.min.z, box.max.z);
        } else if (edge === 1) {
          patchX = box.max.x + outward;
          patchZ = THREE.MathUtils.clamp(tz + tangent, box.min.z, box.max.z);
        } else if (edge === 2) {
          patchX = THREE.MathUtils.clamp(tx + tangent, box.min.x, box.max.x);
          patchZ = box.min.z - outward;
        } else {
          patchX = THREE.MathUtils.clamp(tx + tangent, box.min.x, box.max.x);
          patchZ = box.max.z + outward;
        }
      }
      starts[ti] = patchX;
      starts[ti + 1] =
        box.min.y +
        cubeSize * instanceScale * 0.5 +
        cubeSize * (0.5 + random() * 3.5);
      starts[ti + 2] = patchZ;
      controls[ti] =
        starts[ti] * 0.35 + tx * 0.65 + (random() - 0.5) * radius * 0.04;
      controls[ti + 1] =
        box.min.y + cubeSize * (1.5 + random() * 2.5);
      controls[ti + 2] =
        starts[ti + 2] * 0.35 + tz * 0.65 + (random() - 0.5) * radius * 0.04;

      const heightNormalized =
        size.y > 0 ? Math.max(0, Math.min(1, (ty - box.min.y) / size.y)) : 0;
      const section =
        Math.floor(footprintX * 5) + Math.floor(footprintZ * 5);
      const course =
        Math.min(
          courseCount - 1,
          Math.floor(heightNormalized * courseCount),
        );
      if (role === ASSEMBLY_ROLE.floor) {
        delays[offset] = random() * 0.18;
        durations[offset] = 1.6 + random() * 0.2;
      } else if (role === ASSEMBLY_ROLE.door || role === ASSEMBLY_ROLE.window) {
        delays[offset] =
          1.85 + heightNormalized * 0.15 + (section % 5) * 0.035 + random() * 0.08;
        durations[offset] = 3.2 + random() * 0.2;
      } else {
        delays[offset] =
          0.35 +
          (course / Math.max(courseCount - 1, 1)) * 0.65 +
          (section % 5) * 0.015 +
          random() * 0.05;
        durations[offset] = 4.9 + random() * 0.2;
      }
      meshSettleTimes[meshIndex] = Math.max(
        meshSettleTimes[meshIndex],
        delays[offset] + durations[offset],
      );
      const horizontalDistance = Math.hypot(
        tx - patchX,
        tz - patchZ,
      );
      if (horizontalDistance > 1e-8) {
        rollAxes[ti] = -(tz - patchZ) / horizontalDistance;
        rollAxes[ti + 2] = (tx - patchX) / horizontalDistance;
      } else {
        rollAxes[ti + 2] = 1;
      }
      rollAngles[offset] = Math.min(
        horizontalDistance / Math.max(cubeSize, 0.018),
        (ROLL_RATE_RADIANS_PER_SECOND * durations[offset]) /
          ((1.5 * 1.5) / ROLL_PHASE_END),
      );
      offset++;
    }
  }

  let latestSettleTime = 0;
  for (const settleTime of meshSettleTimes) {
    latestSettleTime = Math.max(latestSettleTime, settleTime);
  }

  return {
    targets,
    starts,
    controls,
    rollAxes,
    rollAngles,
    delays,
    durations,
    sizes,
    meshIndices,
    meshSettleTimes,
    sourceMeshes: weighted.map((mesh) => mesh.mesh),
    roles,
    duration: latestSettleTime + ASSEMBLY_SURFACE_FADE_SECONDS,
    groundY: box.min.y,
    cubeSize,
    footprintMinX: box.min.x,
    footprintMinZ: box.min.z,
    footprintMaxX: box.max.x,
    footprintMaxZ: box.max.z,
    count: offset,
    setupMs: performance.now() - started,
  };
}
