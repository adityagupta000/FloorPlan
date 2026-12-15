import * as THREE from "three";
import { semanticPalette } from "./jobs";

export type AssemblyTargets = {
  targets: Float32Array;
  colors: Float32Array;
  starts: Float32Array;
  controls: Float32Array;
  delays: Float32Array;
  durations: Float32Array;
  sizes: Float32Array;
  spins: Float32Array;
  climbSteps: Float32Array;
  roles: Uint8Array;
  groundY: number;
  cubeSize: number;
  footprintMinX: number;
  footprintMinZ: number;
  footprintMaxX: number;
  footprintMaxZ: number;
  count: number;
  setupMs: number;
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
    fragmentCount: lightweight ? 400 : 600,
    pixelRatio: Math.min(devicePixelRatio, lightweight ? 1 : 1.5),
    lightweight,
  };
}

export function assemblyProgress(
  elapsed: number,
  delay: number,
  duration: number,
) {
  const progress = THREE.MathUtils.clamp(
    (elapsed - delay) / duration,
    0,
    1,
  );
  return progress * progress * (3 - 2 * progress);
}

type WeightedMesh = {
  triangles: { a: THREE.Vector3; b: THREE.Vector3; c: THREE.Vector3; area: number }[];
  area: number;
  color: THREE.Color;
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

    let color = new THREE.Color("#B8C0CC");
    let role: WeightedMesh["role"] = ASSEMBLY_ROLE.wall;
    const name = object.name.toLowerCase();
    if (name.includes("window")) {
      color = new THREE.Color("#38BDF8");
      role = ASSEMBLY_ROLE.window;
    } else if (name.includes("door")) {
      color = new THREE.Color("#C76B43");
      role = ASSEMBLY_ROLE.door;
    } else if (name.includes("floor")) {
      color = new THREE.Color("#E5D3B3");
      role = ASSEMBLY_ROLE.floor;
    }
    if (
      object.material &&
      "color" in (Array.isArray(object.material)
        ? object.material[0]
        : object.material)
    ) {
      const material = Array.isArray(object.material)
        ? object.material[0]
        : object.material;
      if (material instanceof THREE.MeshStandardMaterial)
        color = material.color.clone();
    }
    color = assemblyFragmentColor(role);
    weighted.push({ triangles, area: meshArea, color, role });
  });

  const totalArea = weighted.reduce((sum, mesh) => sum + mesh.area, 0);
  if (!weighted.length || totalArea <= 0) {
    return {
      targets: new Float32Array(0),
      colors: new Float32Array(0),
      starts: new Float32Array(0),
      controls: new Float32Array(0),
      delays: new Float32Array(0),
      durations: new Float32Array(0),
      sizes: new Float32Array(0),
      spins: new Float32Array(0),
      climbSteps: new Float32Array(0),
      roles: new Uint8Array(0),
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

  const count = Math.max(300, Math.min(requestedCount, 600));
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
  const cubeSize = THREE.MathUtils.clamp(radius * 0.012, 0.018, 0.09);
  const targets = new Float32Array(count * 3);
  const colors = new Float32Array(count * 3);
  const starts = new Float32Array(count * 3);
  const controls = new Float32Array(count * 3);
  const delays = new Float32Array(count);
  const durations = new Float32Array(count);
  const sizes = new Float32Array(count);
  const spins = new Float32Array(count);
  const climbSteps = new Float32Array(count);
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
      colors[ti] = mesh.color.r;
      colors[ti + 1] = mesh.color.g;
      colors[ti + 2] = mesh.color.b;
      roles[offset] = mesh.role;
      const role = mesh.role;

      const footprintX = size.x > 0
        ? THREE.MathUtils.clamp((tx - box.min.x) / size.x, 0, 1)
        : 0.5;
      const footprintZ = size.z > 0
        ? THREE.MathUtils.clamp((tz - box.min.z) / size.z, 0, 1)
        : 0.5;
      const outward = radius * (0.16 + random() * 0.16);
      const edgeX =
        footprintX < 0.5
          ? box.min.x - outward
          : box.max.x + outward;
      const edgeZ =
        footprintZ < 0.5
          ? box.min.z - outward
          : box.max.z + outward;
      const patchX =
        role === ASSEMBLY_ROLE.floor
          ? THREE.MathUtils.clamp(
              box.min.x +
                footprintX * size.x +
                (random() - 0.5) * radius * 0.12,
              box.min.x,
              box.max.x,
            )
          : edgeX + (random() - 0.5) * radius * 0.08;
      const patchZ =
        role === ASSEMBLY_ROLE.floor
          ? THREE.MathUtils.clamp(
              box.min.z +
                footprintZ * size.z +
                (random() - 0.5) * radius * 0.12,
              box.min.z,
              box.max.z,
            )
          : edgeZ + (random() - 0.5) * radius * 0.08;
      starts[ti] = patchX;
      starts[ti + 1] = box.min.y + cubeSize * 0.5;
      starts[ti + 2] = patchZ;
      controls[ti] =
        starts[ti] * 0.35 + tx * 0.65 + (random() - 0.5) * radius * 0.04;
      controls[ti + 1] =
        box.min.y + cubeSize * 0.5 + cubeSize * (0.15 + random() * 0.25);
      controls[ti + 2] =
        starts[ti + 2] * 0.35 + tz * 0.65 + (random() - 0.5) * radius * 0.04;

      const heightNormalized =
        size.y > 0 ? Math.max(0, Math.min(1, (ty - box.min.y) / size.y)) : 0;
      const section =
        Math.abs(Math.round(tx / Math.max(size.x / 5, 0.001))) +
        Math.abs(Math.round(tz / Math.max(size.z / 5, 0.001)));
      if (role === ASSEMBLY_ROLE.floor) {
        delays[offset] = random() * 0.18;
        durations[offset] = 1.05 + random() * 0.25;
      } else if (role === ASSEMBLY_ROLE.door || role === ASSEMBLY_ROLE.window) {
        delays[offset] =
          1.95 + heightNormalized * 0.45 + (section % 5) * 0.08 + random() * 0.22;
        durations[offset] = 1.15 + random() * 0.35;
      } else {
        delays[offset] =
          0.72 + heightNormalized * 0.95 + (section % 5) * 0.07 + random() * 0.22;
        durations[offset] = 1.35 + random() * 0.45;
      }
      climbSteps[offset] = THREE.MathUtils.clamp(
        Math.ceil(Math.max(0, ty - box.min.y) / cubeSize),
        1,
        120,
      );
      sizes[offset] = 0.72 + random() * 0.56;
      spins[offset] = (random() - 0.5) * 1.4;
      offset++;
    }
  }

  return {
    targets,
    colors,
    starts,
    controls,
    delays,
    durations,
    sizes,
    spins,
    climbSteps,
    roles,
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
