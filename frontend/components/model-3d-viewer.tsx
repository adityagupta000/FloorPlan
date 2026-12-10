"use client";

import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { HostedOpening, Job } from "@/lib/jobs";

type ViewMode = "perspective" | "top" | "front";

export function Model3DViewer({
  url,
  openings,
  job,
}: {
  url: string;
  openings: HostedOpening[];
  job: Job;
}) {
  const host = useRef<HTMLDivElement>(null);
  const [error, setError] = useState("");
  const [view, setView] = useState<ViewMode>("perspective");
  const [selectedOpening, setSelectedOpening] = useState(
    openings[0]?.opening_id || "",
  );

  useEffect(() => {
    if (!openings.some((opening) => opening.opening_id === selectedOpening))
      setSelectedOpening(openings[0]?.opening_id || "");
  }, [openings, selectedOpening]);

  useEffect(() => {
    const node = host.current;
    if (!node) return;
    node.setAttribute("aria-busy", "true");
    setError("");

    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true });
    } catch {
      setError(
        "3D preview unavailable on this device. The model can still be downloaded.",
      );
      return;
    }

    const dark = document.documentElement.classList.contains("dark");
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(dark ? 0x17191c : 0xf1f2f3);
    scene.add(
      new THREE.HemisphereLight(
        0xffffff,
        dark ? 0x34404a : 0x9aa5ac,
        2.25,
      ),
    );
    const key = new THREE.DirectionalLight(0xffffff, 2.4);
    key.position.set(6, 10, 8);
    scene.add(key);
    const fill = new THREE.DirectionalLight(0xcfe8ff, 1.1);
    fill.position.set(-8, 5, -6);
    scene.add(fill);

    let camera:
      | THREE.PerspectiveCamera
      | THREE.OrthographicCamera = new THREE.PerspectiveCamera(
      42,
      1,
      0.01,
      10000,
    );
    let controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.screenSpacePanning = true;
    controls.mouseButtons.LEFT = THREE.MOUSE.ROTATE;
    controls.mouseButtons.RIGHT = THREE.MOUSE.PAN;
    controls.touches.ONE = THREE.TOUCH.ROTATE;
    controls.touches.TWO = THREE.TOUCH.DOLLY_PAN;
    node.appendChild(renderer.domElement);

    const disposeObject = (obj: THREE.Object3D) =>
      obj.traverse((object) => {
        if (object instanceof THREE.Mesh) {
          object.geometry.dispose();
          for (const material of [object.material].flat())
            material.dispose();
        }
      });

    let active = true;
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
          let color = 0x777d82;
          if (name.includes("window")) color = 0x4ba3bd;
          else if (name.includes("door")) color = 0x9a5b45;
          else if (name.includes("floor")) color = 0xd4b47a;
          object.material = new THREE.MeshStandardMaterial({
            color,
            roughness: name.includes("window") ? 0.22 : 0.68,
            metalness: name.includes("window") ? 0.12 : 0.02,
            side: THREE.DoubleSide,
          });
        });

        scene.add(gltf.scene);
        const box = new THREE.Box3().setFromObject(gltf.scene);
        const center = box.getCenter(new THREE.Vector3());
        const size = box.getSize(new THREE.Vector3());
        const radius = Math.max(size.length(), 0.001);

        controls.dispose();
        let nextCamera:
          | THREE.PerspectiveCamera
          | THREE.OrthographicCamera;

        if (view === "top") {
          const aspect = node.clientWidth / Math.max(node.clientHeight, 1);
          const half = radius * 0.56;
          nextCamera = new THREE.OrthographicCamera(
            -half * aspect,
            half * aspect,
            half,
            -half,
            radius / 1000,
            radius * 20,
          );
          nextCamera.position.set(center.x, center.y + radius * 1.4, center.z);
          nextCamera.up.set(0, 0, -1);
          nextCamera.lookAt(center);
        } else if (view === "front") {
          const aspect = node.clientWidth / Math.max(node.clientHeight, 1);
          const half = radius * 0.58;
          nextCamera = new THREE.OrthographicCamera(
            -half * aspect,
            half * aspect,
            half,
            -half,
            radius / 1000,
            radius * 20,
          );
          const selected = openings.find(
            (opening) => opening.opening_id === selectedOpening,
          );
          let openingCenter = center;
          if (selected) {
            const x =
              box.min.x +
              ((selected.center[0] + 0.5) / job.width_px) * size.x;
            const z =
              box.min.z +
              ((selected.center[1] + 0.5) / job.height_px) * size.z;
            openingCenter = new THREE.Vector3(x, center.y, z);
          }
          const tangent = selected
            ? new THREE.Vector3(
                selected.axis[0],
                0,
                selected.axis[1],
              ).normalize()
            : new THREE.Vector3(1, 0, 0);
          const normal = new THREE.Vector3(
            -tangent.z,
            0,
            tangent.x,
          ).normalize();
          nextCamera.position
            .copy(openingCenter)
            .add(normal.multiplyScalar(radius * 1.5));
          nextCamera.up.set(0, 1, 0);
          nextCamera.lookAt(openingCenter);
          controls = new OrbitControls(nextCamera, renderer.domElement);
          controls.enableRotate = false;
        } else {
          nextCamera = new THREE.PerspectiveCamera(
            42,
            1,
            radius / 1000,
            radius * 20,
          );
          nextCamera.position
            .copy(center)
            .add(new THREE.Vector3(0.85, 0.9, 1).multiplyScalar(radius));
          nextCamera.lookAt(center);
        }

        camera = nextCamera;
        if (view !== "front") {
          controls = new OrbitControls(camera, renderer.domElement);
          controls.enableRotate = view === "top" ? false : true;
        }
        controls.enableDamping = true;
        controls.screenSpacePanning = true;
        controls.target.copy(
          view === "front"
            ? (camera.position.clone().multiplyScalar(0) as THREE.Vector3)
            : center,
        );
        if (view === "front") {
          const selected = openings.find(
            (opening) => opening.opening_id === selectedOpening,
          );
          let openingCenter = center;
          if (selected) {
            const x =
              box.min.x +
              ((selected.center[0] + 0.5) / job.width_px) * size.x;
            const z =
              box.min.z +
              ((selected.center[1] + 0.5) / job.height_px) * size.z;
            openingCenter = new THREE.Vector3(x, center.y, z);
          }
          controls.target.copy(openingCenter);
        }
        controls.update();
        node.setAttribute("aria-busy", "false");
      },
      undefined,
      () => {
        if (active) setError("Model preview could not be loaded.");
      },
    );

    const resize = new ResizeObserver(() => {
      renderer.setSize(node.clientWidth, node.clientHeight);
      if (camera instanceof THREE.PerspectiveCamera) {
        camera.aspect = node.clientWidth / Math.max(node.clientHeight, 1);
      } else {
        const aspect = node.clientWidth / Math.max(node.clientHeight, 1);
        camera.left = -camera.top * aspect;
        camera.right = camera.top * aspect;
      }
      camera.updateProjectionMatrix();
    });
    resize.observe(node);

    const keydown = (event: KeyboardEvent) => {
      if (!["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"].includes(event.key))
        return;
      event.preventDefault();
      const pan = new THREE.Vector3();
      if (event.key === "ArrowLeft") pan.x -= 0.05;
      if (event.key === "ArrowRight") pan.x += 0.05;
      if (event.key === "ArrowUp") pan.y += 0.05;
      if (event.key === "ArrowDown") pan.y -= 0.05;
      camera.position.add(pan);
      controls.target.add(pan);
      controls.update();
    };
    renderer.domElement.tabIndex = 0;
    renderer.domElement.setAttribute(
      "aria-label",
      "Interactive 3D model preview",
    );
    renderer.domElement.addEventListener("keydown", keydown);
    renderer.setAnimationLoop(() => {
      controls.update();
      renderer.render(scene, camera);
    });

    return () => {
      active = false;
      resize.disconnect();
      renderer.setAnimationLoop(null);
      disposeObject(scene);
      controls.dispose();
      renderer.dispose();
      renderer.domElement.removeEventListener("keydown", keydown);
      renderer.domElement.remove();
    };
  }, [url, openings, job, view, selectedOpening]);

  return (
    <>
      <div className="controls" aria-label="3D view controls">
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
                  {opening.kind} — {(
                    opening.width_px *
                    (job.scale_m_per_px ??
                      5.12 / Math.max(job.width_px, job.height_px))
                  ).toFixed(3)} m {job.scale_mode || "estimated"}
                </option>
              ))}
            </select>
          </label>
        )}
      </div>
      <div
        ref={host}
        style={{ height: 360, maxWidth: "100%", width: "100%" }}
        aria-label="3D model preview"
      />
      {error && <p role="alert">{error}</p>}
      <button
        type="button"
        onClick={() =>
          host.current
            ?.requestFullscreen()
            .catch(() => setError("Fullscreen unavailable"))
        }
      >
        Fullscreen preview
      </button>
    </>
  );
}
