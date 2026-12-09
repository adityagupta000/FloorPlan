"use client";
import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
export function Model3DViewer({ url }: { url: string }) {
  const host = useRef<HTMLDivElement>(null),
    [error, setError] = useState("");
  useEffect(() => {
    const node = host.current!;
    node.setAttribute("aria-busy","true");
    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true });
    } catch {
      setError(
        "3D preview unavailable on this device. The model can still be downloaded.",
      );
      return;
    }
    let active = true;
    setError("");
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0xeae9e5);
    const camera = new THREE.PerspectiveCamera(42, 1, 0.01, 10000);
    const controls = new OrbitControls(camera, renderer.domElement);
    node.appendChild(renderer.domElement);
    scene.add(new THREE.HemisphereLight(0xffffff, 0xc5b5a5, 2));
    const light = new THREE.DirectionalLight(0xffffff, 2);
    light.position.set(4, 8, 6);
    scene.add(light);
    const dispose = (obj: THREE.Object3D) =>
      obj.traverse((o) => {
        if (o instanceof THREE.Mesh) {
          o.geometry.dispose();
          for (const m of [o.material].flat()) m.dispose();
        }
      });
    new GLTFLoader().load(
      url,
      (g) => {
        if (!active) {
          dispose(g.scene);
          return;
        }
        const box = new THREE.Box3().setFromObject(g.scene),
          center = box.getCenter(new THREE.Vector3()),
          r = box.getSize(new THREE.Vector3()).length();
        scene.add(g.scene);
        camera.position
          .copy(center)
          .add(new THREE.Vector3(0.85, 0.9, 1).multiplyScalar(r));
        camera.near = r / 1000;
        camera.far = r * 20;
        camera.updateProjectionMatrix();
        controls.target.copy(center);
        controls.update();
        node.setAttribute("aria-busy","false");
      },
      undefined,
      () => {
        if (active) setError("Model preview could not be loaded.");
      },
    );
    const resize = new ResizeObserver(() => {
      renderer.setSize(node.clientWidth, node.clientHeight);
      camera.aspect = node.clientWidth / node.clientHeight;
      camera.updateProjectionMatrix();
    });
    resize.observe(node);
    renderer.setAnimationLoop(() => renderer.render(scene, camera));
    return () => {
      active = false;
      resize.disconnect();
      renderer.setAnimationLoop(null);
      dispose(scene);
      controls.dispose();
      renderer.dispose();
      renderer.domElement.remove();
    };
  }, [url]);
  return (
    <>
      <div ref={host} style={{ height: 360 }} aria-label="3D model preview" />
      {error && <p role="alert">{error}</p>}
      <button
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
