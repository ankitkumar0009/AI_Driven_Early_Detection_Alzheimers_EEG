import { useEffect, useRef } from "react";
import * as THREE from "three";

export function NeuralBrain3D({ className = "" }: { className?: string }) {
  const mountRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    let renderer: THREE.WebGLRenderer | null = null;
    let animId = 0;

    try {
      const width = container.clientWidth || 260;
      const height = container.clientHeight || 180;
      const scene = new THREE.Scene();
      const camera = new THREE.PerspectiveCamera(45, width / height, 0.1, 100);
      camera.position.z = 5.4;

      renderer = new THREE.WebGLRenderer({ alpha: true, antialias: true });
      renderer.setSize(width, height);
      renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
      container.innerHTML = "";
      container.appendChild(renderer.domElement);

      const group = new THREE.Group();
      scene.add(group);

      // Subtle cortical node cloud in ellipsoidal brain-like shell
      const nodeCount = 72;
      const positions: THREE.Vector3[] = [];
      const pointCoords: number[] = [];

      for (let i = 0; i < nodeCount; i++) {
        const u = Math.random();
        const v = Math.random();
        const theta = 2 * Math.PI * u;
        const phi = Math.acos(2 * v - 1);
        const r = 1.45 + 0.25 * Math.random();
        const x = r * Math.sin(phi) * Math.cos(theta) * 1.15;
        const y = r * Math.sin(phi) * Math.sin(theta) * 0.9;
        const z = r * Math.cos(phi) * 1.28;
        positions.push(new THREE.Vector3(x, y, z));
        pointCoords.push(x, y, z);
      }

      const ptGeo = new THREE.BufferGeometry();
      ptGeo.setAttribute("position", new THREE.Float32BufferAttribute(pointCoords, 3));
      const ptMat = new THREE.PointsMaterial({ color: 0x38bdf8, size: 0.085, transparent: true, opacity: 0.9 });
      group.add(new THREE.Points(ptGeo, ptMat));

      // Synaptic links between nearby cortical nodes
      const lineCoords: number[] = [];
      for (let i = 0; i < nodeCount; i++) {
        for (let j = i + 1; j < nodeCount; j++) {
          if (positions[i].distanceTo(positions[j]) < 1.05) {
            lineCoords.push(
              positions[i].x, positions[i].y, positions[i].z,
              positions[j].x, positions[j].y, positions[j].z
            );
          }
        }
      }
      const lineGeo = new THREE.BufferGeometry();
      lineGeo.setAttribute("position", new THREE.Float32BufferAttribute(lineCoords, 3));
      const lineMat = new THREE.LineBasicMaterial({ color: 0x60a5fa, transparent: true, opacity: 0.28 });
      group.add(new THREE.LineSegments(lineGeo, lineMat));

      const animate = () => {
        animId = requestAnimationFrame(animate);
        group.rotation.y += 0.0045;
        group.rotation.x = Math.sin(Date.now() * 0.0005) * 0.14;
        renderer?.render(scene, camera);
      };
      animate();
    } catch {
      // Graceful fallback if WebGL is unavailable
    }

    return () => {
      cancelAnimationFrame(animId);
      renderer?.dispose();
    };
  }, []);

  return (
    <div
      ref={mountRef}
      className={`relative overflow-hidden rounded-xl border border-cyan-500/20 bg-slate-950/50 ${className}`}
      aria-label="3D cortical connectivity visualization"
    />
  );
}
