"use client";

/**
 * Live 3D preview of a Scene Builder SceneSpec using @react-three/fiber.
 *
 * frameloop="demand" means the canvas only re-renders when invalidated —
 * no continuous 60fps loop stealing CPU and locking screenshots. We
 * invalidate() every time the spec or scrub time changes, so motion still
 * plays through the timeline slider.
 */
import { useMemo, useRef, useEffect } from "react";
import { Canvas, useThree } from "@react-three/fiber";
import { OrbitControls, Grid } from "@react-three/drei";
import { BufferGeometry, Float32BufferAttribute, Group, Mesh } from "three";
import type { SceneSpec, SceneObjectSpec } from "@/lib/api";

interface SceneViewportProps {
  spec: SceneSpec | null;
  tNorm: number;
}

function sampleKeyframes(kfs: SceneObjectSpec["keyframes"], t: number) {
  if (!kfs || kfs.length === 0) {
    return { loc: [0,0,0] as [number,number,number], rot: [0,0,0] as [number,number,number], scale: [1,1,1] as [number,number,number] };
  }
  if (kfs.length === 1) {
    return { loc: kfs[0].loc, rot: kfs[0].rot_euler, scale: kfs[0].scale };
  }
  let i0 = 0;
  for (let i = 0; i < kfs.length - 1; i++) {
    if (kfs[i].t <= t && kfs[i + 1].t >= t) { i0 = i; break; }
    if (kfs[i + 1].t < t) i0 = i + 1;
  }
  const i1 = Math.min(i0 + 1, kfs.length - 1);
  const k0 = kfs[i0]; const k1 = kfs[i1];
  const span = Math.max(k1.t - k0.t, 1e-6);
  const a = Math.max(0, Math.min(1, (t - k0.t) / span));
  const mix = (a0: number, a1: number) => a0 + (a1 - a0) * a;
  return {
    loc: [mix(k0.loc[0], k1.loc[0]), mix(k0.loc[1], k1.loc[1]), mix(k0.loc[2], k1.loc[2])] as [number,number,number],
    rot: [mix(k0.rot_euler[0], k1.rot_euler[0]), mix(k0.rot_euler[1], k1.rot_euler[1]), mix(k0.rot_euler[2], k1.rot_euler[2])] as [number,number,number],
    scale: [mix(k0.scale[0], k1.scale[0]), mix(k0.scale[1], k1.scale[1]), mix(k0.scale[2], k1.scale[2])] as [number,number,number],
  };
}

function SceneObjectMesh({ obj, t }: { obj: SceneObjectSpec; t: number }) {
  const ref = useRef<Mesh | Group>(null);
  const transform = sampleKeyframes(obj.keyframes, t);

  // Imperatively set every render; no useFrame needed with frameloop="demand".
  useEffect(() => {
    if (!ref.current) return;
    ref.current.position.set(...transform.loc);
    ref.current.rotation.set(...transform.rot);
    ref.current.scale.set(...transform.scale);
  }, [transform.loc, transform.rot, transform.scale]);

  const color = ({
    paper_white: "#f5f5f0", concrete: "#6b6b6e", emissive_neon: "#ff3388",
    forest_floor: "#2a2010", bark_green: "#1d401c", chrome: "#dddddd",
    studio_white: "#f3f3f3", warm_wall: "#b08866",
  } as Record<string,string>)[obj.material] || "#aaaaaa";

  switch (obj.template.toLowerCase()) {
    case "paper_plane":
      return <mesh ref={ref as React.Ref<Mesh>}><coneGeometry args={[0.3, 0.6, 3]} /><meshStandardMaterial color={color} roughness={0.8} /></mesh>;
    case "sphere": case "uv_sphere":
      return <mesh ref={ref as React.Ref<Mesh>}><sphereGeometry args={[0.5, 24, 24]} /><meshStandardMaterial color={color} metalness={obj.material === "chrome" ? 1 : 0} roughness={obj.material === "chrome" ? 0.1 : 0.5} /></mesh>;
    case "cylinder":
      return <mesh ref={ref as React.Ref<Mesh>}><cylinderGeometry args={[0.4, 0.4, 1, 24]} /><meshStandardMaterial color={color} /></mesh>;
    case "plane": case "floor":
      return <mesh ref={ref as React.Ref<Mesh>} rotation={[-Math.PI / 2, 0, 0]}><planeGeometry args={[1, 1]} /><meshStandardMaterial color={color} /></mesh>;
    case "city_block":
      return (
        <group ref={ref as React.Ref<Group>}>
          {Array.from({ length: 25 }).map((_, i) => {
            const x = (i % 5) * 2 - 4;
            const y = Math.floor(i / 5) * 2 - 4;
            const h = 1 + (i * 0.37 % 2);
            return (
              <mesh key={i} position={[x, h / 2, y]}>
                <boxGeometry args={[0.8, h, 0.8]} />
                <meshStandardMaterial color="#1b1830" emissive="#ff3388" emissiveIntensity={0.15} />
              </mesh>
            );
          })}
        </group>
      );
    case "tree_grove":
      return (
        <group ref={ref as React.Ref<Group>}>
          {Array.from({ length: 12 }).map((_, i) => {
            const seed = i * 1013;
            const x = ((seed % 120) - 60) / 10;
            const y = (((seed * 7) % 120) - 60) / 10;
            const h = 2 + ((seed * 3) % 20) / 10;
            return (
              <mesh key={i} position={[x, h / 2, y]}>
                <coneGeometry args={[0.6, h, 8]} />
                <meshStandardMaterial color="#1d401c" />
              </mesh>
            );
          })}
        </group>
      );
    case "room_shell":
      return <mesh ref={ref as React.Ref<Mesh>}><boxGeometry args={[8, 5, 8]} /><meshStandardMaterial color="#b08866" side={2} /></mesh>;
    case "box": case "cube": default:
      return <mesh ref={ref as React.Ref<Mesh>}><boxGeometry args={[1, 1, 1]} /><meshStandardMaterial color={color} /></mesh>;
  }
}

function CameraPathLine({ spec }: { spec: SceneSpec }) {
  const geom = useMemo(() => {
    const g = new BufferGeometry();
    const pts: number[] = [];
    spec.camera_track.forEach((k) => { pts.push(k.loc[0], k.loc[2], -k.loc[1]); });
    g.setAttribute("position", new Float32BufferAttribute(pts, 3));
    return g;
  }, [spec]);
  return (
    <line>
      <primitive object={geom} attach="geometry" />
      <lineBasicMaterial color="#8ab4ff" />
    </line>
  );
}

/** Calls invalidate() whenever the scene scrub time changes — this re-draws
 * the canvas on demand instead of running a 60fps loop. */
function Invalidator({ trigger }: { trigger: number }) {
  const invalidate = useThree((s) => s.invalidate);
  useEffect(() => { invalidate(); }, [trigger, invalidate]);
  return null;
}

export default function SceneViewport({ spec, tNorm }: SceneViewportProps) {
  const t = spec ? tNorm * spec.duration : 0;
  return (
    <Canvas
      frameloop="demand"
      camera={{ position: [6, 5, 6], fov: 45 }}
      dpr={[1, 1.5]}
      gl={{ antialias: true, powerPreference: "high-performance" }}
    >
      <ambientLight intensity={0.6} />
      <directionalLight position={[5, 10, 5]} intensity={1.2} />
      <Grid args={[20, 20]} cellColor="#2a2a2e" sectionColor="#3a3a40" />
      {spec?.objects.map((obj) => (
        <SceneObjectMesh key={obj.name} obj={obj} t={t} />
      ))}
      {spec && <CameraPathLine spec={spec} />}
      <OrbitControls makeDefault enableDamping dampingFactor={0.1} />
      <Invalidator trigger={t} />
    </Canvas>
  );
}
