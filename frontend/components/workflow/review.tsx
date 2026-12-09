"use client";
import { useEffect, useState, useRef } from "react";
import {
  api,
  endpoint,
  Job,
  Session,
  encodeMask,
  palette,
  classes,
} from "@/lib/jobs";
type Point = [number, number];
export type Calibration = {
  a: Point;
  b: Point;
  distance: number;
  unit: string;
};
export function Review({
  job,
  session,
  update,
  generate,
  busy,
}: {
  job: Job;
  session: Session;
  update: (j: Job) => void;
  generate: (v: Calibration | null) => void;
  busy: boolean;
}) {
  const canvas = useRef<HTMLCanvasElement>(null),
    labels = useRef<Uint8Array | null>(null),
    undo = useRef<Uint8Array | null>(null);
  const [mode, setMode] = useState("inspect"),
    [cls, setCls] = useState(1),
    [dirty, setDirty] = useState(false);
  const [points, setPoints] = useState<Point[]>([]),
    [distance, setDistance] = useState(""),
    [unit, setUnit] = useState("m");
  const [source, setSource] = useState(""),
    [overlay, setOverlay] = useState(true),
    [error, setError] = useState(""),
    [saving, setSaving] = useState(false),
    [ready, setReady] = useState(false);
  const w = job.width_px,
    h = job.height_px;
  function paint(data: Uint8Array) {
    const ctx = canvas.current?.getContext("2d");
    if (!ctx) return;
    const frame = ctx.createImageData(w, h);
    for (let i = 0; i < data.length; i++) {
      const c = palette[data[i]];
      frame.data[i * 4] = c[0];
      frame.data[i * 4 + 1] = c[1];
      frame.data[i * 4 + 2] = c[2];
      frame.data[i * 4 + 3] = 255;
    }
    ctx.putImageData(frame, 0, 0);
  }
  useEffect(() => {
    const abort = new AbortController();
    let url = "";
    setReady(false);
    (async () => {
      const get = async (k: string) =>
        (
          await api(endpoint(session, "/artifacts/" + k), session, {
            signal: abort.signal,
          })
        ).blob();
      const [src, raw] = await Promise.all([get("source"), get("labels")]);
      const bmp = await createImageBitmap(raw, {
        colorSpaceConversion: "none",
      });
      if (abort.signal.aborted) {
        bmp.close();
        return;
      }
      const ctx = canvas.current!.getContext("2d")!;
      ctx.drawImage(bmp, 0, 0);
      bmp.close();
      const pixels = ctx.getImageData(0, 0, w, h).data;
      const data = Uint8Array.from({ length: w * h }, (_, i) => pixels[i * 4]);
      if (data.some((x) => x > 4)) throw new Error("Invalid label image");
      labels.current = data;
      undo.current = null;
      paint(data);
      url = URL.createObjectURL(src);
      setSource(url);
      setReady(true);
      setDirty(false);
    })().catch((e) => {
      if (!abort.signal.aborted) setError(String(e.message));
    });
    return () => {
      abort.abort();
      if (url) URL.revokeObjectURL(url);
    };
  }, [session, job.mask_revision, w, h]);
  function point(e: React.PointerEvent<HTMLCanvasElement>): Point {
    const rect = e.currentTarget.getBoundingClientRect();
    return [
      Math.max(
        0,
        Math.min(w - 1, Math.floor(((e.clientX - rect.left) * w) / rect.width)),
      ),
      Math.max(
        0,
        Math.min(h - 1, Math.floor(((e.clientY - rect.top) * h) / rect.height)),
      ),
    ];
  }
  function draw(p: Point) {
    const data = labels.current;
    if (!data) return;
    const size = Math.max(1, Math.round(Math.min(w, h) / 180));
    for (
      let y = Math.max(0, p[1] - size);
      y <= Math.min(h - 1, p[1] + size);
      y++
    )
      data.fill(
        cls,
        y * w + Math.max(0, p[0] - size),
        y * w + Math.min(w, p[0] + size + 1),
      );
    paint(data);
    setDirty(true);
  }
  async function save() {
    if (!labels.current) return;
    setSaving(true);
    setError("");
    try {
      const r = await api(endpoint(session, "/mask"), session, {
        method: "PUT",
        headers: {
          "If-Match": String(job.mask_revision),
          "Content-Type": "image/png",
        },
        body: await encodeMask(labels.current, w, h),
      });
      update(await r.json());
      setDirty(false);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setSaving(false);
    }
  }
  const cal =
    points.length === 2
      ? { a: points[0], b: points[1], unit, distance: Number(distance) }
      : null;
  return (
    <fieldset disabled={busy || saving}>
      <legend>Review segmentation</legend>
      <p>
        Inspect the predicted labels before generating geometry. Wall and
        opening heights are assumed.
      </p>
      <div className="controls">
        <label>
          Tool{" "}
          <select value={mode} onChange={(e) => setMode(e.target.value)}>
            <option value="inspect">Inspect</option>
            <option value="brush">Correct labels</option>
            <option value="scale">Set scale</option>
          </select>
        </label>
        <label>
          <input
            type="checkbox"
            checked={overlay}
            onChange={(e) => setOverlay(e.target.checked)}
          />{" "}
          Overlay labels
        </label>
      </div>
      {mode === "brush" && (
        <label>
          Brush class{" "}
          <select value={cls} onChange={(e) => setCls(Number(e.target.value))}>
            {classes.map((c, i) => (
              <option key={c} value={i}>
                {c}
              </option>
            ))}
          </select>
        </label>
      )}
      <div className="plan-view" style={{ aspectRatio: w + "/" + h }}>
        {source && <img src={source} alt="Oriented floor plan" />}
        <canvas
          ref={canvas}
          width={w}
          height={h}
          aria-label="Segmentation and calibration canvas"
          style={{
            opacity: overlay ? 0.68 : 0,
            touchAction: mode === "inspect" ? "auto" : "none",
          }}
          onPointerDown={(e) => {
            if (!ready || saving || busy) return;
            const p = point(e);
            if (mode === "scale")
              setPoints((old) => (old.length === 1 ? [old[0], p] : [p]));
            if (mode === "brush") {
              e.currentTarget.setPointerCapture(e.pointerId);
              undo.current = labels.current!.slice();
              draw(p);
            }
          }}
          onPointerMove={(e) => {
            if (
              !busy &&
              !saving &&
              mode === "brush" &&
              e.buttons === 1 &&
              e.currentTarget.hasPointerCapture(e.pointerId)
            )
              draw(point(e));
          }}
        />
        {points.map(([x, y], i) => (
          <span
            key={i}
            className="marker"
            style={{
              left: (100 * (x + 0.5)) / w + "%",
              top: (100 * (y + 0.5)) / h + "%",
            }}
          >
            {i + 1}
          </span>
        ))}
      </div>
      <div className="controls">
        {classes.map((c, i) => (
          <small key={c}>
            <i style={{ background: "rgb(" + palette[i].join(",") + ")" }} />{" "}
            {c}
          </small>
        ))}
      </div>
      {dirty && (
        <div className="controls">
          <button onClick={save}>Save corrections</button>
          <button
            onClick={() => {
              if (undo.current) {
                labels.current = undo.current;
                paint(undo.current);
                undo.current = null;
              }
              setDirty(true);
            }}
          >
            Undo last stroke
          </button>
        </div>
      )}
      {(mode === "scale" || points.length > 0) && (
        <div className="controls">
          <label>
            Known distance{" "}
            <input
              type="number"
              min="0"
              step="any"
              value={distance}
              onChange={(e) => setDistance(e.target.value)}
            />
          </label>
          <select
            aria-label="Distance unit"
            value={unit}
            onChange={(e) => setUnit(e.target.value)}
          >
            {["m", "cm", "ft"].map((s) => (
              <option key={s}>{s}</option>
            ))}
          </select>
          <button onClick={() => setPoints([])}>Clear points</button>
          <small>Select two points on the plan.</small>
        </div>
      )}
      <p>
        {points.length
          ? "Reference points selected: " + points.length
          : "Plan dimensions will be estimated."}
      </p>
      {error && <p role="alert">{error}</p>}
      <button
        disabled={
          !ready ||
          dirty ||
          points.length === 1 ||
          Boolean(cal && !(cal.distance > 0))
        }
        onClick={() => generate(cal)}
      >
        Confirm review and generate
      </button>
    </fieldset>
  );
}
