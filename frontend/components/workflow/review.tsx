"use client";
import { useEffect, useState, useRef } from "react";
import {
  api,
  endpoint,
  Job,
  Session,
  encodeMask,
  paletteForTheme,
  semanticPalette,
  classes,
  HostedOpening,
  OpeningCache,
  DetachedOpening,
  FittedOutline,
  ElevationInputs,
} from "@/lib/jobs";
type Point = [number, number];
export type Calibration = {
  a: Point;
  b: Point;
  distance: number;
  unit: string;
};
export type ReviewValues = { calibration: Calibration | null } & ElevationInputs;
const distanceFactors: Record<string, number> = {
  m: 1,
  cm: 0.01,
  ft: 0.3048,
};
const verticalFactors: Record<string, number> = {
  m: 1,
  cm: 0.01,
  mm: 0.001,
  ft: 0.3048,
};
export function Review({
  job,
  session,
  update,
  generate,
  cacheOpenings,
  busy,
}: {
  job: Job;
  session: Session;
  update: (j: Job) => void;
  generate: (v: ReviewValues) => void;
  cacheOpenings: (data: OpeningCache) => void;
  busy: boolean;
}) {
  const canvas = useRef<HTMLCanvasElement>(null),
    labels = useRef<Uint8Array | null>(null),
    undo = useRef<Uint8Array | null>(null);
  const [mode, setMode] = useState("inspect"),
    [cls, setCls] = useState(1),
    [dirty, setDirty] = useState(false);
  const [dark, setDark] = useState(false);
  const [points, setPoints] = useState<Point[]>(() =>
    job.calibration ? [job.calibration.a, job.calibration.b] : [],
  );
  const [distance, setDistance] = useState(
    () => (job.calibration ? String(job.calibration.distance) : ""),
  );
  const [unit, setUnit] = useState(job.calibration?.unit || "m");
  const [openings, setOpenings] = useState<HostedOpening[]>([]);
  const [detachedOpenings, setDetachedOpenings] = useState<DetachedOpening[]>([]);
  const [fittedOutline, setFittedOutline] = useState<FittedOutline[]>([]);
  const [outlineRevision, setOutlineRevision] = useState<number | null>(null);
  const [outlineView, setOutlineView] = useState<"labels" | "outline">("labels");
  const [locatedDetached, setLocatedDetached] = useState("");
  const [selectedOpening, setSelectedOpening] = useState("");
  const [verticalUnit, setVerticalUnit] = useState("m");
  const [dimensions, setDimensions] = useState({
    wall_height: "",
    door_head_height: "",
    window_sill_height: "",
    window_head_height: "",
  });
  const [overrides, setOverrides] = useState<
    Record<string, Record<string, string>>
  >({});
  const [revisionNotice, setRevisionNotice] = useState("");
  const previousMaskRevision = useRef(job.mask_revision);
  const [source, setSource] = useState(""),
    [overlay, setOverlay] = useState(true),
    [error, setError] = useState(""),
    [saving, setSaving] = useState(false),
    [ready, setReady] = useState(false);
  const w = job.width_px,
    h = job.height_px,
    palette = paletteForTheme(dark);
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
  function paintOutline() {
    const ctx = canvas.current?.getContext("2d");
    if (!ctx) return;
    ctx.clearRect(0, 0, w, h);
    const colors: Record<number, string> = {
      1: semanticPalette.wall,
      2: semanticPalette.door,
      3: semanticPalette.window,
      4: semanticPalette.floor,
    };
    ctx.save();
    ctx.lineWidth = 1.5;
    ctx.lineJoin = "round";
    for (const group of fittedOutline) {
      ctx.strokeStyle = colors[group.class_id] || "#22c55e";
      ctx.fillStyle =
        group.class_id === 1
          ? semanticPalette.wall + "22"
          : group.class_id === 4
            ? semanticPalette.floor + "22"
            : "rgba(0,0,0,0)";
      for (const polygon of group.polygons) {
        ctx.beginPath();
        const exterior = polygon.exterior;
        exterior.forEach(([x, y], index) => {
          const cx = x + 0.5;
          const cy = y + 0.5;
          if (index === 0) ctx.moveTo(cx, cy);
          else ctx.lineTo(cx, cy);
        });
        ctx.closePath();
        ctx.fill();
        ctx.stroke();
        for (const hole of polygon.interiors) {
          ctx.beginPath();
          hole.forEach(([x, y], index) => {
            const cx = x + 0.5;
            const cy = y + 0.5;
            if (index === 0) ctx.moveTo(cx, cy);
            else ctx.lineTo(cx, cy);
          });
          ctx.closePath();
          ctx.stroke();
        }
      }
    }
    ctx.restore();
  }
  useEffect(() => {
    const root = document.documentElement;
    const update = () => setDark(root.classList.contains("dark"));
    update();
    const observer = new MutationObserver(update);
    observer.observe(root, { attributes: true, attributeFilter: ["class"] });
    return () => observer.disconnect();
  }, []);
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
      const [src, raw, openingResponse] = await Promise.all([
        get("source"),
        get("labels"),
        api(endpoint(session, "/openings"), session, {
          signal: abort.signal,
        }).then((response) => response.json() as Promise<{
          mask_revision: number;
          openings: HostedOpening[];
          detached_openings: DetachedOpening[];
          fitted_outline: FittedOutline[];
        }>),
      ]);
      if (openingResponse.mask_revision !== job.mask_revision)
        throw new Error("Opening list belongs to a different mask revision");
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
      if (outlineView === "labels") paint(data);
      setOpenings(openingResponse.openings);
      setDetachedOpenings(openingResponse.detached_openings);
      setFittedOutline(openingResponse.fitted_outline);
      setOutlineRevision(openingResponse.mask_revision);
      cacheOpenings({
        job_id: job.job_id,
        mask_revision: openingResponse.mask_revision,
        openings: openingResponse.openings,
      });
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
  }, [session, job.job_id, job.mask_revision, w, h, cacheOpenings]);
  useEffect(() => {
    if (previousMaskRevision.current !== job.mask_revision) {
      setOverrides({});
      setSelectedOpening("");
      setRevisionNotice(
        "The mask revision changed. Per-opening overrides were cleared; review the new opening list and reapply any that still apply.",
      );
      previousMaskRevision.current = job.mask_revision;
    }
  }, [job.mask_revision]);
  useEffect(() => {
    if (outlineView === "outline") paintOutline();
    else if (labels.current) paint(labels.current);
  }, [dark, outlineView, fittedOutline, w, h]);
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
  const calibrated =
    Boolean(cal) &&
    Number.isFinite(cal!.distance) &&
    cal!.distance > 0 &&
    Math.hypot(cal!.b[0] - cal!.a[0], cal!.b[1] - cal!.a[1]) > 0;
  const planScale = calibrated
    ? (cal!.distance * distanceFactors[cal!.unit]) /
      Math.hypot(cal!.b[0] - cal!.a[0], cal!.b[1] - cal!.a[1])
    : job.scale_m_per_px;
  const invalidDimension = Object.entries(dimensions).find(
    ([, value]) =>
      value.trim() !== "" &&
      (!Number.isFinite(Number(value)) || Number(value) <= 0),
  );
  const validationError =
    points.length === 1
      ? "Place the second calibration point."
      : cal && !(cal.distance > 0)
        ? "Enter a known distance greater than zero."
        : invalidDimension
          ? "Enter a positive value for " +
            invalidDimension[0].replaceAll("_", " ") +
            "."
          : "";
  const selected = openings.find((opening) => opening.opening_id === selectedOpening);
  const selectedOverride = selected ? overrides[selected.opening_id] || {} : {};
  const savedSelectedOverride = selected
    ? job.opening_overrides[selected.opening_id] || {}
    : {};
  const verticalFactor = verticalFactors[verticalUnit];
  const defaultInUnit = (metres: number) =>
    Number((metres / verticalFactor).toPrecision(6)).toString();
  const inMetres = (value: string, fallback: number) =>
    value.trim() ? Number(value) * verticalFactor : fallback;
  const effectiveWindowSill = selected?.kind === "window"
    ? inMetres(
        selectedOverride.window_sill_height || dimensions.window_sill_height,
        savedSelectedOverride.window_sill_height ??
          job.vertical_dimensions.window_sill_height,
      )
    : 0;
  const effectiveWindowHead = selected?.kind === "window"
    ? inMetres(
        selectedOverride.window_head_height || dimensions.window_head_height,
        savedSelectedOverride.window_head_height ??
          job.vertical_dimensions.window_head_height,
      )
    : 0;
  const effectiveDoorHead = selected?.kind === "door"
    ? inMetres(
        selectedOverride.door_head_height || dimensions.door_head_height,
        savedSelectedOverride.door_head_height ??
          job.vertical_dimensions.door_head_height,
      )
    : 0;
  const selectedWidth = selected ? selected.width_px * planScale : 0;
  function submit() {
    if (validationError) return;
    const verticalDimensions: Record<string, number> = {};
    for (const [key, value] of Object.entries(dimensions))
      if (value.trim()) verticalDimensions[key] = Number(value);
    const openingOverrides = Object.entries(overrides).flatMap(
      ([opening_id, values]) => {
        const openingDimensions: Record<string, number> = {};
        for (const [key, value] of Object.entries(values))
          if (value.trim()) openingDimensions[key] = Number(value);
        return Object.keys(openingDimensions).length
          ? [{ opening_id, dimensions: openingDimensions }]
          : [];
      },
    );
    const request: ReviewValues = { calibration: cal };
    if (Object.keys(verticalDimensions).length || openingOverrides.length) {
      request.vertical_unit = verticalUnit;
      if (Object.keys(verticalDimensions).length)
        request.dimensions = verticalDimensions;
      if (openingOverrides.length)
        request.opening_overrides = openingOverrides;
    }
    generate(request);
  }
  return (
    <fieldset disabled={busy || saving}>
      <legend>Review segmentation</legend>
      <p className="review-introduction">
        Inspect the plan, correct labels, calibrate its scale, then generate
        geometry.
      </p>
      <div className="review-layout">
        <div className="review-canvas-column">
          <div className="review-section-heading">
            <h2>Plan</h2>
            <p>
              {mode === "brush"
                ? `Brush: ${classes[cls]}`
                : mode === "scale"
                  ? "Place two points on a known distance."
                  : "Inspect the saved labels and fitted outline."}
            </p>
          </div>
          <div className="plan-view" style={{ aspectRatio: w + "/" + h }}>
            {source && <img src={source} alt="Oriented floor plan" />}
            <canvas
              ref={canvas}
              width={w}
              height={h}
              aria-label="Segmentation and calibration canvas"
              style={{
                opacity: outlineView === "outline" ? 1 : overlay ? 0.68 : 0,
                touchAction: "pan-y",
              }}
              onPointerDown={(e) => {
                if (!ready || saving || busy) return;
                const p = point(e);
                if (mode === "scale")
                  setPoints((old) => (old.length === 1 ? [old[0], p] : [p]));
                if (mode === "brush") {
                  if (e.pointerType !== "touch")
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
            {locatedDetached &&
              (() => {
                const detached = detachedOpenings.find(
                  (opening) => opening.opening_id === locatedDetached,
                );
                if (!detached) return null;
                return (
                  <span
                    className="marker detached-marker"
                    style={{
                      left: (100 * (detached.center[0] + 0.5)) / w + "%",
                      top: (100 * (detached.center[1] + 0.5)) / h + "%",
                    }}
                  >
                    !
                  </span>
                );
              })()}
          </div>
          <div className="class-key" aria-label="Label classes">
            {classes.map((c, i) => (
              <span key={c}>
                <i style={{ background: "rgb(" + palette[i].join(",") + ")" }} />
                {c}
              </span>
            ))}
          </div>
          {dirty && outlineRevision !== null && (
            <p className="review-status" role="status">
              Unsaved brush edits are not included. The fitted outline represents
              saved mask revision {outlineRevision}.
            </p>
          )}
          {!dirty && outlineView === "outline" && outlineRevision !== null && (
            <p className="review-status">
              Fitted outline from saved mask revision {outlineRevision}. It
              reflects accepted local boundary fits and retains fallback edges.
            </p>
          )}
        </div>
        <div className="review-controls">
          <section className="review-group" aria-labelledby="inspect-heading">
            <div className="review-group-heading">
              <span>1</span>
              <h2 id="inspect-heading">Inspect overlay</h2>
            </div>
            <fieldset className="outline-switch" aria-label="Review overlay">
              <legend>Review overlay</legend>
              <label>
                <input
                  type="radio"
                  name="review-overlay"
                  value="labels"
                  checked={outlineView === "labels"}
                  onChange={() => setOutlineView("labels")}
                />
                Saved labels
              </label>
              <label>
                <input
                  type="radio"
                  name="review-overlay"
                  value="outline"
                  checked={outlineView === "outline"}
                  onChange={() => setOutlineView("outline")}
                />
                Fitted outline
              </label>
            </fieldset>
            <label className="check-control">
              <input
                type="checkbox"
                checked={overlay}
                onChange={(e) => setOverlay(e.target.checked)}
              />
              Overlay labels on the source plan
            </label>
          </section>

          <section className="review-group" aria-labelledby="correct-heading">
            <div className="review-group-heading">
              <span>2</span>
              <h2 id="correct-heading">Correct labels</h2>
            </div>
            <label>
              Tool
              <select
                value={mode}
                onChange={(e) => {
                  setMode(e.target.value);
                  if (e.target.value !== "inspect") setOutlineView("labels");
                }}
              >
                <option value="inspect">Inspect</option>
                <option value="brush">Correct labels</option>
                <option value="scale">Set scale</option>
              </select>
            </label>
            {mode === "brush" && (
              <label>
                Brush class
                <select
                  value={cls}
                  onChange={(e) => setCls(Number(e.target.value))}
                >
                  {classes.map((c, i) => (
                    <option key={c} value={i}>
                      {c}
                    </option>
                  ))}
                </select>
              </label>
            )}
            <div
              className={"review-save-state" + (dirty ? " is-dirty" : "")}
              role="status"
            >
              <strong>{dirty ? "Unsaved changes" : "No unsaved changes"}</strong>
              <span>
                {dirty
                  ? "Save before generating geometry."
                  : "The plan is ready to inspect."}
              </span>
            </div>
            {dirty && (
              <div className="review-actions">
                <button type="button" onClick={save}>
                  Save corrections
                </button>
                <button
                  type="button"
                  className="secondary"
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
          </section>

          <section className="review-group" aria-labelledby="calibrate-heading">
            <div className="review-group-heading">
              <span>3</span>
              <h2 id="calibrate-heading">Calibrate and generate</h2>
            </div>
            <p className="review-help">
              {points.length
                ? `Reference points selected: ${points.length}.`
                : "Plan dimensions will be estimated."}
            </p>
            {(mode === "scale" || points.length > 0) && (
              <div className="calibration-controls">
                <label>
                  Known distance
                  <input
                    type="number"
                    min="0"
                    step="any"
                    value={distance}
                    aria-invalid={Boolean(cal && !(cal.distance > 0))}
                    onChange={(e) => setDistance(e.target.value)}
                  />
                </label>
                <label>
                  Distance unit
                  <select
                    aria-label="Distance unit"
                    value={unit}
                    onChange={(e) => setUnit(e.target.value)}
                  >
                    {["m", "cm", "ft"].map((s) => (
                      <option key={s}>{s}</option>
                    ))}
                  </select>
                </label>
                <button
                  type="button"
                  className="secondary"
                  onClick={() => setPoints([])}
                >
                  Clear points
                </button>
                <p className="review-help">Select two points on the plan.</p>
              </div>
            )}
          </section>

          <details className="review-details" open>
            <summary>Optional vertical dimensions</summary>
            <div className="review-details-content">
              <label>
                Measurement unit
                <select
                  aria-label="Vertical measurement unit"
                  value={verticalUnit}
                  onChange={(e) => setVerticalUnit(e.target.value)}
                >
                  {["m", "cm", "mm", "ft"].map((value) => (
                    <option key={value}>{value}</option>
                  ))}
                </select>
              </label>
              <div className="dimension-grid">
                <label>
                  Wall height ({verticalUnit})
                  <input
                    aria-label="Wall height"
                    aria-invalid={
                      dimensions.wall_height.trim() !== "" &&
                      (!Number.isFinite(Number(dimensions.wall_height)) ||
                        Number(dimensions.wall_height) <= 0)
                    }
                    type="number"
                    min="0"
                    step="any"
                    value={dimensions.wall_height}
                    placeholder={
                      "Current " +
                      defaultInUnit(job.vertical_dimensions.wall_height) +
                      " " +
                      verticalUnit
                    }
                    onChange={(e) =>
                      setDimensions((old) => ({
                        ...old,
                        wall_height: e.target.value,
                      }))
                    }
                  />
                </label>
                <label>
                  Door head height ({verticalUnit})
                  <input
                    aria-label="Default door head height"
                    type="number"
                    min="0"
                    step="any"
                    value={dimensions.door_head_height}
                    placeholder={
                      "Current " +
                      defaultInUnit(job.vertical_dimensions.door_head_height) +
                      " " +
                      verticalUnit
                    }
                    onChange={(e) =>
                      setDimensions((old) => ({
                        ...old,
                        door_head_height: e.target.value,
                      }))
                    }
                  />
                </label>
                <label>
                  Window sill height ({verticalUnit})
                  <input
                    aria-label="Default window sill height"
                    type="number"
                    min="0"
                    step="any"
                    value={dimensions.window_sill_height}
                    placeholder={
                      "Current " +
                      defaultInUnit(
                        job.vertical_dimensions.window_sill_height,
                      ) +
                      " " +
                      verticalUnit
                    }
                    onChange={(e) =>
                      setDimensions((old) => ({
                        ...old,
                        window_sill_height: e.target.value,
                      }))
                    }
                  />
                </label>
                <label>
                  Window head height ({verticalUnit})
                  <input
                    aria-label="Default window head height"
                    type="number"
                    min="0"
                    step="any"
                    value={dimensions.window_head_height}
                    placeholder={
                      "Current " +
                      defaultInUnit(
                        job.vertical_dimensions.window_head_height,
                      ) +
                      " " +
                      verticalUnit
                    }
                    onChange={(e) =>
                      setDimensions((old) => ({
                        ...old,
                        window_head_height: e.target.value,
                      }))
                    }
                  />
                </label>
              </div>
              <p className="review-help">
                Blank values retain this job's resolved measurements: wall{" "}
                {job.vertical_dimensions.wall_height.toFixed(3)} m, door head{" "}
                {job.vertical_dimensions.door_head_height.toFixed(3)} m, window
                sill {job.vertical_dimensions.window_sill_height.toFixed(3)} m,
                and window head{" "}
                {job.vertical_dimensions.window_head_height.toFixed(3)} m.
              </p>
            </div>
          </details>

          <details className="review-details" open>
            <summary>Optional opening overrides</summary>
            <div className="review-details-content">
              {detachedOpenings.length > 0 && (
                <div className="detached-warning">
                  <label>
                    Detached opening warning
                    <select
                      aria-label="Detached opening warning"
                      value={locatedDetached}
                      onChange={(e) => {
                        setLocatedDetached(e.target.value);
                        setOutlineView("outline");
                      }}
                    >
                      <option value="">Select a detached opening</option>
                      {detachedOpenings.map((opening) => (
                        <option
                          key={opening.opening_id}
                          value={opening.opening_id}
                        >
                          {opening.kind} — omitted from the generated mesh
                        </option>
                      ))}
                    </select>
                  </label>
                  {locatedDetached && (
                    <button
                      type="button"
                      className="secondary"
                      onClick={() => {
                        setOutlineView("labels");
                        setLocatedDetached("");
                        setMode("brush");
                      }}
                    >
                      Return to review and brush
                    </button>
                  )}
                </div>
              )}
              {openings.length > 0 ? (
                <>
                  <p className="review-help">
                    Fitted opening widths use the{" "}
                    {calibrated ? "calibrated" : "estimated"} plan scale.
                  </p>
                  <label>
                    Hosted opening to override
                    <select
                      aria-label="Hosted opening to override"
                      value={selectedOpening}
                      onChange={(e) => setSelectedOpening(e.target.value)}
                    >
                      <option value="">Select an opening</option>
                      {openings.map((opening, index) => {
                        const ordinal =
                          openings
                            .slice(0, index + 1)
                            .filter((item) => item.kind === opening.kind)
                            .length;
                        return (
                          <option
                            key={opening.opening_id}
                            value={opening.opening_id}
                          >
                            {opening.kind === "door" ? "Door" : "Window"}{" "}
                            {ordinal} —{" "}
                            {(opening.width_px * planScale).toFixed(3)} m
                          </option>
                        );
                      })}
                    </select>
                  </label>
                  {selected?.kind === "door" && (
                    <>
                      <label>
                        Door head height ({verticalUnit})
                        <input
                          aria-label="Selected door head height"
                          type="number"
                          min="0"
                          step="any"
                          value={selectedOverride.door_head_height || ""}
                          placeholder={
                            "Current " +
                            defaultInUnit(
                              savedSelectedOverride.door_head_height ??
                                job.vertical_dimensions.door_head_height,
                            ) +
                            " " +
                            verticalUnit
                          }
                          onChange={(e) =>
                            setOverrides((old) => ({
                              ...old,
                              [selected.opening_id]: {
                                ...old[selected.opening_id],
                                door_head_height: e.target.value,
                              },
                            }))
                          }
                        />
                      </label>
                      <p className="review-help">
                        Fitted width: {selectedWidth.toFixed(3)} m (
                        {calibrated ? "calibrated" : "estimated"} scale). Door
                        structural height is {effectiveDoorHead.toFixed(3)} m
                        from finished floor.
                      </p>
                    </>
                  )}
                  {selected?.kind === "window" && (
                    <>
                      <div className="dimension-grid">
                        <label>
                          Window sill height ({verticalUnit})
                          <input
                            aria-label="Selected window sill height"
                            type="number"
                            min="0"
                            step="any"
                            value={selectedOverride.window_sill_height || ""}
                            placeholder={
                              "Current " +
                              defaultInUnit(
                                savedSelectedOverride.window_sill_height ??
                                  job.vertical_dimensions.window_sill_height,
                              ) +
                              " " +
                              verticalUnit
                            }
                            onChange={(e) =>
                              setOverrides((old) => ({
                                ...old,
                                [selected.opening_id]: {
                                  ...old[selected.opening_id],
                                  window_sill_height: e.target.value,
                                },
                              }))
                            }
                          />
                        </label>
                        <label>
                          Window head height ({verticalUnit})
                          <input
                            aria-label="Selected window head height"
                            type="number"
                            min="0"
                            step="any"
                            value={selectedOverride.window_head_height || ""}
                            placeholder={
                              "Current " +
                              defaultInUnit(
                                savedSelectedOverride.window_head_height ??
                                  job.vertical_dimensions.window_head_height,
                              ) +
                              " " +
                              verticalUnit
                            }
                            onChange={(e) =>
                              setOverrides((old) => ({
                                ...old,
                                [selected.opening_id]: {
                                  ...old[selected.opening_id],
                                  window_head_height: e.target.value,
                                },
                              }))
                            }
                          />
                        </label>
                      </div>
                      <p className="review-help">
                        Structural window height (head − sill):{" "}
                        {(effectiveWindowHead - effectiveWindowSill).toFixed(3)}{" "}
                        m. Clear opening between rails:{" "}
                        {(
                          effectiveWindowHead -
                          effectiveWindowSill -
                          2 * 0.035
                        ).toFixed(3)}{" "}
                        m.
                      </p>
                    </>
                  )}
                </>
              ) : (
                <p className="review-help">
                  No hosted openings were detected in this mask.
                </p>
              )}
              {revisionNotice && <p role="status">{revisionNotice}</p>}
            </div>
          </details>

          {validationError && (
            <p className="review-validation" role="alert">
              {validationError}
            </p>
          )}
          {error && (
            <p className="review-validation" role="alert">
              {error}
            </p>
          )}
          <button
            type="button"
            disabled={!ready || dirty || Boolean(validationError)}
            onClick={submit}
          >
            Confirm review and generate
          </button>
        </div>
      </div>
    </fieldset>
  );
}
