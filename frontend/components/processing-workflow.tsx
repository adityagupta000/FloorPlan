"use client";
import { useEffect, useRef, useState } from "react";
import {
  ApiError,
  api,
  base,
  endpoint,
  HostedOpening,
  Job,
  OpeningCache,
  Session,
} from "@/lib/jobs";
import { Review, ReviewValues } from "./workflow/review";
import { Model3DViewer } from "./model-3d-viewer";
import { StepIndicator } from "./workflow/step-indicator";
export type WorkflowStep = 1 | 2 | 3 | 4;
export function ProcessingWorkflow() {
  const [job, setJob] = useState<Job | null>(null),
    [session, setSession] = useState<Session | null>(null),
    [file, setFile] = useState<File | null>(null);
  const [error, setError] = useState(""),
    [busy, setBusy] = useState(false),
    [mesh, setMesh] = useState(""),
    [source, setSource] = useState(""),
    [openings, setOpenings] = useState<HostedOpening[]>([]),
    [openingCache, setOpeningCache] = useState<OpeningCache | null>(null);
  const generation = useRef(0);
  const pending = Boolean(job && /_(queued|running)$/.test(job.state));
  useEffect(() => {
    if (!session || !pending) return;
    const abort = new AbortController();
    let timer: ReturnType<typeof setTimeout>,
      delay = 650;
    async function poll() {
      try {
        const r = await api(endpoint(session!), session, {
          signal: abort.signal,
        });
        const next = await r.json();
        if (!abort.signal.aborted) {
          setJob(next);
          setError("");
          if (/_(queued|running)$/.test(next.state))
            timer = setTimeout(poll, delay);
        }
      } catch (e) {
        if (!abort.signal.aborted) {
          setError((e as Error).message);
          if (e instanceof ApiError && [404, 410].includes(e.status)) {
            setJob((old) =>
              old
                ? { ...old, state: "failed", error_code: "access_expired" }
                : old,
            );
            return;
          }
          delay = Math.min(delay * 2, 8000);
          timer = setTimeout(poll, delay);
        }
      }
    }
    poll();
    return () => {
      abort.abort();
      clearTimeout(timer);
    };
  }, [pending, session]);
  const completed = job?.state === "completed";
  useEffect(() => {
    if (!session) return;
    const abort = new AbortController();
    let url = "";
    (async () => {
      const r = await api(
        endpoint(session, completed ? "/artifacts/glb" : "/artifacts/source"),
        session,
        { signal: abort.signal },
      );
      const blob = await r.blob();
      if (!abort.signal.aborted) {
        url = URL.createObjectURL(blob);
        (completed ? setMesh : setSource)(url);
      }
    })().catch((e) => {
      if (!abort.signal.aborted) setError(e.message);
    });
    return () => {
      abort.abort();
      if (url) URL.revokeObjectURL(url);
    };
  }, [session, completed]);
  const maskRevision = job?.mask_revision;
  useEffect(() => {
    if (!session || !job || !completed || maskRevision == null) {
      setOpenings([]);
      return;
    }
    if (
      openingCache?.job_id === session.id &&
      openingCache.mask_revision === maskRevision
    ) {
      setOpenings(openingCache.openings);
      return;
    }
    const abort = new AbortController();
    api(endpoint(session, "/openings"), session, { signal: abort.signal })
      .then((response) =>
        response.json() as Promise<{
          mask_revision: number;
          openings: HostedOpening[];
        }>,
      )
      .then((data) => {
        if (data.mask_revision !== maskRevision)
          throw new Error("Opening list belongs to a different mask revision");
        if (!abort.signal.aborted) {
          setOpenings(data.openings);
          setOpeningCache({
            job_id: session.id,
            mask_revision: data.mask_revision,
            openings: data.openings,
          });
        }
      })
      .catch((e) => {
        if (!abort.signal.aborted) setError((e as Error).message);
      });
    return () => abort.abort();
  }, [session, completed, maskRevision, openingCache]);
  function reset() {
    generation.current++;
    setSession(null);
    setJob(null);
    setFile(null);
    setError("");
    setMesh("");
    setSource("");
    setOpenings([]);
    setOpeningCache(null);
    setBusy(false);
  }
  async function action(
    stage: "upload" | "segment" | "geometry",
    geometry: ReviewValues | null = null,
  ) {
    const current = generation.current;
    setBusy(true);
    setError("");
    try {
      let r: Response;
      if (stage === "upload") {
        if (!file) return;
        const data = new FormData();
        data.append("image", file);
        r = await api(base, null, { method: "POST", body: data });
      } else {
        if (!session) return;
        r = await api(endpoint(session, "/" + stage), session, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(
            stage === "segment"
              ? {}
              : {
                  mask_revision: job?.mask_revision,
                  review_confirmed: true,
                  calibration: geometry?.calibration ?? null,
                  ...(geometry?.vertical_unit
                    ? { vertical_unit: geometry.vertical_unit }
                    : {}),
                  ...(geometry?.dimensions
                    ? { dimensions: geometry.dimensions }
                    : {}),
                  ...(geometry?.opening_overrides
                    ? { opening_overrides: geometry.opening_overrides }
                    : {}),
                },
          ),
        });
      }
      const data = await r.json();
      if (current !== generation.current) return;
      if (stage === "upload") {
        const { access_token, ...status } = data;
        setSession({ id: data.job_id, token: access_token });
        setJob(status);
      } else setJob(data);
    } catch (e) {
      if (current === generation.current) setError((e as Error).message);
    } finally {
      if (current === generation.current) setBusy(false);
    }
  }
  async function download(kind: string) {
    if (!session) return;
    try {
      const r = await api(endpoint(session, "/artifacts/" + kind), session);
      const u = URL.createObjectURL(await r.blob());
      const a = document.createElement("a");
      a.href = u;
      a.download = "floorplan." + kind;
      a.click();
      setTimeout(() => URL.revokeObjectURL(u), 1000);
    } catch (e) {
      setError((e as Error).message);
    }
  }
  const step: WorkflowStep = !job
    ? 1
    : completed
      ? 4
      : job.mask_revision
        ? 3
        : 2;
  return (
    <section id="workflow" className="py-16 px-4">
      <div className="mx-auto max-w-3xl">
        <StepIndicator currentStep={step} />
        <div className="work-panel">
          {!job && (
            <>
              <h2>Upload a floor plan</h2>
              <p>
                Choose a PNG or JPEG, up to 16 MiB. Keep this tab open to access
                the result.
              </p>
              <input
                aria-label="Floor plan image"
                type="file"
                accept="image/png,image/jpeg"
                onChange={(e) => setFile(e.target.files?.[0] || null)}
              />
              <button disabled={!file || busy} onClick={() => action("upload")}>
                Upload plan
              </button>
            </>
          )}
          {job?.state === "uploaded" && (
            <>
              <h2>Segment your plan</h2>
              {source && (
                <img
                  src={source}
                  alt="Uploaded floor plan"
                  style={{ maxHeight: 300 }}
                />
              )}
              <button disabled={busy} onClick={() => action("segment")}>
                Run segmentation
              </button>
            </>
          )}
          {pending && <p role="status">{job?.state.replaceAll("_", " ")}…</p>}
          {job?.state === "review" && session && (
            <Review
              job={job}
              session={session}
              update={setJob}
              cacheOpenings={setOpeningCache}
              busy={busy}
              generate={(values) => action("geometry", values)}
            />
          )}
          {completed && (
            <>
              <h2>Your model</h2>
              <p>
                Plan scale: {job.scale_mode}. Vertical dimensions from finished
                floor: wall {job.vertical_dimensions?.wall_height.toFixed(2)} m,
                door head {job.vertical_dimensions?.door_head_height.toFixed(2)}{" "}
                m, window sill{" "}
                {job.vertical_dimensions?.window_sill_height.toFixed(2)} m,
                window head{" "}
                {job.vertical_dimensions?.window_head_height.toFixed(2)} m.
                {job.vertical_dimensions &&
                  " Window structural height " +
                    (
                      job.vertical_dimensions.window_head_height -
                      job.vertical_dimensions.window_sill_height
                    ).toFixed(2) +
                    " m; clear height between rails " +
                    (
                      job.vertical_dimensions.window_head_height -
                      job.vertical_dimensions.window_sill_height -
                      0.07
                    ).toFixed(2) +
                    " m."}
                {Object.keys(job.opening_overrides || {}).length > 0 &&
                  " Per-opening overrides: " +
                    Object.keys(job.opening_overrides).length +
                    "."}
                {" Plan-level explicit values: " +
                  (job.vertical_dimensions_explicit?.join(", ") || "none") +
                  ". Remaining elevations use legacy defaults."}
              </p>
              {mesh && (
                <Model3DViewer
                  url={mesh}
                  openings={openings}
                  job={job}
                />
              )}
              <div className="controls">
                <button onClick={() => download("glb")}>Download GLB</button>
                <button onClick={() => download("obj")}>Download OBJ</button>
              </div>
            </>
          )}
          {job?.state === "failed" && (
            <p role="alert">
              Processing stopped: {job.error_code?.replaceAll("_", " ")}
            </p>
          )}
          {job?.warnings
            .filter((x) => x !== "review_segmentation")
            .map((x) => (
              <p key={x}>{x.replaceAll("_", " ")}</p>
            ))}
          {error && <p role="alert">{error}</p>}
          {job && (
            <button disabled={busy} className="secondary" onClick={reset}>
              Start over
            </button>
          )}
        </div>
      </div>
    </section>
  );
}
