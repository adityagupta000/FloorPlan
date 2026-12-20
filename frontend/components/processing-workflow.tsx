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
import { ThemeToggle } from "./theme-toggle";
import { StudioUpload } from "./workflow/studio-upload";
import { StepIndicator } from "./workflow/step-indicator";
export type WorkflowStep = 1 | 2 | 3 | 4;
export function ProcessingWorkflow() {
  const [job, setJob] = useState<Job | null>(null),
    [session, setSession] = useState<Session | null>(null),
    [file, setFile] = useState<File | null>(null);
  const [error, setError] = useState(""),
    [busy, setBusy] = useState(false),
    [mesh, setMesh] = useState(""),
    [meshLoading, setMeshLoading] = useState(false),
    [source, setSource] = useState(""),
    [openings, setOpenings] = useState<HostedOpening[]>([]),
    [openingCache, setOpeningCache] = useState<OpeningCache | null>(null);
  const [downloadError, setDownloadError] = useState("");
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
    setMeshLoading(completed);
    setDownloadError("");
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
    })()
      .catch((e) => {
        if (!abort.signal.aborted) {
          if (completed) setMeshLoading(false);
          setError(e.message);
        }
      })
      .finally(() => {
        if (!abort.signal.aborted && completed) setMeshLoading(false);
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
      .then(
        (response) =>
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
    setMeshLoading(false);
    setSource("");
    setOpenings([]);
    setOpeningCache(null);
    setBusy(false);
  }
  function selectFile(next: File | null) {
    if (next && !["image/png", "image/jpeg"].includes(next.type)) {
      setError("Please choose a PNG or JPEG floor plan.");
      return;
    }
    if (next && next.size > 16 * 1024 * 1024) {
      setError("This image is too large. Please choose a file under 16 MiB.");
      return;
    }
    setFile(next);
    setError("");
  }
  function chooseAnother() {
    setError("");
    setFile(null);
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
    setDownloadError("");
    try {
      const r = await api(endpoint(session, "/artifacts/" + kind), session);
      const u = URL.createObjectURL(await r.blob());
      const a = document.createElement("a");
      a.href = u;
      a.download = "floorplan." + kind;
      a.click();
      setTimeout(() => URL.revokeObjectURL(u), 1000);
    } catch (e) {
      setDownloadError(
        `Could not download ${kind.toUpperCase()}. The model preview remains available; try again.`,
      );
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
    <section id="workflow" className="workspace-section">
      <div
        className={
          "workspace-shell" +
          (job?.state === "review" ? " workspace-shell-review" : "")
        }
      >
        <div className="studio-intro">
          <div>
            <p className="studio-eyebrow">
              <span /> YOUR SPATIAL STUDIO
            </p>
            <h1>
              {!job ? (
                <>
                  Every space starts
                  <br />
                  with <em>a few lines.</em>
                </>
              ) : completed ? (
                <>
                  A new point of <em>view.</em>
                </>
              ) : (
                <>
                  Your space, <em>taking shape.</em>
                </>
              )}
            </h1>
          </div>
          <p className="studio-intro-description">
            {!job
              ? "From a flat drawing to a space you can explore. Upload, refine, and see your plan in a whole new dimension."
              : "Take it one detail at a time. Review your plan, refine the dimensions, and make the space your own."}
          </p>
        </div>
        <StepIndicator currentStep={step} />
        <div className={"work-panel" + (!job ? " upload-panel" : job.state === "uploaded" ? " segment-panel" : "")}>
          {!job && (
            <StudioUpload
              file={file}
              busy={busy}
              onFile={selectFile}
              onUpload={() => action("upload")}
            />
          )}
          {job?.state === "uploaded" && (
            <>
              <h2>Segment your plan</h2>
              {source && (
                <img
                  src={source}
                  alt="Uploaded floor plan"
                />
              )}
              <button disabled={busy} onClick={() => action("segment")}>
                Run segmentation
              </button>
            </>
          )}
          {pending && (
            <div className="processing-state" role="status">
              <span className="processing-orbit" aria-hidden="true" />
              <div>
                <p className="studio-eyebrow">WORK IN PROGRESS</p>
                <h2>
                  {job?.state.startsWith("geometry")
                    ? "Giving your plan depth"
                    : "Reading between the lines"}
                </h2>
                <p>
                  {job?.state.replaceAll("_", " ")}… You can leave this view
                  open while we work.
                </p>
              </div>
            </div>
          )}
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
            <section className="result-screen" aria-labelledby="result-heading">
              <div className="result-heading">
                <div>
                  <p className="result-eyebrow">Geometry complete</p>
                  <h2 id="result-heading">Your 3D model</h2>
                  <p>
                    Review the generated model, change the view, or download the
                    files for this saved mask revision.
                  </p>
                </div>
                <div className="result-downloads" aria-label="Download model">
                  <ThemeToggle />
                  <button type="button" onClick={() => download("glb")}>
                    Download GLB
                  </button>
                  <button type="button" onClick={() => download("obj")}>
                    Download OBJ
                  </button>
                </div>
              </div>
              {downloadError && (
                <p className="result-error" role="alert">
                  {downloadError}
                </p>
              )}
              {meshLoading && (
                <div className="preview-state" role="status">
                  <span aria-hidden="true" />
                  Loading 3D preview…
                </div>
              )}
              {mesh && (
                <Model3DViewer
                  url={mesh}
                  identity={`${job.job_id}:${job.revision}:${job.mask_revision}`}
                  openings={openings}
                  job={job}
                />
              )}
              <div className="result-details">
                <p>
                  <strong>Scale:</strong> {job.scale_mode}
                </p>
                <p>
                  <strong>Mask revision:</strong> {job.mask_revision}
                </p>
                <p>
                  <strong>Vertical dimensions:</strong> wall{" "}
                  {job.vertical_dimensions?.wall_height.toFixed(2)} m · door{" "}
                  {job.vertical_dimensions?.door_head_height.toFixed(2)} m ·
                  window sill{" "}
                  {job.vertical_dimensions?.window_sill_height.toFixed(2)} m ·
                  window head{" "}
                  {job.vertical_dimensions?.window_head_height.toFixed(2)} m
                </p>
                {Object.keys(job.opening_overrides || {}).length > 0 && (
                  <p>
                    <strong>Opening overrides:</strong>{" "}
                    {Object.keys(job.opening_overrides).length}
                  </p>
                )}
                <p>
                  <strong>Plan-level values:</strong>{" "}
                  {job.vertical_dimensions_explicit?.join(", ") || "defaults"}
                </p>
              </div>
              <div className="result-reset">
                <button disabled={busy} className="secondary" onClick={reset}>
                  Start over
                </button>
              </div>
            </section>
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
          {error && (
            <div className="error-message" role="alert">
              <p>{error}</p>
              {!job && (
                <button className="secondary" onClick={chooseAnother}>
                  Choose another file
                </button>
              )}
            </div>
          )}
          {job && !completed && (
            <button disabled={busy} className="secondary" onClick={reset}>
              Start over
            </button>
          )}
        </div>
      </div>
    </section>
  );
}
