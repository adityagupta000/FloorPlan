"use client";

import { useEffect, useState } from "react";
import {
  ArrowRight,
  Check,
  FileImage,
  Layers2,
  MoveUpRight,
  Upload,
  X,
} from "lucide-react";

export function StudioUpload({
  file,
  busy,
  onFile,
  onUpload,
}: {
  file: File | null;
  busy: boolean;
  onFile: (file: File | null) => void;
  onUpload: () => void;
}) {
  const [dragging, setDragging] = useState(false);
  const [preview, setPreview] = useState("");
  const [spatial, setSpatial] = useState(true);
  useEffect(() => {
    if (!file) {
      setPreview("");
      return;
    }
    const url = URL.createObjectURL(file);
    setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);
  return (
    <div className="studio-upload-layout">
      <div className="upload-desk">
        <div className="panel-kicker">
          <span>01 / THE STARTING POINT</span>
          <FileImage size={17} />
        </div>
        <h2>A plan. A new perspective.</h2>
        <p className="desk-description">
          Bring your drawing. We’ll help you give it depth.
        </p>
        <div
          className={`plan-dropzone${dragging ? " is-dragging" : ""}${file ? " has-file" : ""}`}
          onDragOver={(event) => {
            event.preventDefault();
            if (!busy) setDragging(true);
          }}
          onDragLeave={(event) => {
            if (!event.currentTarget.contains(event.relatedTarget as Node))
              setDragging(false);
          }}
          onDrop={(event) => {
            event.preventDefault();
            setDragging(false);
            if (!busy && event.dataTransfer.files[0])
              onFile(event.dataTransfer.files[0]);
          }}
        >
          <input
            id="floor-plan-file"
            type="file"
            className="sr-only"
            aria-label="Floor plan image"
            accept="image/png,image/jpeg"
            disabled={busy}
            aria-describedby="file-guidance"
            onChange={(event) => {
              if (event.target.files?.[0]) onFile(event.target.files[0]);
              event.target.value = "";
            }}
          />
          <label htmlFor="floor-plan-file" className="dropzone-label">
            {preview ? (
              <img
                className="upload-preview"
                src={preview}
                alt="Selected floor plan preview"
              />
            ) : (
              <span className="upload-symbol">
                <Upload size={25} strokeWidth={1.4} />
              </span>
            )}
            <strong>
              {file
                ? file.name
                : dragging
                  ? "Drop it here"
                  : "Drop your floor plan here"}
            </strong>
            <span>
              {file ? (
                `${(file.size / 1024 / 1024).toFixed(2)} MiB · Click to replace`
              ) : (
                <>
                  or <span className="browse-link">browse files</span> from your
                  computer
                </>
              )}
            </span>
          </label>
          {file && (
            <button
              type="button"
              className="remove-file secondary"
              aria-label="Remove selected file"
              disabled={busy}
              onClick={() => onFile(null)}
            >
              <X size={16} />
            </button>
          )}
        </div>
        <p id="file-guidance" className="upload-spec">
          <span>PNG or JPEG</span>
          <span>Maximum 16 MiB</span>
        </p>
        <button
          className="upload-submit"
          disabled={!file || busy}
          onClick={onUpload}
        >
          <span>
            {busy ? "Uploading your plan…" : "Bring your plan into the studio"}
          </span>
          <ArrowRight size={18} />
        </button>
        <p className="upload-note">
          <Check size={14} /> You review and refine before generating the model.
        </p>
      </div>
      <aside className="plan-study">
        <div className="panel-kicker">
          <span>THE POSSIBILITIES, IN PERSPECTIVE</span>
          <MoveUpRight size={17} />
        </div>
        <div className="study-toolbar" aria-label="Illustration view">
          <button
            className="secondary"
            aria-pressed={!spatial}
            onClick={() => setSpatial(false)}
          >
            2D plan
          </button>
          <button
            className="secondary"
            aria-pressed={spatial}
            onClick={() => setSpatial(true)}
          >
            Spatial view
          </button>
        </div>
        <div className={`drawing-stage${spatial ? " is-spatial" : ""}`}>
          <span className="drawing-axis">N ↑</span>
          <svg
            className="study-drawing"
            viewBox="0 0 360 300"
            role="img"
            aria-label="Illustrative apartment floor plan with living room, bedroom, and kitchen"
          >
            <g className="drawing-floor">
              <path
                d="M45 40H315V255H45Z"
                fill="#fdfcf7"
                stroke="#587367"
                strokeWidth="2"
              />
              <path d="M49 44H210V251H49Z" fill="#e0e9da" />
              <path d="M214 44H311V145H214Z" fill="#eee4d2" />
              <path d="M214 149H311V251H214Z" fill="#e1e9e9" />
              <g fill="none" stroke="#9ba99a" strokeWidth="1.5">
                <rect x="66" y="67" width="50" height="84" rx="5" />
                <path d="M74 67V151M66 95H116M66 123H116" />
                <rect x="141" y="88" width="36" height="52" rx="12" />
                <circle cx="135" cy="210" r="23" />
                <path d="M104 202V218M166 202V218M127 179H143M127 241H143" />
                <rect x="235" y="62" width="58" height="65" rx="2" />
                <path d="M235 84H293M264 62V84" />
                <path d="M235 163H294V235H280V177H235Z" />
                <circle cx="287" cy="209" r="4" />
                <circle cx="287" cy="222" r="4" />
              </g>
              <g
                fill="#637569"
                fontFamily="sans-serif"
                fontSize="8"
                letterSpacing="2"
              >
                <text x="80" y="172">
                  LIVING
                </text>
                <text x="235" y="138">
                  REST
                </text>
                <text x="229" y="243">
                  KITCHEN
                </text>
              </g>
            </g>
            <g
              className="drawing-walls"
              fill="none"
              stroke="#688273"
              strokeWidth="6"
              strokeLinejoin="miter"
            >
              <path d="M145 255H45V40H315V255H179M212 40V100M212 128V196M212 224V255M212 147H315" />
              <path
                d="M75 40H153M315 69V117M70 255H116"
                stroke="#a9c9cd"
                strokeWidth="4"
              />
            </g>
            <g
              fill="none"
              stroke="#8a998b"
              strokeWidth="1"
              strokeDasharray="3 4"
            >
              <path d="M45 276H315M26 40V255" />
            </g>
            <text
              x="147"
              y="290"
              fill="#728272"
              fontFamily="monospace"
              fontSize="8"
            >
              ILLUSTRATIVE PLAN
            </text>
          </svg>
        </div>
        <div className="study-caption">
          <Layers2 size={18} />
          <span>
            A drawing becomes a place.
            <small>
              Illustration only · Your model starts with your upload.
            </small>
          </span>
        </div>
        <details className="studio-tips">
          <summary>
            A few tips for a better model <span>+</span>
          </summary>
          <p>
            Use a clear, straight-on plan with visible walls and openings. Crop
            out unrelated drawings. After segmentation, check the labels and set
            a known distance to calibrate scale.
          </p>
        </details>
      </aside>
    </div>
  );
}
