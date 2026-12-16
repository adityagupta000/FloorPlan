# Application workflow and features

- [Workflow overview](#workflow-overview) · [Upload and segmentation](#upload-and-segmentation) · [Mask review and correction](#mask-review-and-correction)
- [Scale and vertical dimensions](#scale-and-vertical-dimensions) · [3D inspection and downloads](#3d-inspection-and-downloads) · [Session and access behavior](#session-and-access-behavior)
- [Current boundaries](#current-boundaries) · [Related documentation](#related-documentation)

> User-facing behavior implemented by the Next.js workflow components and the Flask API.

## Workflow overview

The landing page includes a hero section, feature summary, theme toggle and footer. The theme toggle follows the saved browser preference or system color-scheme preference, and stores an explicit light/dark choice in browser local storage.

The application presents a four-step process:

1. Upload a floor-plan image.
2. Run semantic segmentation.
3. Review and correct the saved label mask, then confirm the measurements.
4. Inspect the generated model and download GLB or OBJ.

The step indicator is a UI summary of the current job state. The backend job state and saved mask revision remain authoritative.

```mermaid
flowchart TD
    A["Choose PNG or JPEG"] --> B["Upload source image"]
    B --> C["Job created<br/>source image stored"]
    C --> D["User starts segmentation"]
    D --> E["Worker creates labels + preview"]
    E --> F["Review segmentation"]
    F --> G{"Need a correction?"}
    G -->|"Yes"| H["Paint labels and save new revision"]
    H --> F
    G -->|"No"| I["Set optional scale and vertical dimensions"]
    I --> J["Confirm review and queue geometry"]
    J --> K["Worker creates GLB + OBJ"]
    K --> L["Inspect 3D model or download files"]
```

The diagram omits failure and expiry branches for readability. Both remain possible at every server-side stage; see [Jobs and storage](JOBS_AND_STORAGE.md) for the persisted state and expiry rules.

## Upload and segmentation

The upload form accepts PNG and JPEG images. The browser submits exactly one file under the `image` field. The backend validates the declared extension against the decoded image format, checks dimensions and pixel count, rejects multi-frame images, applies EXIF orientation and composites transparency over white.

After the upload is accepted, the browser displays the source image and offers an explicit **Run segmentation** action. Segmentation is not started automatically as part of upload. While a stage is queued or running, the browser polls the job status endpoint and displays the current state.

The worker produces a saved grayscale label mask and a color preview. The labels are the editable data; the color preview is for visual inspection and is not accepted by the mask-edit endpoint.

## Mask review and correction

The review screen retrieves the original source image, saved labels and opening/outline data for the current mask revision.

The available review tools include:

- **Inspect** — view the saved segmentation without painting.
- **Correct labels** — paint over the mask using the five model classes: background, wall, door, window and floor.
- **Set scale** — select two points on the source image and enter the known distance between them.

The review canvas can show the saved labels or a fitted boundary outline. The fitted outline is read-only. Brush edits change the editable label mask, not the fitted outline. The UI keeps one previous brush state for its undo action; this is not a multi-step history stack.

Use **Save corrections** to persist the edited labels. A successful save creates a new mask revision. The API uses `If-Match` to reject writes based on an older revision. The review UI reloads the opening list for the new revision and clears per-opening overrides because opening IDs are revision-scoped.

The review screen also lists hosted openings and separately identifies detached door/window regions. Detached regions are available for inspection and correction; they are not treated as hosted wall openings by the geometry builder.

## Scale and vertical dimensions

### Plan scale

Without calibration, the backend estimates scale by assigning the longest image side a length of 5.12 m. The review tool can replace that estimate with a two-point measurement. The accepted known-distance units are metres, centimetres and feet. The saved scale is represented in metres per source pixel.

The application does not identify a drawing scale automatically from title blocks, dimension annotations or architectural symbols.

### Vertical dimensions

The review form accepts metres, centimetres, millimetres or feet for vertical values. Plan-level values cover wall height, door head height, window sill height and window head height. Hosted openings can receive their own applicable dimension overrides.

Values are saved in metres and measured from finished floor level. The backend validates the values and applies the selected dimensions to geometry generation. The code-defined defaults and the README discrepancy are documented in [Geometry and measurements](GEOMETRY_AND_MEASUREMENTS.md); consult that document rather than relying on a copied default from an older status note.

## 3D inspection and downloads

After the geometry job completes, the browser loads the GLB artifact into the Three.js viewer. The viewer provides:

- **Perspective** — interactive orbit, pan and zoom inspection.
- **Top-down** — orthographic plan inspection.
- **Front** — orthographic inspection of a selected hosted opening. The selection list is populated from the current hosted-opening response.

The viewer adds semantic door/window indicators from the current hosted-opening data. The opening selector is available in the front view when hosted openings exist.

The preview can be opened in fullscreen. The viewer animates the floor, walls, doors and windows assembling with surface particles. A timeline slider can seek backward or forward, and controls can pause, resume, replay or skip the animation. The camera moves around the model during assembly; dragging takes camera control, which remains available after completion. Reduced-motion preference skips the reveal. This presentation does not modify the saved GLB/OBJ geometry. The viewer does not cast model or ground shadows.

The completed job offers downloads for both GLB and OBJ. If WebGL rendering is unavailable, the frontend provides a message that the file can still be downloaded; the backend download routes remain separate from the viewer.

## Session and access behavior

The application does not create user accounts. Each upload returns a random job-scoped bearer token. The frontend keeps the job ID and token in React memory and sends the token with later requests.

The UI tells the user to keep the tab open. A page reload, tab close or loss of in-memory application state does not restore the capability through a login flow. The server-side job expiry is 24 hours by default, but expiry does not revoke files already downloaded by a client.

The reset action clears the current browser workflow state and allows another upload. It does not itself delete the existing server-side job; the existing job remains subject to normal expiry and operator cleanup.

## Current boundaries

The current implementation does not provide:

- User registration, sign-in, project history or cross-device session recovery.
- Automatic segmentation on upload; the user explicitly starts that stage.
- Automatic acceptance of model predictions; every usable segmentation enters human review.
- Automatic scale extraction from drawing annotations.
- A multi-step brush undo/redo history.
- Public share links or unauthenticated artifact downloads.
- Collaborative editing or multiple concurrent reviewers for one job.
- Structural analysis, building-code checks, construction documentation or a guarantee of measured building accuracy.

The original staging HTTPS hydration issue was corrected with a nonce-based Content Security Policy; full trained-model browser qualification is still outstanding. See [Testing and current status](TESTING_AND_STATUS.md).

## Related documentation

- [Architecture](architecture.md)
- [API reference](API_REFERENCE.md)
- [Geometry and measurements](GEOMETRY_AND_MEASUREMENTS.md)
- [Jobs and storage](JOBS_AND_STORAGE.md)
- [Testing and current status](TESTING_AND_STATUS.md)
