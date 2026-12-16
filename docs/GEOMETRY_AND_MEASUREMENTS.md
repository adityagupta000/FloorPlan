# Geometry and measurements

- [From labels to shapes](#from-labels-to-shapes) · [Boundary fitting and regularization](#boundary-fitting-and-regularization) · [Hosted and detached openings](#hosted-and-detached-openings)
- [Plan scale](#plan-scale) · [Vertical dimensions](#vertical-dimensions) · [Mesh construction and export](#mesh-construction-and-export)
- [Warnings and limits](#warnings-and-limits) · [Related documentation](#related-documentation)

> How the reviewed 2D label map becomes a measurable 3D scene.

## From labels to shapes

Geometry generation starts from the saved one-channel label mask, not the color preview. The shared class IDs are background 0, wall 1, door 2, window 3 and floor 4.

`backend/obj_generator.py` converts class regions into polygonal footprints. The baseline path groups horizontal pixel runs into rectangles and unions them into per-class Shapely shapes. Pixel-cell edges are placed between pixel centers, preserving the original raster extent and topology, including disconnected regions and holes.

The geometry path uses the same `plan_shapes()` function for opening discovery, review outlines and mesh extrusion. This is important because opening identifiers and fitted opening faces must be based on the same geometry in both review and generation.

```mermaid
flowchart TD
    A["Reviewed grayscale label mask"] --> B["Build per-class pixel-cell footprints"]
    B --> C["Try rectilinear regularization"]
    C --> D{"Accepted as safe?"}
    D -->|"Yes"| E["Use regularized plan shapes"]
    D -->|"No / exception"| Smooth["Try shared-boundary smoothing and axis fitting"]
    Smooth --> SafeSmooth{"Accepted as safe?"}
    SafeSmooth -->|"Yes"| E
    SafeSmooth -->|"No / exception"| F["Use footprint and bounded boundary-fitting path"]
    E --> G["Derive hosted and detached openings"]
    F --> G
    G --> H["Build fitted outline and revision-scoped opening IDs"]
    H --> I["Apply scale, plan dimensions<br/>and per-opening overrides"]
    I --> J["Cut hosted opening regions from wall footprint"]
    J --> K["Extrude floor, walls and opening geometry"]
    K --> L["Create Trimesh scene"]
    L --> M["Export GLB and OBJ"]
    M --> N["Re-import and validate geometry / bounds"]
    N --> O["Store both artifacts for current mask revision"]
```

If regularization declines the plan, the existing footprint-and-boundary-fitting path remains available. If a regularized scene fails during construction, `build_scene()` retries using non-regularized shapes.

## Boundary fitting and regularization

The current implementation tries a rectilinear CAD-style regularization pass first. `backend/regularize.py` estimates wall thickness from mask runs, smooths labels, detects horizontal and vertical wall bands, snaps band centerlines/thicknesses, closes eligible corners and T-junctions, places door/window regions across host-wall depth and derives candidate floor regions from enclosed rooms. It checks the result against the segmentation mask; it declines unsupported or unsafe plans.

If CAD reconstruction declines or raises an exception, `plan_shapes()` tries shared-boundary smoothing. It simplifies shared edges, aligns long nearly horizontal or vertical runs, and protects original door/window shapes and nearby junctions. It accepts a result only when coverage, component and hole counts, adjacency, displacement, and overlap checks pass. If that also declines, the existing footprint-and-boundary fitter partitions the source into 64 px tiles and uses guarded local and diagonal fitting. It keeps original edges when checks fail.

Regularization is an optional improvement, not a requirement for geometry generation. If a regularized shape reaches scene construction but fails with a handled geometry `Problem`, the code retries using the non-regularized path.

## Hosted and detached openings

A door or window is considered hosted when both ends have positive-length contact with the wall boundary. Hosted openings receive an ID containing:

- The current mask revision (`r<revision>`).
- The opening kind (`door` or `window`).
- A shortened SHA-256 identity of the opening geometry.

The opening response includes pixel width, fitted host depth, axis and center. The opening ID is used to connect the review UI, saved per-opening overrides and geometry generation. A changed mask revision creates a new identity scope.

The geometry builder expands the hosted opening footprint across its host wall depth and subtracts it from the wall shape. Door openings leave wall material above the configured door head. Window openings leave wall material below the sill and above the head; the window opening itself receives four frame members (two vertical jamb members and top/bottom rails) where the opening dimensions permit. The configured window frame member size is 35 mm, with member dimensions reduced when needed to fit the opening.

Detached door/window regions are returned separately with their center and bounds. The UI can locate a detached region for correction, and the backend emits `unattached_opening`; detached regions are not treated as ordinary hosted structural openings in the generated wall geometry.

The review API returns a fitted outline generated from the same fitted host faces used during extrusion. In the review UI this outline is read-only; brush edits apply to the saved labels, not the outline.

## Plan scale

Plan scale is measured in metres per source pixel.

If the user does not provide calibration, the code uses an estimate based on a longest plan side of 5.12 m:

\[
\text{estimated scale} = \frac{5.12}{\max(\text{width}_{px},\text{height}_{px})}
\]

The user can calibrate by selecting two points in the source image and entering their known distance. Accepted distance units are metres (`m`), centimetres (`cm`) or feet (`ft`). The backend calculates:

\[
\text{scale} = \frac{\text{known distance in metres}}{\text{pixel distance between the two points}}
\]

The points must be within the source image, separated by at least one pixel, and the known distance must be positive. The resulting largest plan extent must remain within the implementation's scale bound. The UI displays whether the scale is estimated or calibrated. It does not infer a real-world scale automatically from the drawing.

## Vertical dimensions

Vertical values are expressed in metres in saved job parameters. The review UI accepts `m`, `cm`, `mm` or `ft`; the API converts the supplied values to metres before storage. Vertical measurements are relative to finished floor level.

### Defaults in the current backend code

For newly created jobs, `backend/measurements.py` defines:

| Dimension          | Current code default |
| ------------------ | -------------------: |
| Wall height        |               1.20 m |
| Door head height   |               1.20 m |
| Window sill height |               0.60 m |
| Window head height |               1.05 m |

The code also defines `LEGACY_VERTICAL_DIMENSIONS`:

| Dimension          | Legacy value |
| ------------------ | -----------: |
| Wall height        |       2.50 m |
| Door head height   |       2.05 m |
| Window sill height |       0.85 m |
| Window head height |       2.05 m |

When `Store` migrates a version-1 database to version 2, it fills missing saved dimensions using the legacy values. This is different from the defaults used when creating a new job under the current code.

**Documentation discrepancy:** the root `README.md` and the Phase 5 table in `ops/STATUS.md` describe the legacy values as defaults. The current implementation imports `DEFAULT_VERTICAL_DIMENSIONS` for new jobs and uses 1.20 / 1.20 / 0.60 / 1.05 m. These docs report the code behavior for new jobs and retain this warning so a reader does not mistake the legacy values for the current creation defaults.

Vertical inputs are validated before generation:

- Wall/head values must be at least 0.1 m and all vertical values must be no greater than 10 m.
- Door head and window head cannot exceed wall height.
- Window sill must be below window head.
- Window structural height must be at least twice the 35 mm frame member size.
- Per-opening overrides must refer to a hosted opening ID from the current mask revision and may contain only the keys applicable to that opening kind.

The default slab is 30 mm thick and extends below finished floor level 0.0 m. `NOMINAL_WALL_THICKNESS_M` is defined as 40 mm in `backend/measurements.py`, but the current extrusion path does not use it to force all walls to 40 mm. Wall footprints and their thickness come from the segmentation/regularization geometry.

## Mesh construction and export

The backend uses Trimesh polygon extrusion with the `earcut` engine. Plan x/y footprint coordinates are scaled into metres; the mesh transform produces the Y-up model coordinate convention used by the browser viewer. The floor is extruded from -0.03 m to finished floor level 0.0 m. Wall and opening elevations use the resolved vertical values.

The generated scene uses semantic vertex colors:

| Mesh role    | Color source                                   |
| ------------ | ---------------------------------------------- |
| Wall         | `COLORS["wall"]` in `backend/obj_generator.py` |
| Window frame | `COLORS["window"]`                             |
| Floor        | `COLORS["floor"]`                              |

The backend exports two formats:

- **GLB** — binary glTF scene; the frontend loads this file with Three.js `GLTFLoader` for interactive viewing.
- **OBJ** — OBJ scene export with color data included by Trimesh.

Exports are re-imported before storage. Both formats must contain geometry, finite bounds and bounds matching the original scene. The OBJ validation also checks that every re-imported mesh is watertight. The code limits output size and mesh complexity; export failures fail the job rather than publishing a partially validated model.

## Warnings and limits

Non-fatal warnings surfaced by the backend include:

| Warning               | Meaning in the implementation                               |
| --------------------- | ----------------------------------------------------------- |
| `review_segmentation` | A segmentation result is available and requires user review |
| `unattached_opening`  | Some door/window regions are not hosted at both ends        |
| `openings_not_placed` | Regularization skipped one or more opening candidates       |
| `floor_missing`       | No floor shape was available for the scene                  |

The geometry implementation has limits on mask size, run count, polygon parts, face count and exported file size. These are guardrails against pathological input, not a promise that arbitrary plans can be converted. Irregular plans, diagonal plans, noisy labels or poorly connected openings can fall back to the baseline path or require manual correction.

Scale and elevation are user-supplied or estimated inputs; the application does not verify actual building dimensions, code compliance, structural design, construction feasibility or survey accuracy. Generated geometry should be reviewed before use in a downstream design or construction workflow.

## Related documentation

- [Model and inference](MODEL_AND_INFERENCE.md)
- [API reference](API_REFERENCE.md)
- [Jobs and storage](JOBS_AND_STORAGE.md)
- [Testing and current status](TESTING_AND_STATUS.md)
