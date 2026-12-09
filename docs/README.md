# FloorPlan3D engineering specification

**Release assessment: hold.** The exported code connects upload, segmentation and OBJ generation. An upload's name determines the on-disk mask codec, anonymous artifact reads have no ownership check, and the browser can announce successful segmentation without displaying the result. Fix these before treating model or rendering improvements as evidence of product quality.

This package is a specification for future changes. Every phase starts at the current Git branch. Paths marked **new** name proposed files relative to the repository root. Reuse an equivalent in the checkout if one exists. The evidence base is the 32-file text export and all 10 documents in the supplied ZIP. The ZIP contains documentation. No verified Git revision, live deployment, checkpoint, dataset, or raw evaluation report accompanied it.

## Reading and execution order

| Order | Assignment                                                    | Entry condition                                | Evidence handed to next phase                                                                                                    |
| ----- | ------------------------------------------------------------- | ---------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------- |
| 1     | [Establish a safe, reproducible baseline](01-foundation.md)   | Full checkout, build inputs inventoried        | Build and runtime baseline, import-safe model, trusted loading contract, lossless label serialization, internal-only legacy path |
| 2     | [Deliver private jobs end to end](02-jobs.md)                 | Phase 1 seams and local host decision          | Transactional job contract, isolated storage, supervised worker and integrated browser workflow with OBJ                         |
| 3     | [Audit labels, splits and evaluation](03-data-evaluation.md)  | Phase 1, licensed inputs for real-data results | Immutable manifests, reconciled sample counts, reusable validation harness and documented baseline                               |
| 4     | [Select and freeze inference](04-inference.md)                | Phases 2 and 3                                 | Frozen checkpoint, preprocessing and coordinate manifest, quality and resource evidence on the intended worker                   |
| 5     | [Build and review measured geometry](05-geometry.md)          | Phases 2 and 4, approved product options       | Reviewed segmentation, calibrated or explicitly estimated geometry, browser-verified GLB and compatibility disposition           |
| 6     | [Qualify the release and rehearse recovery](06-operations.md) | Phases 1–5 and approved budgets/policies       | Staging dossier, restoration and rollback rehearsals, owner go/no-go and post-release evidence                                   |

Phase 3 can start after Phase 1 while the job contract is being implemented. Use separate worktrees. Phase 3 owns dataset readers and metrics. Phase 2 owns API, job state and browser transport. Phase 4 integrates the two using the Phase 1 predictor. Synthetic geometry fixtures can be designed earlier, but the released geometry consumes the frozen coordinate contract. Run the phase-specific tests as each change lands.

## Shared documents

- [Audit and source inventory](assessment.md) identifies actual execution paths, exposed interfaces, verified observations and missing evidence.
- [Target architecture and contracts](architecture.md) defines boundaries, ownership, states, artifact semantics and compatibility.
- [Original recommendation dispositions](dispositions.md) maps the original tasks to retained, simplified, replaced, removed, missing or conditional work.
- [Coding-agent execution protocol](protocol.md) specifies checkout, scope, verification and handoff.
- [Release gates and evidence record](release.md) separates implementation, test, staging and production evidence.
- [Decisions and approvals](decisions.md) identifies who needs to decide what, when and with what evidence.

**First assignment.** Give a coding agent Phase 1, the protocol and the full checkout. It can complete synthetic contracts while requesting missing ML assets. Keep the release blocked until a real trusted checkpoint and an independently usable evaluation set have passed through the same path the browser uses.
