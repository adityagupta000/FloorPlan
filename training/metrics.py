import numpy as np
from scipy import ndimage
from backend.images import NAMES


def counts(target, pred):
    a, b = np.asarray(target), np.asarray(pred)
    if (
        a.shape != b.shape
        or a.dtype.kind not in "ui"
        or b.dtype.kind not in "ui"
        or min(a.min(), b.min()) < 0
        or max(a.max(), b.max()) >= 5
    ):
        raise ValueError("Invalid label pair")
    return np.bincount((5 * a.astype(np.int64) + b).ravel(), minlength=25).reshape(5, 5)


def ratio(a, b):
    return float(a / b) if b else None


def report(matrix):
    rows = []
    for i, name in enumerate(NAMES):
        tp = matrix[i, i]
        support = matrix[i].sum()
        pred = matrix[:, i].sum()
        rows.append(
            dict(
                name=name,
                support=int(support),
                predicted=int(pred),
                precision=ratio(tp, pred),
                recall=ratio(tp, support),
                f1=ratio(2 * tp, support + pred),
                iou=ratio(tp, support + pred - tp),
            )
        )

    def avg(key, subset):
        values = [r[key] for r in subset if r[key] is not None]
        return float(np.mean(values)) if values else None

    return dict(
        matrix=matrix.tolist(),
        classes=rows,
        accuracy=ratio(matrix.trace(), matrix.sum()),
        macro_f1=avg("f1", rows),
        macro_defined=sum(r["f1"] is not None for r in rows),
        foreground_f1=avg("f1", rows[1:]),
        foreground_iou=avg("iou", rows[1:]),
        weighted_f1=ratio(
            sum((r["f1"] or 0) * r["support"] for r in rows), matrix.sum()
        ),
    )


def structures(a, b, iou_threshold=0.5, tolerance=2):
    result = {}
    for cls in (1, 2, 3):
        target, pred = a == cls, b == cls
        tb = target ^ ndimage.binary_erosion(target)
        pb = pred ^ ndimage.binary_erosion(pred)
        boundary_p = ratio(
            (pb & ndimage.binary_dilation(tb, iterations=tolerance)).sum(), pb.sum()
        )
        boundary_r = ratio(
            (tb & ndimage.binary_dilation(pb, iterations=tolerance)).sum(), tb.sum()
        )
        item = dict(boundary_precision=boundary_p, boundary_recall=boundary_r)
        if cls in (2, 3):
            ta, nt = ndimage.label(target, np.ones((3, 3)))
            pa, npred = ndimage.label(pred, np.ones((3, 3)))
            pairs, n = np.unique(
                ta.astype("int64") * (npred + 1) + pa, return_counts=True
            )
            areas_t = np.bincount(ta.ravel())
            areas_p = np.bincount(pa.ravel())
            matches = []
            for code, k in zip(pairs, n):
                t, p = divmod(code, npred + 1)
                if t and p:
                    score = k / (areas_t[t] + areas_p[p] - k)
                    if score >= iou_threshold:
                        matches.append((score, t, p))
            used_t, used_p = set(), set()
            for _, t, p in sorted(matches, reverse=True):
                if t not in used_t and p not in used_p:
                    used_t.add(t)
                    used_p.add(p)
            item.update(tp=len(used_t), fp=npred - len(used_p), fn=nt - len(used_t))
        result[NAMES[cls]] = item
    return result
