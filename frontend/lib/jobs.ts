export type Job = {
  job_id: string;
  state: string;
  revision: number;
  mask_revision: number | null;
  width_px: number;
  height_px: number;
  expires_at: number;
  available_artifacts: string[];
  error_code: string | null;
  warnings: string[];
  scale_mode: string;
  scale_m_per_px: number;
  calibration: {
    a: [number, number];
    b: [number, number];
    distance: number;
    unit: string;
  } | null;
  vertical_dimensions: {
    wall_height: number;
    door_head_height: number;
    window_sill_height: number;
    window_head_height: number;
  };
  vertical_dimensions_explicit: string[];
  opening_overrides: Record<string, Record<string, number>>;
};
export type Session = { id: string; token: string };
export type HostedOpening = {
  opening_id: string;
  kind: "door" | "window";
  width_px: number;
  depth_px: number;
  axis: [number, number];
  center: [number, number];
};
export type OpeningCache = {
  job_id: string;
  mask_revision: number;
  openings: HostedOpening[];
};
export type DetachedOpening = {
  opening_id: string;
  kind: "door" | "window";
  center: [number, number];
  bounds: [number, number, number, number];
};
export type FittedPolygon = {
  exterior: [number, number][];
  interiors: [number, number][][];
};
export type FittedOutline = {
  class_id: number;
  polygons: FittedPolygon[];
};
export type ElevationInputs = {
  vertical_unit?: string;
  dimensions?: Record<string, number>;
  opening_overrides?: {
    opening_id: string;
    dimensions: Record<string, number>;
  }[];
};
export const base = "/api/v1/jobs";
export class ApiError extends Error {
  constructor(
    public status: number,
    message: string,
  ) {
    super(message);
  }
}
export async function api(
  url: string,
  session: Session | null,
  options: RequestInit = {},
) {
  const headers = new Headers(options.headers);
  if (session) headers.set("Authorization", "Bearer " + session.token);
  const r = await fetch(url, { ...options, headers, cache: "no-store" });
  if (!r.ok) {
    const detail = await r.json().catch(() => ({}));
    throw new ApiError(
      r.status,
      detail.error?.message || "Request failed (" + r.status + ")",
    );
  }
  return r;
}
export function endpoint(s: Session, tail = "") {
  return base + "/" + s.id + tail;
}
export const semanticPalette = {
  background: { light: "#F6F6F3", dark: "#17191C" },
  wall: "#B8C0CC",
  door: "#C76B43",
  window: "#38BDF8",
  floor: "#E5D3B3",
} as const;
export function paletteForTheme(dark: boolean) {
  const colors = [
    dark ? semanticPalette.background.dark : semanticPalette.background.light,
    semanticPalette.wall,
    semanticPalette.door,
    semanticPalette.window,
    semanticPalette.floor,
  ];
  return colors.map((color) => [
    Number.parseInt(color.slice(1, 3), 16),
    Number.parseInt(color.slice(3, 5), 16),
    Number.parseInt(color.slice(5, 7), 16),
  ]);
}
export const classes = ["Background", "Wall", "Door", "Window", "Floor"];

// Encode 8-bit grayscale PNG. Canvas.toBlob emits color pixels, which cannot represent the label contract.
export async function encodeMask(labels: Uint8Array, w: number, h: number) {
  const u32 = (v: number) => new Uint8Array([v >>> 24, v >>> 16, v >>> 8, v]);
  function chunk(name: string, data: Uint8Array) {
    const type = new TextEncoder().encode(name);
    let crc = 0xffffffff;
    for (const bytes of [type, data])
      for (const b of bytes) {
        crc ^= b;
        for (let k = 0; k < 8; k++)
          crc = (crc >>> 1) ^ (crc & 1 ? 0xedb88320 : 0);
      }
    return new Blob([u32(data.length), type, new Uint8Array(data), u32(~crc)]);
  }
  const rows = new Uint8Array((w + 1) * h);
  for (let y = 0; y < h; y++)
    rows.set(labels.subarray(y * w, (y + 1) * w), y * (w + 1) + 1);
  const zipped = await new Response(
    new Blob([rows]).stream().pipeThrough(new CompressionStream("deflate")),
  ).arrayBuffer();
  return new Blob(
    [
      new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]),
      chunk("IHDR", new Uint8Array([...u32(w), ...u32(h), 8, 0, 0, 0, 0])),
      chunk("IDAT", new Uint8Array(zipped)),
      chunk("IEND", new Uint8Array()),
    ],
    { type: "image/png" },
  );
}
