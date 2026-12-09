BEGIN IMMEDIATE;
CREATE TABLE IF NOT EXISTS jobs (
 id TEXT PRIMARY KEY, token_hash TEXT NOT NULL, created INTEGER NOT NULL, expires_at INTEGER NOT NULL,
 width INTEGER NOT NULL CHECK(width>0), height INTEGER NOT NULL CHECK(height>0),
 state TEXT NOT NULL CHECK(state IN ('uploaded','segment_queued','segment_running','review','geometry_queued','geometry_running','completed','failed','expired')),
 revision INTEGER NOT NULL DEFAULT 0, mask_revision INTEGER, attempt TEXT, deadline INTEGER,
 params TEXT, error_code TEXT, warnings TEXT NOT NULL DEFAULT '[]', model_id TEXT,
 CHECK(expires_at>created)
);
CREATE TABLE IF NOT EXISTS artifacts (
 job TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE, kind TEXT NOT NULL, version INTEGER NOT NULL,
 key TEXT NOT NULL UNIQUE, bytes INTEGER NOT NULL, digest TEXT NOT NULL, PRIMARY KEY(job,kind,version)
);
CREATE INDEX IF NOT EXISTS job_queue ON jobs(state,created);
CREATE INDEX IF NOT EXISTS job_expiry ON jobs(expires_at);
CREATE TABLE IF NOT EXISTS admissions (client TEXT NOT NULL, stamp INTEGER NOT NULL);
CREATE INDEX IF NOT EXISTS admission_time ON admissions(stamp);
CREATE TABLE IF NOT EXISTS worker (slot INTEGER PRIMARY KEY CHECK(slot=1), seen INTEGER NOT NULL, model_id TEXT NOT NULL);
PRAGMA user_version=1;
COMMIT;
