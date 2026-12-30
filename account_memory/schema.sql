-- Install once on a dedicated D1 database before opting in. No plaintext chat tables.
CREATE TABLE IF NOT EXISTS echo_profiles (
    owner TEXT PRIMARY KEY NOT NULL,
    revision TEXT NOT NULL,
    sealed TEXT NOT NULL
);

-- Only a digest of the login and its expiry. No profile or subject.
CREATE TABLE IF NOT EXISTS echo_signed_out (
    ticket TEXT PRIMARY KEY NOT NULL,
    expires INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS echo_signed_out_expiry ON echo_signed_out(expires);
