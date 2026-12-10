//! OpenCode sessions from its SQLite store (`~/.local/share/opencode/opencode.db`).
//!
//! OpenCode 2 writes `session_v2` → `session_message` (`type` column: user / assistant / synthetic /
//! system / idle …) with the assistant's parts inline in `data.content`, or, for some messages,
//! as `session_part` rows. OpenCode 1 wrote `session` → `message` (role in JSON `data`) → `part`.
//! The 2.x migration copied every v1 session into `session_v2` under the same session and message
//! ids and then stopped writing the v1 tables, so when `session_v2` exists it is the only one
//! read; turn ids (and so point ids) stay the same for migrated sessions.

use std::collections::HashMap;
use std::path::Path;

use rusqlite::{Connection, OpenFlags, params};
use serde_json::Value;

use crate::tools::summarise;
use crate::{Locator, Result, Session, SessionRef, Source, SourceError, Turn, project, push_unique};

/// Read-only: OpenCode may be writing concurrently (WAL), and this tool must never modify it.
fn open(db: &Path) -> Result<Connection> {
    let conn = Connection::open_with_flags(db, OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX)?;
    conn.busy_timeout(std::time::Duration::from_secs(5))?;
    Ok(conn)
}

/// Title prefix of the sessions `ctx replay` creates. They replay prompts that are already
/// indexed from Claude Code, so indexing them, or the subagent sessions under them, would only
/// duplicate those as "past sessions".
pub const REPLAY_TITLE_PREFIX: &str = "ctx-replay · ";

fn has_v2(conn: &Connection) -> Result<bool> {
    Ok(conn.query_row("select exists(select 1 from sqlite_master where type = 'table' and name = 'session_v2')", [], |r| r.get(0))?)
}

pub fn discover(db: &Path) -> Result<Vec<SessionRef>> {
    let conn = open(db)?;
    if has_v2(&conn)? {
        return discover_v2(&conn, db);
    }
    // session.time_updated alone can lag behind streamed parts, so the part count and newest
    // part time are folded into the fingerprint too.
    let mut stmt = conn.prepare(
        "with recursive replay(id) as (
             select id from session where substr(title, 1, length(?1)) = ?1
             union select s.id from session s join replay r on s.parent_id = r.id
         )
         select s.id, s.time_updated,
                (select count(*) from part p where p.session_id = s.id),
                (select coalesce(max(p.time_updated), 0) from part p where p.session_id = s.id)
         from session s
         where s.id not in (select id from replay)
         order by s.id",
    )?;
    let rows = stmt.query_map([REPLAY_TITLE_PREFIX], |r| {
        Ok(SessionRef {
            source: Source::OpenCode,
            id: r.get(0)?,
            fingerprint: format!("{}-{}-{}", r.get::<_, i64>(1)?, r.get::<_, i64>(2)?, r.get::<_, i64>(3)?),
            locator: Locator::OpenCode { db: db.to_path_buf() },
        })
    })?;
    Ok(rows.collect::<rusqlite::Result<_>>()?)
}

fn discover_v2(conn: &Connection, db: &Path) -> Result<Vec<SessionRef>> {
    // Messages are updated in place while they stream, so their newest update time is in the
    // fingerprint along with the counts; parts likewise.
    let mut stmt = conn.prepare(
        "with recursive replay(id) as (
             select id from session_v2 where substr(coalesce(title, ''), 1, length(?1)) = ?1
             union select s.id from session_v2 s join replay r on s.parent_id = r.id
         )
         select s.id, s.time_updated,
                (select count(*) from session_message m where m.session_id = s.id),
                (select coalesce(max(m.time_updated), 0) from session_message m where m.session_id = s.id),
                (select count(*) from session_part p where p.session_id = s.id),
                (select coalesce(max(p.time_updated), 0) from session_part p where p.session_id = s.id)
         from session_v2 s
         where s.id not in (select id from replay)
         order by s.id",
    )?;
    let rows = stmt.query_map([REPLAY_TITLE_PREFIX], |r| {
        Ok(SessionRef {
            source: Source::OpenCode,
            id: r.get(0)?,
            fingerprint: format!(
                "v2-{}-{}-{}-{}-{}",
                r.get::<_, i64>(1)?,
                r.get::<_, i64>(2)?,
                r.get::<_, i64>(3)?,
                r.get::<_, i64>(4)?,
                r.get::<_, i64>(5)?
            ),
            locator: Locator::OpenCode { db: db.to_path_buf() },
        })
    })?;
    Ok(rows.collect::<rusqlite::Result<_>>()?)
}

pub fn load(r: &SessionRef) -> Result<Session> {
    let Locator::OpenCode { db } = &r.locator else {
        return Err(SourceError::NotFound(r.id.clone()));
    };
    load_from(&open(db)?, &r.id)
}

pub fn load_from(conn: &Connection, id: &str) -> Result<Session> {
    if has_v2(conn)? { load_v2(conn, id) } else { load_v1(conn, id) }
}

fn load_v2(conn: &Connection, id: &str) -> Result<Session> {
    let (parent_id, directory, title, created, updated) = conn
        .query_row(
            "select parent_id, directory, title, time_created, time_updated from session_v2 where id = ?1",
            params![id],
            |r| {
                Ok((
                    r.get::<_, Option<String>>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, Option<String>>(2)?,
                    r.get::<_, i64>(3)?,
                    r.get::<_, i64>(4)?,
                ))
            },
        )
        .map_err(|e| match e {
            rusqlite::Error::QueryReturnedNoRows => SourceError::NotFound(id.to_owned()),
            e => e.into(),
        })?;

    let mut parts: HashMap<String, Vec<Value>> = HashMap::new();
    let mut stmt = conn.prepare("select message_id, data from session_part where session_id = ?1 order by message_id, ordinal")?;
    for row in stmt.query_map(params![id], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))? {
        let (message_id, data) = row?;
        if let Ok(v) = serde_json::from_str(&data) {
            parts.entry(message_id).or_default().push(v);
        }
    }

    let mut turns: Vec<Turn> = Vec::new();
    let mut current: Option<Turn> = None;
    let mut stmt = conn.prepare("select id, type, time_created, data from session_message where session_id = ?1 order by seq")?;
    let rows = stmt.query_map(params![id], |r| {
        Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, i64>(2)?, r.get::<_, String>(3)?))
    })?;
    for row in rows {
        let (message_id, kind, ts, data) = row?;
        let Ok(message) = serde_json::from_str::<Value>(&data) else { continue };
        // Only `user` is the person; `synthetic` (subagent results, watchdog nudges), `system`,
        // `shell`, `idle`, `compaction` and switch markers are OpenCode's own.
        match kind.as_str() {
            "user" => {
                let text = message.get("text").and_then(Value::as_str).map(str::trim).unwrap_or_default();
                if !text.is_empty() {
                    turns.extend(current.take());
                    current = Some(Turn { id: message_id, index: turns.len(), ts, user: text.to_owned(), ..Default::default() });
                }
            }
            "assistant" => {
                if let Some(turn) = current.as_mut() {
                    match message.get("content").and_then(Value::as_array).filter(|c| !c.is_empty()) {
                        Some(content) => add_assistant(turn, content),
                        None => add_assistant(turn, parts.get(&message_id).map(Vec::as_slice).unwrap_or_default()),
                    }
                }
            }
            _ => {}
        }
    }
    turns.extend(current);
    if turns.is_empty() {
        return Err(SourceError::Empty(id.to_owned()));
    }
    Ok(Session {
        source: Source::OpenCode,
        id: id.to_owned(),
        parent_id,
        project: project::key(&directory),
        cwd: directory,
        title: title.filter(|t| !t.is_empty()),
        branch: None,
        started_at: created,
        updated_at: updated,
        turns,
    })
}

fn load_v1(conn: &Connection, id: &str) -> Result<Session> {
    let (parent_id, directory, title, created, updated) = conn
        .query_row(
            "select parent_id, directory, title, time_created, time_updated from session where id = ?1",
            params![id],
            |r| Ok((r.get::<_, Option<String>>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?, r.get::<_, i64>(3)?, r.get::<_, i64>(4)?)),
        )
        .map_err(|e| match e {
            rusqlite::Error::QueryReturnedNoRows => SourceError::NotFound(id.to_owned()),
            e => e.into(),
        })?;

    let mut parts: HashMap<String, Vec<Value>> = HashMap::new();
    let mut stmt = conn.prepare("select message_id, data from part where session_id = ?1 order by time_created, id")?;
    for row in stmt.query_map(params![id], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))? {
        let (message_id, data) = row?;
        if let Ok(v) = serde_json::from_str(&data) {
            parts.entry(message_id).or_default().push(v);
        }
    }

    let mut turns: Vec<Turn> = Vec::new();
    let mut current: Option<Turn> = None;
    let mut stmt = conn.prepare("select id, time_created, data from message where session_id = ?1 order by time_created, id")?;
    for row in stmt.query_map(params![id], |r| Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)?, r.get::<_, String>(2)?)))? {
        let (message_id, ts, data) = row?;
        let Ok(message) = serde_json::from_str::<Value>(&data) else { continue };
        let message_parts = parts.get(&message_id).map(Vec::as_slice).unwrap_or_default();
        match message.get("role").and_then(Value::as_str) {
            Some("user") => {
                let text = user_text(message_parts);
                if !text.is_empty() {
                    turns.extend(current.take());
                    current = Some(Turn { id: message_id, index: turns.len(), ts, user: text, ..Default::default() });
                }
            }
            Some("assistant") => {
                if let Some(turn) = current.as_mut() {
                    add_assistant(turn, message_parts);
                }
            }
            _ => {}
        }
    }
    turns.extend(current);
    if turns.is_empty() {
        return Err(SourceError::Empty(id.to_owned()));
    }
    Ok(Session {
        source: Source::OpenCode,
        id: id.to_owned(),
        parent_id,
        project: project::key(&directory),
        cwd: directory,
        title: Some(title).filter(|t| !t.is_empty()),
        branch: None,
        started_at: created,
        updated_at: updated,
        turns,
    })
}

/// Text the person typed. `synthetic` parts are OpenCode's own nudges ("Continue if you have
/// next steps…"), not the user.
fn user_text(parts: &[Value]) -> String {
    parts
        .iter()
        .filter(|p| p.get("type").and_then(Value::as_str) == Some("text"))
        .filter(|p| !p.get("synthetic").and_then(Value::as_bool).unwrap_or(false))
        .filter_map(|p| p.get("text").and_then(Value::as_str).map(str::trim))
        .filter(|t| !t.is_empty())
        .collect::<Vec<_>>()
        .join("\n")
}

fn add_assistant(turn: &mut Turn, parts: &[Value]) {
    for p in parts {
        match p.get("type").and_then(Value::as_str) {
            Some("text") => {
                if let Some(t) = p.get("text").and_then(Value::as_str).map(str::trim).filter(|t| !t.is_empty()) {
                    if !turn.assistant.is_empty() {
                        turn.assistant.push_str("\n\n");
                    }
                    turn.assistant.push_str(t);
                }
            }
            Some("tool") => {
                // v1 names the tool in `tool`, v2 in `name`.
                let name = p.get("tool").or_else(|| p.get("name")).and_then(Value::as_str).unwrap_or("tool");
                let call = summarise(name, p.pointer("/state/input").unwrap_or(&Value::Null));
                turn.tools.push(call.summary);
                if let Some(f) = call.edited_file {
                    push_unique(&mut turn.files, f);
                }
            }
            _ => {} // reasoning, step markers, compaction
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// The subset of OpenCode's schema this reader touches.
    fn fixture() -> (tempfile::TempDir, std::path::PathBuf) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("opencode.db");
        let c = Connection::open(&path).unwrap();
        c.execute_batch(
            "create table session (id text primary key, project_id text not null, parent_id text,
                 slug text not null default '', directory text not null, title text not null,
                 version text not null default '1', time_created integer not null, time_updated integer not null);
             create table message (id text primary key, session_id text not null,
                 time_created integer not null, time_updated integer not null, data text not null);
             create table part (id text primary key, message_id text not null, session_id text not null,
                 time_created integer not null, time_updated integer not null, data text not null);",
        )
        .unwrap();
        (dir, path)
    }

    struct Db(Connection);

    impl Db {
        fn session(&self, id: &str, parent: Option<&str>, dir: &str, title: &str) -> &Self {
            self.0
                .execute(
                    "insert into session (id, project_id, parent_id, directory, title, time_created, time_updated)
                     values (?1, 'global', ?2, ?3, ?4, 1000, 2000)",
                    params![id, parent, dir, title],
                )
                .unwrap();
            self
        }

        fn message(&self, sid: &str, id: &str, ts: i64, role: &str, parts: &[Value]) -> &Self {
            let data = json!({"role": role, "time": {"created": ts}}).to_string();
            self.0
                .execute("insert into message values (?1, ?2, ?3, ?3, ?4)", params![id, sid, ts, data])
                .unwrap();
            for (i, p) in parts.iter().enumerate() {
                self.0
                    .execute(
                        "insert into part values (?1, ?2, ?3, ?4, ?4, ?5)",
                        params![format!("{id}-p{i}"), id, sid, ts + i as i64, p.to_string()],
                    )
                    .unwrap();
            }
            self
        }
    }

    fn text(t: &str) -> Value {
        json!({"type": "text", "text": t})
    }

    #[test]
    fn builds_turns_from_user_and_assistant_messages() {
        let (_d, path) = fixture();
        let db = Db(Connection::open(&path).unwrap());
        db.session("ses1", None, "Z:/no/such/Sedn26", "Requirements question")
            .message("ses1", "m1", 100, "user", &[text("Czy requireNonBlank dotyczy K1?")])
            .message("ses1", "m2", 110, "assistant", &[
                json!({"type": "step-start"}),
                json!({"type": "reasoning", "text": "private"}),
                json!({"type": "tool", "tool": "read", "state": {"input": {"filePath": "K1.java"}, "output": "huge"}}),
                text("Tak, dotyczy K1."),
            ])
            .message("ses1", "m3", 120, "assistant", &[
                json!({"type": "tool", "tool": "edit", "state": {"input": {"filePath": "K1.java"}}}),
                text("Poprawione."),
            ])
            .message("ses1", "m4", 200, "user", &[text("a K2?")]);

        let s = load_from(&db.0, "ses1").unwrap();
        assert_eq!(s.source, Source::OpenCode);
        assert_eq!(s.project, "z:/no/such/sedn26");
        assert_eq!(s.title.as_deref(), Some("Requirements question"));
        assert_eq!((s.started_at, s.updated_at), (1000, 2000));
        assert_eq!(s.turns.len(), 2);
        let t = &s.turns[0];
        assert_eq!((t.id.as_str(), t.ts, t.index), ("m1", 100, 0));
        assert_eq!(t.assistant, "Tak, dotyczy K1.\n\nPoprawione.");
        assert_eq!(t.tools, ["read K1.java", "edit K1.java"]);
        assert_eq!(t.files, ["K1.java"]);
        assert!(!t.assistant.contains("private"));
        assert_eq!(s.turns[1].user, "a K2?");
    }

    #[test]
    fn synthetic_nudges_do_not_start_turns() {
        let (_d, path) = fixture();
        let db = Db(Connection::open(&path).unwrap());
        db.session("ses1", None, "Z:/p", "t")
            .message("ses1", "m1", 100, "user", &[text("real")])
            .message("ses1", "m2", 110, "assistant", &[text("one")])
            .message("ses1", "m3", 120, "user", &[json!({"type": "text", "text": "Continue if you have next steps", "synthetic": true})])
            .message("ses1", "m4", 130, "assistant", &[text("two")]);
        let s = load_from(&db.0, "ses1").unwrap();
        assert_eq!(s.turns.len(), 1);
        assert_eq!(s.turns[0].assistant, "one\n\ntwo");
    }

    #[test]
    fn child_session_is_a_subagent() {
        let (_d, path) = fixture();
        let db = Db(Connection::open(&path).unwrap());
        db.session("parent", None, "Z:/p", "p")
            .session("child", Some("parent"), "Z:/p", "")
            .message("child", "m1", 100, "user", &[text("explore")]);
        let s = load_from(&db.0, "child").unwrap();
        assert_eq!(s.parent_id.as_deref(), Some("parent"));
        assert!(s.title.is_none(), "empty title maps to None");
    }

    #[test]
    fn unknown_and_empty_sessions_are_errors() {
        let (_d, path) = fixture();
        let db = Db(Connection::open(&path).unwrap());
        db.session("empty", None, "Z:/p", "t").message("empty", "m1", 1, "assistant", &[text("x")]);
        assert!(matches!(load_from(&db.0, "nope"), Err(SourceError::NotFound(_))));
        assert!(matches!(load_from(&db.0, "empty"), Err(SourceError::Empty(_))));
    }

    #[test]
    fn corrupt_part_json_is_skipped() {
        let (_d, path) = fixture();
        let db = Db(Connection::open(&path).unwrap());
        db.session("s", None, "Z:/p", "t").message("s", "m1", 100, "user", &[text("q")]);
        db.0.execute("insert into part values ('bad', 'm1', 's', 101, 101, '{not json')", []).unwrap();
        assert_eq!(load_from(&db.0, "s").unwrap().turns[0].user, "q");
    }

    #[test]
    fn discover_fingerprint_changes_when_parts_are_added() {
        let (_d, path) = fixture();
        let db = Db(Connection::open(&path).unwrap());
        db.session("s", None, "Z:/p", "t").message("s", "m1", 100, "user", &[text("q")]);
        let before = discover(&path).unwrap();
        assert_eq!(before.len(), 1);
        assert_eq!(before[0].id, "s");
        db.message("s", "m2", 300, "assistant", &[text("a")]);
        let after = discover(&path).unwrap();
        assert_ne!(before[0].fingerprint, after[0].fingerprint);
        assert_eq!(load(&after[0]).unwrap().turns[0].assistant, "a");
    }

    #[test]
    fn discover_skips_replay_sessions_and_all_their_descendants_only() {
        let (_d, path) = fixture();
        let db = Db(Connection::open(&path).unwrap());
        db.session("s1-replay", None, "Z:/p", "ctx-replay · Why does login fail")
            .session("s2-replay-child", Some("s1-replay"), "Z:/p", "explore auth (@explore subagent)")
            .session("s2b-replay-grandchild", Some("s2-replay-child"), "Z:/p", "general (@general subagent)")
            .session("s3-mentions", None, "Z:/p", "Debugging ctx-replay titles")
            .session("s4-plain", None, "Z:/p", "Login bug")
            .session("s5-plain-child", Some("s4-plain"), "Z:/p", "explore")
            .session("s6-orphan-child", Some("gone"), "Z:/p", "")
            .session("s7-prefix-only", None, "Z:/p", "ctx-replay")
            .session("s8-design", None, "Z:/p", "ctx-replay-design notes")
            .session("s8b-design-child", Some("s8-design"), "Z:/p", "explore")
            .session("s9-upper", None, "Z:/p", "CTX-REPLAY · upper case");
        let all = [
            "s1-replay",
            "s2-replay-child",
            "s2b-replay-grandchild",
            "s3-mentions",
            "s4-plain",
            "s5-plain-child",
            "s6-orphan-child",
            "s7-prefix-only",
            "s8-design",
            "s8b-design-child",
            "s9-upper",
        ];
        for id in all {
            db.message(id, &format!("{id}-m1"), 100, "user", &[text("q")]);
        }
        let ids: Vec<String> = discover(&path).unwrap().into_iter().map(|r| r.id).collect();
        assert_eq!(ids, ["s3-mentions", "s4-plain", "s5-plain-child", "s6-orphan-child", "s7-prefix-only", "s8-design", "s8b-design-child", "s9-upper"]);
    }

    #[test]
    fn reader_never_writes_to_the_database() {
        let (_d, path) = fixture();
        Db(Connection::open(&path).unwrap()).session("s", None, "Z:/p", "t").message("s", "m1", 1, "user", &[text("q")]);
        let conn = open(&path).unwrap();
        assert!(conn.execute("delete from session", []).is_err(), "connection must be read-only");
    }

    /// The subset of OpenCode 2's schema this reader touches.
    fn fixture_v2() -> (tempfile::TempDir, std::path::PathBuf, V2) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("opencode.db");
        let c = Connection::open(&path).unwrap();
        c.execute_batch(
            "create table session_v2 (id text primary key, project_id text not null, parent_id text,
                 slug text not null default '', directory text not null, title text,
                 version text not null default '2', time_created integer not null, time_updated integer not null);
             create table session_message (id text primary key, session_id text not null, type text not null,
                 seq integer not null, time_created integer not null, time_updated integer not null, data text not null);
             create table session_part (message_id text not null, session_id text not null, ordinal integer not null,
                 type text not null, call_id text, time_created integer not null, time_updated integer not null,
                 data text not null, primary key (message_id, ordinal));",
        )
        .unwrap();
        (dir, path, V2(c))
    }

    struct V2(Connection);

    impl V2 {
        fn session(&self, id: &str, parent: Option<&str>, dir: &str, title: Option<&str>) -> &Self {
            self.0
                .execute(
                    "insert into session_v2 (id, project_id, parent_id, directory, title, time_created, time_updated)
                     values (?1, 'global', ?2, ?3, ?4, 1000, 2000)",
                    params![id, parent, dir, title],
                )
                .unwrap();
            self
        }

        /// `seq` orders messages; `ts` is the creation time and deliberately independent of it.
        fn message(&self, sid: &str, id: &str, seq: i64, ts: i64, kind: &str, data: Value) -> &Self {
            self.0
                .execute(
                    "insert into session_message values (?1, ?2, ?3, ?4, ?5, ?5, ?6)",
                    params![id, sid, kind, seq, ts, data.to_string()],
                )
                .unwrap();
            self
        }

        fn user(&self, sid: &str, id: &str, seq: i64, text: &str) -> &Self {
            self.message(sid, id, seq, seq * 10, "user", json!({"time": {"created": seq * 10}, "text": text}))
        }

        fn assistant(&self, sid: &str, id: &str, seq: i64, content: &[Value]) -> &Self {
            self.message(sid, id, seq, seq * 10, "assistant", json!({"agent": "build", "content": content, "finish": "stop"}))
        }

        fn part(&self, sid: &str, mid: &str, ordinal: i64, ts: i64, data: Value) -> &Self {
            let kind = data["type"].as_str().unwrap().to_owned();
            self.0
                .execute(
                    "insert into session_part values (?1, ?2, ?3, ?4, null, ?5, ?5, ?6)",
                    params![mid, sid, ordinal, kind, ts, data.to_string()],
                )
                .unwrap();
            self
        }
    }

    fn v2_tool(name: &str, input: Value) -> Value {
        json!({"type": "tool", "id": "call_1", "name": name, "executed": true,
               "state": {"status": "completed", "input": input, "content": [{"type": "text", "text": "huge output"}]}})
    }

    #[test]
    fn v2_builds_turns_from_inline_content() {
        let (_d, _p, db) = fixture_v2();
        db.session("ses1", None, "Z:/no/such/Sedn26", Some("Requirements question"))
            .user("ses1", "m1", 1, "Czy requireNonBlank dotyczy K1?")
            .assistant("ses1", "m2", 2, &[
                json!({"type": "reasoning", "text": "private", "time": {"created": 1}}),
                v2_tool("read", json!({"path": "K1.java"})),
                text("Tak, dotyczy K1."),
            ])
            .assistant("ses1", "m3", 3, &[v2_tool("edit", json!({"path": "K1.java", "oldString": "a", "newString": "b"})), text("Poprawione.")])
            .user("ses1", "m4", 4, "a K2?");

        let s = load_from(&db.0, "ses1").unwrap();
        assert_eq!(s.source, Source::OpenCode);
        assert_eq!(s.project, "z:/no/such/sedn26");
        assert_eq!(s.cwd, "Z:/no/such/Sedn26");
        assert_eq!(s.title.as_deref(), Some("Requirements question"));
        assert_eq!((s.started_at, s.updated_at), (1000, 2000));
        assert_eq!(s.turns.len(), 2);
        let t = &s.turns[0];
        assert_eq!((t.id.as_str(), t.ts, t.index), ("m1", 10, 0));
        assert_eq!(t.user, "Czy requireNonBlank dotyczy K1?");
        assert_eq!(t.assistant, "Tak, dotyczy K1.\n\nPoprawione.");
        assert_eq!(t.tools, ["read K1.java", "edit K1.java"]);
        assert_eq!(t.files, ["K1.java"]);
        assert!(!t.assistant.contains("private"));
        assert!(!t.assistant.contains("huge output"));
        assert_eq!((s.turns[1].id.as_str(), s.turns[1].index, s.turns[1].user.as_str()), ("m4", 1, "a K2?"));
    }

    #[test]
    fn v2_reads_parts_when_inline_content_is_empty_in_ordinal_order() {
        let (_d, _p, db) = fixture_v2();
        db.session("s", None, "Z:/p", Some("t")).user("s", "m1", 1, "q").assistant("s", "m2", 2, &[]);
        // Inserted out of order, with creation times that disagree with the ordinal.
        db.part("s", "m2", 2, 100, text("second"))
            .part("s", "m2", 0, 300, json!({"type": "reasoning", "text": "private"}))
            .part("s", "m2", 1, 200, v2_tool("shell", json!({"command": "mvn test\nmore", "description": "Run tests"})))
            .part("s", "m2", 3, 50, text("third"));
        let t = &load_from(&db.0, "s").unwrap().turns[0];
        assert_eq!(t.assistant, "second\n\nthird");
        assert_eq!(t.tools, ["shell Run tests"]);
    }

    #[test]
    fn v2_inline_content_wins_over_parts() {
        let (_d, _p, db) = fixture_v2();
        db.session("s", None, "Z:/p", Some("t")).user("s", "m1", 1, "q").assistant("s", "m2", 2, &[text("inline")]);
        db.part("s", "m2", 0, 1, text("from parts"));
        assert_eq!(load_from(&db.0, "s").unwrap().turns[0].assistant, "inline");
    }

    #[test]
    fn v2_messages_follow_seq_not_creation_time() {
        let (_d, _p, db) = fixture_v2();
        db.session("s", None, "Z:/p", Some("t"))
            .message("s", "m2", 2, 5, "assistant", json!({"content": [text("answer")]}))
            .message("s", "m1", 1, 900, "user", json!({"text": "question"}));
        let s = load_from(&db.0, "s").unwrap();
        assert_eq!(s.turns.len(), 1);
        assert_eq!((s.turns[0].user.as_str(), s.turns[0].assistant.as_str(), s.turns[0].ts), ("question", "answer", 900));
    }

    #[test]
    fn v2_only_user_messages_start_turns() {
        let (_d, _p, db) = fixture_v2();
        db.session("s", None, "Z:/p", Some("t"))
            .user("s", "m1", 1, "real")
            .assistant("s", "m2", 2, &[text("one")])
            .message("s", "m3", 3, 30, "idle", json!({"outcome": "succeeded"}))
            .message("s", "m4", 4, 40, "synthetic", json!({"metadata": {"source": "subagent"}, "text": "<background-result>child said</background-result>"}))
            .message("s", "m5", 5, 50, "system", json!({"text": "The available tools have changed."}))
            .message("s", "m6", 6, 60, "shell", json!({"text": "ls"}))
            .message("s", "m7", 7, 70, "compaction", json!({"status": "completed", "summary": "## Objective"}))
            .message("s", "m8", 8, 80, "agent-switched", json!({"agent": "plan"}))
            .assistant("s", "m9", 9, &[text("two")])
            .user("s", "m10", 10, "   ");
        let s = load_from(&db.0, "s").unwrap();
        assert_eq!(s.turns.len(), 1);
        assert_eq!(s.turns[0].user, "real");
        assert_eq!(s.turns[0].assistant, "one\n\ntwo");
    }

    #[test]
    fn v2_assistant_before_any_user_is_dropped() {
        let (_d, _p, db) = fixture_v2();
        db.session("s", None, "Z:/p", Some("t")).assistant("s", "m1", 1, &[text("orphan")]).user("s", "m2", 2, "q");
        let s = load_from(&db.0, "s").unwrap();
        assert_eq!(s.turns.len(), 1);
        assert_eq!(s.turns[0].assistant, "");
    }

    #[test]
    fn v2_child_session_and_null_or_empty_title() {
        let (_d, _p, db) = fixture_v2();
        db.session("parent", None, "Z:/p", Some("p"))
            .session("child", Some("parent"), "Z:/p", Some(""))
            .session("untitled", None, "Z:/p", None)
            .user("child", "m1", 1, "explore")
            .user("untitled", "m2", 1, "q");
        let s = load_from(&db.0, "child").unwrap();
        assert_eq!(s.parent_id.as_deref(), Some("parent"));
        assert!(s.title.is_none(), "empty title maps to None");
        assert!(load_from(&db.0, "untitled").unwrap().title.is_none(), "null title maps to None");
    }

    #[test]
    fn v2_unknown_and_empty_sessions_are_errors() {
        let (_d, _p, db) = fixture_v2();
        db.session("empty", None, "Z:/p", Some("t")).assistant("empty", "m1", 1, &[text("x")]);
        assert!(matches!(load_from(&db.0, "nope"), Err(SourceError::NotFound(_))));
        assert!(matches!(load_from(&db.0, "empty"), Err(SourceError::Empty(_))));
    }

    #[test]
    fn v2_corrupt_message_and_part_json_are_skipped() {
        let (_d, _p, db) = fixture_v2();
        db.session("s", None, "Z:/p", Some("t")).user("s", "m1", 1, "q").assistant("s", "m3", 3, &[]);
        db.0.execute("insert into session_message values ('m2', 's', 'assistant', 2, 20, 20, '{not json')", []).unwrap();
        db.0.execute("insert into session_part values ('m3', 's', 0, 'text', null, 30, 30, '{not json')", []).unwrap();
        db.part("s", "m3", 1, 31, text("kept"));
        let t = &load_from(&db.0, "s").unwrap().turns[0];
        assert_eq!((t.user.as_str(), t.assistant.as_str()), ("q", "kept"));
    }

    #[test]
    fn v2_is_read_instead_of_v1_when_both_exist() {
        // A migrated store: OpenCode 2 copied the v1 session into session_v2 and stopped writing v1.
        let (_d, path) = fixture();
        let v1 = Db(Connection::open(&path).unwrap());
        v1.session("ses1", None, "Z:/p", "old title").message("ses1", "m1", 100, "user", &[text("stale v1 copy")]);
        v1.0.execute_batch(
            "create table session_v2 (id text primary key, project_id text not null, parent_id text,
                 slug text not null default '', directory text not null, title text,
                 version text not null default '2', time_created integer not null, time_updated integer not null);
             create table session_message (id text primary key, session_id text not null, type text not null,
                 seq integer not null, time_created integer not null, time_updated integer not null, data text not null);
             create table session_part (message_id text not null, session_id text not null, ordinal integer not null,
                 type text not null, call_id text, time_created integer not null, time_updated integer not null,
                 data text not null, primary key (message_id, ordinal));",
        )
        .unwrap();
        let db = V2(Connection::open(&path).unwrap());
        db.session("ses1", None, "Z:/p", Some("new title")).user("ses1", "m1", 1, "v2 copy").user("ses1", "m2", 2, "newer prompt");
        db.session("ses2", None, "Z:/p", Some("v2 only")).user("ses2", "m3", 1, "q");

        let refs = discover(&path).unwrap();
        assert_eq!(refs.iter().map(|r| r.id.as_str()).collect::<Vec<_>>(), ["ses1", "ses2"]);
        assert!(refs.iter().all(|r| r.fingerprint.starts_with("v2-")));
        let s = load(&refs[0]).unwrap();
        assert_eq!(s.title.as_deref(), Some("new title"));
        assert_eq!(s.turns.iter().map(|t| t.id.as_str()).collect::<Vec<_>>(), ["m1", "m2"], "migrated message ids keep their turn ids");
        assert_eq!(s.turns[0].user, "v2 copy");
    }

    #[test]
    fn v2_discover_fingerprint_changes_on_new_or_updated_messages_and_parts() {
        let (_d, path, db) = fixture_v2();
        db.session("s", None, "Z:/p", Some("t")).user("s", "m1", 1, "q").assistant("s", "m2", 2, &[]);
        let fp = || discover(&path).unwrap()[0].fingerprint.clone();
        let mut seen = vec![fp()];
        db.message("s", "m3", 3, 30, "idle", json!({}));
        seen.push(fp());
        db.0.execute("update session_message set time_updated = 999, data = ?1 where id = 'm2'", [json!({"content": [text("streamed")]}).to_string()]).unwrap();
        seen.push(fp());
        db.part("s", "m2", 0, 1, text("p"));
        seen.push(fp());
        db.0.execute("update session_part set time_updated = 5000 where message_id = 'm2'", []).unwrap();
        seen.push(fp());
        let unique: std::collections::HashSet<_> = seen.iter().collect();
        assert_eq!(unique.len(), seen.len(), "every change must change the fingerprint: {seen:?}");
        assert_eq!(load(&discover(&path).unwrap()[0]).unwrap().turns[0].assistant, "streamed");
    }

    #[test]
    fn v2_discover_skips_replay_sessions_and_all_their_descendants_only() {
        let (_d, path, db) = fixture_v2();
        db.session("s1-replay", None, "Z:/p", Some("ctx-replay · Why does login fail"))
            .session("s2-replay-child", Some("s1-replay"), "Z:/p", Some("explore auth (@explore subagent)"))
            .session("s2b-replay-grandchild", Some("s2-replay-child"), "Z:/p", None)
            .session("s3-mentions", None, "Z:/p", Some("Debugging ctx-replay titles"))
            .session("s4-plain", None, "Z:/p", Some("Login bug"))
            .session("s5-plain-child", Some("s4-plain"), "Z:/p", None)
            .session("s6-orphan-child", Some("gone"), "Z:/p", Some(""))
            .session("s7-prefix-only", None, "Z:/p", Some("ctx-replay"))
            .session("s9-upper", None, "Z:/p", Some("CTX-REPLAY · upper case"))
            .session("s10-null-title", None, "Z:/p", None);
        let ids: Vec<String> = discover(&path).unwrap().into_iter().map(|r| r.id).collect();
        assert_eq!(ids, ["s10-null-title", "s3-mentions", "s4-plain", "s5-plain-child", "s6-orphan-child", "s7-prefix-only", "s9-upper"]);
    }

    #[test]
    fn v2_reader_never_writes_to_the_database() {
        let (_d, path, db) = fixture_v2();
        db.session("s", None, "Z:/p", Some("t")).user("s", "m1", 1, "q");
        let conn = open(&path).unwrap();
        assert!(load_from(&conn, "s").is_ok());
        assert!(conn.execute("delete from session_v2", []).is_err(), "connection must be read-only");
    }
}
