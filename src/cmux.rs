//! Find sessions that are open in a cmux tab and switch to that tab.
//!
//! cmux records which agent session runs in which surface (tab) and exposes
//! those records through `cmux sessions --json`, which works without a running
//! cmux socket. A record counts as open while its agent process is alive. A
//! surface can host several sessions over time (e.g. after `/clear`), so only
//! the most recently updated record per surface is kept.
//!
//! Outside a cmux terminal nothing here runs a subprocess: every session is
//! simply not open in a tab, and Enter resumes it as usual.

use crate::live::LiveStatus;
use serde::Deserialize;
use std::collections::HashMap;
use std::process::{Command, Stdio};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tab {
    pub workspace_id: String,
    pub surface_id: String,
    pub status: LiveStatus,
}

#[derive(Deserialize)]
struct Listing {
    sessions: Vec<Record>,
}

#[derive(Deserialize)]
struct Record {
    session_id: String,
    surface_id: Option<String>,
    workspace_id: Option<String>,
    #[serde(default)]
    stored_pid_exists: bool,
    #[serde(default)]
    updated_at_unix: f64,
    agent_lifecycle: Option<String>,
    runtime_status: Option<String>,
}

/// Sessions currently open in a cmux tab, keyed by session id. Empty outside
/// cmux, or when its CLI fails or prints something unreadable.
pub fn open_tabs() -> HashMap<String, Tab> {
    if std::env::var_os("CMUX_WORKSPACE_ID").is_none() {
        return HashMap::new();
    }
    run(&["sessions", "--json", "--all"])
        .map(|out| parse(&out))
        .unwrap_or_default()
}

/// Switch cmux to the tab. Returns false if cmux refused or isn't reachable.
pub fn focus(tab: &Tab) -> bool {
    run(&["workspace", "select", "--workspace", &tab.workspace_id]).is_some()
        && run(&[
            "focus-panel",
            "--panel",
            &tab.surface_id,
            "--workspace",
            &tab.workspace_id,
        ])
        .is_some()
}

fn run(args: &[&str]) -> Option<Vec<u8>> {
    let out = Command::new("cmux")
        .args(args)
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
        .ok()?;
    out.status.success().then_some(out.stdout)
}

fn parse(json: &[u8]) -> HashMap<String, Tab> {
    let Ok(listing) = serde_json::from_slice::<Listing>(json) else {
        return HashMap::new();
    };

    let mut newest_by_surface: HashMap<String, Record> = HashMap::new();
    for record in listing.sessions {
        if !record.stored_pid_exists || record.workspace_id.is_none() {
            continue;
        }
        let Some(surface) = record.surface_id.clone() else {
            continue;
        };
        let is_newer = newest_by_surface
            .get(&surface)
            .is_none_or(|current| record.updated_at_unix > current.updated_at_unix);
        if is_newer {
            newest_by_surface.insert(surface, record);
        }
    }

    newest_by_surface
        .into_iter()
        .filter_map(|(surface_id, record)| {
            let busy = [&record.agent_lifecycle, &record.runtime_status]
                .iter()
                .any(|s| s.as_deref() == Some("running"));
            let tab = Tab {
                workspace_id: record.workspace_id?,
                surface_id,
                status: if busy {
                    LiveStatus::Busy
                } else {
                    LiveStatus::Idle
                },
            };
            Some((record.session_id, tab))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn record(session: &str, surface: &str, pid_alive: bool, updated: f64) -> serde_json::Value {
        json!({
            "session_id": session,
            "surface_id": surface,
            "workspace_id": "WS",
            "stored_pid_exists": pid_alive,
            "updated_at_unix": updated,
            "agent_lifecycle": "idle",
            "runtime_status": null,
        })
    }

    fn parse_records(records: Vec<serde_json::Value>) -> HashMap<String, Tab> {
        parse(json!({ "sessions": records }).to_string().as_bytes())
    }

    #[test]
    fn open_session_maps_to_its_tab() {
        let tabs = parse_records(vec![record("sid", "SURF", true, 1.0)]);
        assert_eq!(
            tabs.get("sid"),
            Some(&Tab {
                workspace_id: "WS".into(),
                surface_id: "SURF".into(),
                status: LiveStatus::Idle,
            })
        );
    }

    #[test]
    fn session_with_dead_process_is_not_open() {
        let tabs = parse_records(vec![record("sid", "SURF", false, 1.0)]);
        assert!(tabs.is_empty());
    }

    #[test]
    fn newest_session_in_a_surface_wins() {
        let tabs = parse_records(vec![
            record("before-clear", "SURF", true, 1.0),
            record("after-clear", "SURF", true, 2.0),
            record("other-tab", "OTHER", true, 1.5),
        ]);
        assert!(!tabs.contains_key("before-clear"));
        assert!(tabs.contains_key("after-clear"));
        assert!(tabs.contains_key("other-tab"));
    }

    #[test]
    fn running_lifecycle_or_runtime_is_busy() {
        let mut by_lifecycle = record("a", "S1", true, 1.0);
        by_lifecycle["agent_lifecycle"] = json!("running");
        let mut by_runtime = record("b", "S2", true, 1.0);
        by_runtime["agent_lifecycle"] = json!("unknown");
        by_runtime["runtime_status"] = json!("running");

        let tabs = parse_records(vec![by_lifecycle, by_runtime]);
        assert_eq!(tabs["a"].status, LiveStatus::Busy);
        assert_eq!(tabs["b"].status, LiveStatus::Busy);
    }

    #[test]
    fn unreadable_output_means_no_tabs() {
        assert!(parse(b"not json").is_empty());
    }
}
