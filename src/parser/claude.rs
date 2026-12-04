use crate::session::{Message, Role, Session, SessionSource};
use anyhow::{Context, Result};
use chrono::{DateTime, Utc};
use serde::Deserialize;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use super::{join_consecutive_messages, SessionParser};

#[derive(Debug, Deserialize)]
struct ClaudeLine {
    #[serde(rename = "type")]
    entry_type: String,
    #[serde(rename = "sessionId")]
    session_id: Option<String>,
    cwd: Option<String>,
    #[serde(rename = "gitBranch")]
    git_branch: Option<String>,
    timestamp: Option<String>,
    message: Option<ClaudeMessage>,
    /// Compaction summary flag (v2.0.56+)
    #[serde(rename = "isCompactSummary")]
    is_compact_summary: Option<bool>,
    /// Transcript-only flag (v2.0.55 compaction, also set in v2.0.56+)
    #[serde(rename = "isVisibleInTranscriptOnly")]
    is_visible_in_transcript_only: Option<bool>,
    /// Meta message flag (slash command prompt expansions)
    #[serde(rename = "isMeta")]
    is_meta: Option<bool>,
    /// User-set session title (preferred when present)
    #[serde(rename = "customTitle")]
    custom_title: Option<String>,
    /// Auto-generated session title
    #[serde(rename = "aiTitle")]
    ai_title: Option<String>,
}

#[derive(Debug, Deserialize)]
struct ClaudeMessage {
    role: String,
    content: serde_json::Value,
}

pub struct ClaudeParser;

impl SessionParser for ClaudeParser {
    fn can_parse(path: &Path) -> bool {
        // Claude Code sessions are in ~/.claude/projects/
        path.to_str()
            .map(|s| s.contains(".claude/projects"))
            .unwrap_or(false)
    }

    fn parse_file(path: &Path) -> Result<Session> {
        let file = File::open(path).context("Failed to open file")?;
        let reader = BufReader::with_capacity(64 * 1024, file);

        let mut session_id: Option<String> = None;
        let mut cwd: Option<String> = None;
        let mut git_branch: Option<String> = None;
        let mut latest_timestamp: Option<DateTime<Utc>> = None;
        let mut messages: Vec<Message> = Vec::new();
        let mut custom_title: Option<String> = None;
        let mut ai_title: Option<String> = None;

        for line in reader.lines() {
            let line = line.context("Failed to read line")?;
            if line.trim().is_empty() {
                continue;
            }

            let entry: ClaudeLine = match serde_json::from_str(&line) {
                Ok(e) => e,
                Err(_) => continue, // Skip malformed lines
            };

            // Title entries: keep the latest non-empty value seen
            match entry.entry_type.as_str() {
                "custom-title" => {
                    if let Some(t) = entry.custom_title.filter(|s| !s.is_empty()) {
                        custom_title = Some(t);
                    }
                    continue;
                }
                "ai-title" => {
                    if let Some(t) = entry.ai_title.filter(|s| !s.is_empty()) {
                        ai_title = Some(t);
                    }
                    continue;
                }
                _ => {}
            }

            // Skip non-message entries
            if entry.entry_type != "user" && entry.entry_type != "assistant" {
                continue;
            }

            // Skip synthetic messages (not actual user input):
            // - Compaction summaries (v2.0.56+ isCompactSummary, v2.0.55 isVisibleInTranscriptOnly)
            // - Slash command prompt expansions (isMeta)
            if entry.is_compact_summary == Some(true)
                || entry.is_visible_in_transcript_only == Some(true)
                || entry.is_meta == Some(true)
            {
                continue;
            }

            // Extract session metadata from the first valid message
            if session_id.is_none() {
                session_id = entry.session_id.clone();
            }
            if cwd.is_none() {
                cwd = entry.cwd.clone();
            }
            if git_branch.is_none() {
                git_branch = entry.git_branch.clone();
            }

            // Parse timestamp
            let timestamp = entry
                .timestamp
                .as_ref()
                .and_then(|ts| DateTime::parse_from_rfc3339(ts).ok())
                .map(|dt| dt.with_timezone(&Utc))
                .unwrap_or_else(Utc::now);

            // Update latest timestamp
            if latest_timestamp.is_none() || timestamp > latest_timestamp.unwrap() {
                latest_timestamp = Some(timestamp);
            }

            // Extract message content
            if let Some(msg) = &entry.message {
                let role = match msg.role.as_str() {
                    "user" => Role::User,
                    "assistant" => Role::Assistant,
                    _ => continue,
                };

                let content = extract_content(&msg.content);
                if content.is_empty() {
                    continue;
                }

                if is_injected(&content) {
                    continue;
                }

                messages.push(Message {
                    role,
                    content,
                    timestamp,
                });
            }
        }

        // Fall back to filename for session ID if not found
        let session_id = session_id.unwrap_or_else(|| {
            path.file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("unknown")
                .to_string()
        });

        Ok(Session {
            id: session_id,
            source: SessionSource::ClaudeCode,
            file_path: path.to_path_buf(),
            cwd: cwd.unwrap_or_else(|| ".".to_string()),
            git_branch,
            timestamp: latest_timestamp.unwrap_or_else(Utc::now),
            title: custom_title.or(ai_title),
            messages: join_consecutive_messages(messages),
        })
    }
}

/// Messages Claude Code writes into the user turn itself: slash command
/// expansions, messages from teammates and other sessions, background task
/// results, and output of local commands.
fn is_injected(content: &str) -> bool {
    const PREFIXES: [&str; 5] = [
        "<command-message>",
        "<command-name>",
        "Another Claude session sent a message:",
        "<task-notification>",
        "<local-command-stdout>",
    ];
    let trimmed = content.trim_start();
    PREFIXES.iter().any(|prefix| trimmed.starts_with(prefix))
}

/// Extract text content from Claude's message content field.
/// - User messages: content is a plain string
/// - Assistant messages: content is an array of {type, text} objects
fn extract_content(content: &serde_json::Value) -> String {
    match content {
        // Direct string (user messages)
        serde_json::Value::String(s) => s.clone(),

        // Array of content blocks (assistant messages)
        serde_json::Value::Array(arr) => {
            let mut texts = Vec::new();
            for item in arr {
                if let Some(obj) = item.as_object() {
                    // Only extract "text" type blocks, skip tool_use, thinking, etc.
                    if obj.get("type").and_then(|v| v.as_str()) == Some("text") {
                        if let Some(text) = obj.get("text").and_then(|v| v.as_str()) {
                            texts.push(text.to_string());
                        }
                    }
                }
            }
            texts.join("\n")
        }

        _ => String::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_extract_content_string() {
        let content = serde_json::json!("Hello, world!");
        assert_eq!(extract_content(&content), "Hello, world!");
    }

    #[test]
    fn test_extract_content_array() {
        let content = serde_json::json!([
            {"type": "text", "text": "Hello"},
            {"type": "tool_use", "name": "Read"},
            {"type": "text", "text": "World"}
        ]);
        assert_eq!(extract_content(&content), "Hello\nWorld");
    }

    #[test]
    fn test_parse_file_skips_messages_injected_into_user_turn() {
        let lines = [
            serde_json::json!({"type": "user", "message": {"role": "user", "content": "Why is colorland slow?"}}),
            serde_json::json!({"type": "assistant", "message": {"role": "assistant", "content": [{"type": "text", "text": "Waiting for the nodes report."}]}}),
            serde_json::json!({"type": "user", "message": {"role": "user", "content": "Another Claude session sent a message:\n<teammate-message teammate_id=\"lat-nodes\">\nn2d nodes are slower\n</teammate-message>"}}),
            serde_json::json!({"type": "user", "message": {"role": "user", "content": "<task-notification>\n<status>completed</status>\n<result>Sentry report</result>\n</task-notification>"}}),
            serde_json::json!({"type": "user", "message": {"role": "user", "content": "<local-command-stdout>Compacted</local-command-stdout>"}}),
            serde_json::json!({"type": "assistant", "message": {"role": "assistant", "content": [{"type": "text", "text": "Half of the pods run on n2d."}]}}),
        ];
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("session.jsonl");
        let body: Vec<String> = lines.iter().map(|l| l.to_string()).collect();
        std::fs::write(&path, body.join("\n")).unwrap();

        let session = ClaudeParser::parse_file(&path).unwrap();

        let roles: Vec<Role> = session.messages.iter().map(|m| m.role).collect();
        assert_eq!(roles, vec![Role::User, Role::Assistant]);
        assert_eq!(
            session.messages[1].content,
            "Waiting for the nodes report.\n\nHalf of the pods run on n2d."
        );
    }
}
