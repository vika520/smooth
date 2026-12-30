//! Translation prompt construction and response parsing for an OpenAI-compatible LLM.
use serde_json::{json, Value};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Target {
    /// Chinese -> English; anything else -> Simplified Chinese.
    #[default]
    Auto,
    Zh,
    En,
    Ja,
}

impl Target {
    pub const ALL: [Target; 4] = [Target::Auto, Target::Zh, Target::En, Target::Ja];
}

fn is_cjk(c: char) -> bool {
    matches!(c, '\u{3400}'..='\u{4DBF}' | '\u{4E00}'..='\u{9FFF}' | '\u{F900}'..='\u{FAFF}')
}

fn is_kana(c: char) -> bool {
    matches!(c, '\u{3040}'..='\u{309F}' | '\u{30A0}'..='\u{30FF}' | '\u{31F0}'..='\u{31FF}')
}

/// Resolve `Target::Auto` into a concrete language based on the input script.
pub fn resolve_target(target: Target, text: &str) -> Target {
    match target {
        Target::Auto => {
            let has_cjk = text.chars().any(is_cjk);
            let has_kana = text.chars().any(is_kana);
            if has_cjk && !has_kana {
                Target::En
            } else {
                Target::Zh
            }
        }
        other => other,
    }
}

/// Short native name of the resolved target language for the UI footer.
pub fn target_label(target: Target) -> &'static str {
    match target {
        Target::Auto => "Auto",
        Target::Zh => "中文",
        Target::En => "English",
        Target::Ja => "日本語",
    }
}

fn prompt_language(target: Target) -> &'static str {
    match target {
        Target::Zh | Target::Auto => "natural Simplified Chinese",
        Target::En => "natural English",
        Target::Ja => "natural Japanese",
    }
}

/// Build an OpenAI-compatible Chat Completions request body for translating `text`.
pub fn build_request(model: &str, text: &str, target: Target) -> String {
    let model = if model.trim().is_empty() { "deepseek-chat" } else { model.trim() };
    let lang = prompt_language(resolve_target(target, text));
    let system = format!("You are a concise translator. Translate into {lang}. Preserve meaning and line breaks. Output ONLY the translation without explanations or quotes.");
    json!({
        "model": model,
        "temperature": 0.1,
        "max_tokens": 1024,
        "messages": [
            { "role": "system", "content": system },
            { "role": "user", "content": text }
        ]
    })
    .to_string()
}

fn strip_think(s: &str) -> &str {
    if let Some(end) = s.rfind("</think>") {
        &s[end + "</think>".len()..]
    } else {
        s
    }
}

/// Parse an OpenAI Chat Completions HTTP response body into the translated text.
pub fn parse_response(body: &str) -> Result<String, String> {
    let root: Value = serde_json::from_str(body).map_err(|_| "Invalid JSON from LLM".to_string())?;
    if let Some(err) = root.get("error") {
        let msg = err.get("message").and_then(Value::as_str).or_else(|| err.as_str()).unwrap_or("LLM request failed");
        return Err(msg.to_string());
    }
    let content = root
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|c| c.first())
        .and_then(|c| c.get("message"))
        .and_then(|m| m.get("content"))
        .and_then(Value::as_str)
        .ok_or_else(|| "Empty response from LLM".to_string())?;
    let cleaned = strip_think(content).trim();
    if cleaned.is_empty() {
        return Err("Empty response from LLM".to_string());
    }
    Ok(cleaned.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_detects_chinese_english_and_japanese() {
        assert_eq!(resolve_target(Target::Auto, "你好世界"), Target::En);
        assert_eq!(resolve_target(Target::Auto, "hello world"), Target::Zh);
        assert_eq!(resolve_target(Target::Auto, "こんにちは世界"), Target::Zh);
        assert_eq!(resolve_target(Target::Ja, "hello"), Target::Ja);
        assert_eq!(resolve_target(Target::En, "hello"), Target::En);
    }

    #[test]
    fn builds_request_with_default_model_and_target_language() {
        let req = build_request("", "你好", Target::Auto);
        let v: Value = serde_json::from_str(&req).unwrap();
        assert_eq!(v["model"], "deepseek-chat");
        assert!(v["messages"][0]["content"].as_str().unwrap().contains("natural English"));
        assert_eq!(v["messages"][1]["content"], "你好");
    }

    #[test]
    fn parses_translation_and_strips_think_block() {
        let ok = json!({
            "choices": [{
                "message": { "content": "<think>translating</think>\nHello, world!" }
            }]
        })
        .to_string();
        assert_eq!(parse_response(&ok).unwrap(), "Hello, world!");

        let err = json!({ "error": { "message": "Invalid API key" } }).to_string();
        assert_eq!(parse_response(&err).unwrap_err(), "Invalid API key");
    }
}
