//! Voice command intent parsing: prompt construction for an OpenAI-compatible LLM,
//! JSON action extraction, and a fast local fallback when no API key is configured.
use crate::{quickadd, search};
use serde_json::{json, Value};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AppEntry {
    pub id: String,
    pub name: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MediaAction {
    Toggle,
    Next,
    Prev,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShellCommand {
    Lock,
    Sleep,
    Settings,
    QuickSettings,
    Screenshot,
    Clipboard,
    Focus,
    ShowDesktop,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VoiceAction {
    /// Launch an installed app by its id.
    Launch(String),
    /// Open a web URL or safe Windows settings URI.
    Url(String),
    /// Open Start search pre-filled with a query.
    Search(String),
    /// Start a countdown timer in seconds.
    Timer(i64),
    /// Set master volume percentage (0..=100).
    Volume(u8),
    /// Toggle mute.
    Mute,
    /// Control media playback.
    Media(MediaAction),
    /// Trigger a safe built-in shell command.
    Command(ShellCommand),
    /// Nothing to execute (reply only).
    None,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VoicePlan {
    pub action: VoiceAction,
    pub reply: String,
}

fn allowed_url(base: &str) -> bool {
    let low = base.to_ascii_lowercase();
    let local = low.starts_with("http://localhost") && matches!(low.as_bytes().get("http://localhost".len()), None | Some(b':') | Some(b'/'))
        || low.starts_with("http://127.0.0.1") && matches!(low.as_bytes().get("http://127.0.0.1".len()), None | Some(b':') | Some(b'/'));
    low.starts_with("https://") || local
}

/// Normalise an OpenAI-compatible base URL into a `/chat/completions` endpoint.
/// Allows `https://` for any host and `http://` only for `localhost` / `127.0.0.1`.
pub fn endpoint(api_base: &str) -> Option<String> {
    let base = api_base.trim().trim_end_matches('/');
    if base.is_empty() || !allowed_url(base) {
        return None;
    }
    let low = base.to_ascii_lowercase();
    if low.ends_with("/chat/completions") {
        return Some(base.to_string());
    }
    let has_ver = base.rsplit('/').next().is_some_and(|seg| seg.starts_with('v') && seg.len() >= 2 && seg.as_bytes()[1].is_ascii_digit());
    if has_ver {
        Some(format!("{base}/chat/completions"))
    } else {
        Some(format!("{base}/v1/chat/completions"))
    }
}

/// Normalise an OpenAI-compatible STT base URL into an `/audio/transcriptions` endpoint.
pub fn stt_endpoint(stt_base: &str) -> Option<String> {
    let base = stt_base.trim().trim_end_matches('/');
    if base.is_empty() || !allowed_url(base) {
        return None;
    }
    let low = base.to_ascii_lowercase();
    if low.ends_with("/audio/transcriptions") {
        return Some(base.to_string());
    }
    let has_ver = base.rsplit('/').next().is_some_and(|seg| seg.starts_with('v') && seg.len() >= 2 && seg.as_bytes()[1].is_ascii_digit());
    if has_ver {
        Some(format!("{base}/audio/transcriptions"))
    } else {
        Some(format!("{base}/v1/audio/transcriptions"))
    }
}

/// Resample mono `f32` audio to 16 kHz 16-bit PCM WAV, applying automatic gain for quiet microphones.
pub fn encode_wav_16k(samples: &[f32], src_rate: u32) -> Vec<u8> {
    const DST_RATE: u32 = 16_000;
    let src_rate = src_rate.max(1);
    let out_len = if samples.is_empty() { 0 } else { ((samples.len() as u64 * DST_RATE as u64) / src_rate as u64).max(1) as usize };
    let mut mono = Vec::with_capacity(out_len);
    if src_rate == DST_RATE {
        mono.extend_from_slice(samples);
    } else {
        let ratio = src_rate as f64 / DST_RATE as f64;
        for i in 0..out_len {
            let pos = i as f64 * ratio;
            let idx = (pos as usize).min(samples.len().saturating_sub(1));
            let next = (idx + 1).min(samples.len().saturating_sub(1));
            let frac = (pos - idx as f64) as f32;
            mono.push(samples[idx] * (1.0 - frac) + samples[next] * frac);
        }
    }
    // Gentle automatic gain normalisation so quiet microphones (e.g. peak 0.03) become crisp speech.
    let peak = mono.iter().fold(0.0f32, |m, &s| m.max(s.abs()));
    let gain = if peak > 0.004 && peak < 0.75 { (0.85 / peak).min(12.0) } else { 1.0 };
    let data_bytes = (mono.len() * 2) as u32;
    let mut wav = Vec::with_capacity(44 + data_bytes as usize);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(b"fmt ");
    wav.extend_from_slice(&16u32.to_le_bytes()); // PCM chunk size
    wav.extend_from_slice(&1u16.to_le_bytes()); // PCM format
    wav.extend_from_slice(&1u16.to_le_bytes()); // mono
    wav.extend_from_slice(&DST_RATE.to_le_bytes());
    wav.extend_from_slice(&(DST_RATE * 2).to_le_bytes()); // byte rate
    wav.extend_from_slice(&2u16.to_le_bytes()); // block align
    wav.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_bytes.to_le_bytes());
    for s in mono {
        let v = (s * gain).clamp(-1.0, 1.0);
        wav.extend_from_slice(&((v * 32767.0).round() as i16).to_le_bytes());
    }
    wav
}

/// Build an OpenAI/SiliconFlow `multipart/form-data` body for `/audio/transcriptions`.
/// Returns `(content_type_header_value, body_bytes)`.
pub fn build_stt_multipart(model: &str, wav: &[u8]) -> (String, Vec<u8>) {
    const BOUNDARY: &str = "----SmoothVoiceBoundary9a4f2c";
    let model = if model.trim().is_empty() { "FunAudioLLM/SenseVoiceSmall" } else { model.trim() };
    let mut body = Vec::with_capacity(wav.len() + 512);
    body.extend_from_slice(format!("--{BOUNDARY}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n{model}\r\n").as_bytes());
    body.extend_from_slice(format!("--{BOUNDARY}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"voice.wav\"\r\nContent-Type: audio/wav\r\n\r\n").as_bytes());
    body.extend_from_slice(wav);
    body.extend_from_slice(format!("\r\n--{BOUNDARY}--\r\n").as_bytes());
    (format!("multipart/form-data; boundary={BOUNDARY}"), body)
}

/// Strip SenseVoice-style special tokens like `<|zh|><|NEUTRAL|><|Speech|>` from transcription text.
fn strip_stt_tags(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(start) = rest.find("<|") {
        out.push_str(&rest[..start]);
        match rest[start + 2..].find("|>") {
            Some(end) => rest = &rest[start + 2 + end + 2..],
            None => {
                out.push_str(&rest[start..]);
                return out;
            }
        }
    }
    out.push_str(rest);
    out.trim().to_string()
}

/// Parse an OpenAI/SiliconFlow `/audio/transcriptions` JSON response.
pub fn parse_stt_response(body: &str) -> Result<String, String> {
    let root: Value = serde_json::from_str(body).map_err(|_| "Invalid JSON from STT service".to_string())?;
    if let Some(err) = root.get("error") {
        let msg = err.get("message").and_then(Value::as_str).or_else(|| err.as_str()).unwrap_or("STT request failed");
        return Err(msg.to_string());
    }
    if let Some(text) = root.get("text").and_then(Value::as_str) {
        return Ok(strip_stt_tags(text));
    }
    if let Some(msg) = root.get("message").and_then(Value::as_str) {
        return Err(msg.to_string());
    }
    Err("Empty transcription response".to_string())
}

/// Pick up to `max` apps to include in the prompt, prioritising ones that match the spoken text.
pub fn select_candidates<'a>(transcript: &str, apps: &'a [AppEntry], max: usize) -> Vec<&'a AppEntry> {
    if apps.len() <= max {
        return apps.iter().collect();
    }
    let q = strip_open_prefix(transcript);
    let mut ranked: Vec<(i32, usize, &'a AppEntry)> = apps
        .iter()
        .enumerate()
        .map(|(i, a)| {
            let s = match_score(transcript, &a.name).max(match_score(&q, &a.name)).unwrap_or(0);
            (s, i, a)
        })
        .collect();
    ranked.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
    ranked.into_iter().take(max).map(|x| x.2).collect()
}

/// Build an OpenAI-compatible Chat Completions request body.
pub fn build_request(model: &str, transcript: &str, apps: &[AppEntry]) -> String {
    let model = if model.trim().is_empty() { "deepseek-chat" } else { model.trim() };
    let mut catalog = String::new();
    for (i, app) in apps.iter().enumerate() {
        catalog.push_str(&format!("{i}:{}\n", app.name));
    }
    let system = concat!(
        "Windows voice dispatcher. Output ONLY one raw JSON object (no markdown):\n",
        "{\"action\":\"launch\",\"app\":<idx>,\"reply\":\"<short>\"}\n",
        "{\"action\":\"url\",\"url\":\"https://...\",\"reply\":\"<short>\"}\n",
        "{\"action\":\"search\",\"query\":\"<q>\",\"reply\":\"<short>\"}\n",
        "{\"action\":\"timer\",\"seconds\":<int>,\"reply\":\"<short>\"}\n",
        "{\"action\":\"volume\",\"level\":<0..100>,\"reply\":\"<short>\"}\n",
        "{\"action\":\"mute\",\"reply\":\"<short>\"}\n",
        "{\"action\":\"media\",\"cmd\":\"toggle\"|\"next\"|\"prev\",\"reply\":\"<short>\"}\n",
        "{\"action\":\"command\",\"name\":\"lock\"|\"sleep\"|\"settings\"|\"quick\"|\"screenshot\"|\"clipboard\"|\"focus\"|\"show_desktop\",\"reply\":\"<short>\"}\n",
        "{\"action\":\"none\",\"reply\":\"<short>\"}\n",
        "Prefer launch by exact app index (match CN/EN/aliases). If not installed but a known website, use url. Never shutdown/restart/uninstall. Reply <=12 chars in user's language."
    );
    let user = format!("Apps:\n{catalog}Cmd: {transcript}");
    json!({
        "model": model,
        "temperature": 0.0,
        "max_tokens": 96,
        "messages": [
            { "role": "system", "content": system },
            { "role": "user", "content": user }
        ]
    })
    .to_string()
}

/// Parse an OpenAI Chat Completions HTTP response body into a `VoicePlan`.
pub fn parse_response(body: &str, apps: &[AppEntry]) -> Result<VoicePlan, String> {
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
    let json_text = extract_json(content).ok_or_else(|| "Could not find JSON action in LLM reply".to_string())?;
    let obj: Value = serde_json::from_str(json_text).map_err(|_| "Malformed action JSON from LLM".to_string())?;
    plan_from_value(&obj, apps)
}

fn strip_think(s: &str) -> &str {
    if let Some(end) = s.rfind("</think>") {
        &s[end + "</think>".len()..]
    } else {
        s
    }
}

fn extract_json(content: &str) -> Option<&str> {
    let s = strip_think(content).trim();
    let start = s.find('{')?;
    let end = s.rfind('}')?;
    (end >= start).then_some(&s[start..=end])
}

fn plan_from_value(obj: &Value, apps: &[AppEntry]) -> Result<VoicePlan, String> {
    let kind = obj.get("action").and_then(Value::as_str).unwrap_or("none").trim().to_ascii_lowercase();
    let reply = obj.get("reply").and_then(Value::as_str).unwrap_or("").trim().to_string();
    let action = match kind.as_str() {
        "launch" => {
            let resolved = obj
                .get("app")
                .and_then(|v| v.as_u64().and_then(|i| apps.get(i as usize)).or_else(|| v.as_str().and_then(|s| resolve_app(s, apps))))
                .or_else(|| obj.get("name").and_then(Value::as_str).and_then(|s| resolve_app(s, apps)))
                .or_else(|| obj.get("target").and_then(Value::as_str).and_then(|s| resolve_app(s, apps)));
            match resolved {
                Some(a) => VoiceAction::Launch(a.id.clone()),
                None => {
                    // If the model named a known web service not installed locally, fall back to its URL.
                    let hint = obj.get("app").and_then(Value::as_str).or_else(|| obj.get("name").and_then(Value::as_str)).or_else(|| obj.get("target").and_then(Value::as_str)).unwrap_or("");
                    if let Some(url) = known_web_url(hint) {
                        VoiceAction::Url(url.into())
                    } else if !hint.is_empty() {
                        VoiceAction::Search(hint.into())
                    } else {
                        VoiceAction::None
                    }
                }
            }
        }
        "url" => {
            let u = obj.get("url").and_then(Value::as_str).unwrap_or("").trim();
            if is_safe_url(u) {
                VoiceAction::Url(u.to_string())
            } else {
                VoiceAction::None
            }
        }
        "search" => {
            let q = obj.get("query").and_then(Value::as_str).unwrap_or("").trim();
            if q.is_empty() {
                VoiceAction::None
            } else {
                VoiceAction::Search(q.to_string())
            }
        }
        "timer" => {
            let secs = obj.get("seconds").and_then(Value::as_i64).unwrap_or(0);
            if secs > 0 {
                VoiceAction::Timer(secs.clamp(1, 24 * 3600))
            } else {
                VoiceAction::None
            }
        }
        "volume" => {
            let lvl = obj.get("level").and_then(Value::as_i64).unwrap_or(-1);
            if (0..=100).contains(&lvl) {
                VoiceAction::Volume(lvl as u8)
            } else {
                VoiceAction::None
            }
        }
        "mute" => VoiceAction::Mute,
        "media" => match obj.get("cmd").and_then(Value::as_str).unwrap_or("").trim().to_ascii_lowercase().as_str() {
            "toggle" | "play" | "pause" => VoiceAction::Media(MediaAction::Toggle),
            "next" | "skip" => VoiceAction::Media(MediaAction::Next),
            "prev" | "previous" => VoiceAction::Media(MediaAction::Prev),
            _ => VoiceAction::None,
        },
        "command" => match obj.get("name").and_then(Value::as_str).unwrap_or("").trim().to_ascii_lowercase().as_str() {
            "lock" => VoiceAction::Command(ShellCommand::Lock),
            "sleep" => VoiceAction::Command(ShellCommand::Sleep),
            "settings" => VoiceAction::Command(ShellCommand::Settings),
            "quick" | "quick_settings" => VoiceAction::Command(ShellCommand::QuickSettings),
            "screenshot" | "snip" => VoiceAction::Command(ShellCommand::Screenshot),
            "clipboard" | "clips" => VoiceAction::Command(ShellCommand::Clipboard),
            "focus" => VoiceAction::Command(ShellCommand::Focus),
            "show_desktop" | "desktop" => VoiceAction::Command(ShellCommand::ShowDesktop),
            _ => VoiceAction::None,
        },
        _ => VoiceAction::None,
    };
    Ok(VoicePlan { action, reply })
}

fn is_safe_url(u: &str) -> bool {
    let low = u.to_ascii_lowercase();
    low.starts_with("https://") || low.starts_with("http://") || low.starts_with("ms-settings:") || low.starts_with("ms-screenclip:")
}

/// Strip leading politeness / launch verbs in Chinese and English.
fn strip_open_prefix(s: &str) -> String {
    let mut t = s.trim().trim_matches(|c: char| matches!(c, '。' | '，' | '！' | '？' | '.' | ',' | '!' | '?')).trim();
    const PREFIXES: &[&str] =
        &["请帮我", "帮我", "麻烦帮我", "给我", "请", "打开一下", "开一下", "打开", "启动", "运行", "开启", "please ", "can you ", "could you ", "open ", "launch ", "start ", "run "];
    loop {
        let low = t.to_lowercase();
        let mut changed = false;
        for p in PREFIXES {
            if low.starts_with(p) {
                t = t[p.len()..].trim();
                changed = true;
                break;
            }
        }
        if !changed {
            break;
        }
    }
    // Strip trailing Chinese filler like "软件" / "应用" / "客户端" / "程序" / "一下"
    const SUFFIXES: &[&str] = &["软件", "应用", "客户端", "程序", "一下", "app"];
    loop {
        let low = t.to_lowercase();
        let mut changed = false;
        for suf in SUFFIXES {
            if low.ends_with(suf) && t.len() > suf.len() {
                t = t[..t.len() - suf.len()].trim();
                changed = true;
                break;
            }
        }
        if !changed {
            break;
        }
    }
    t.to_string()
}

/// Aliases connecting popular Chinese/English app names.
const ALIASES: &[(&str, &[&str])] = &[
    ("抖音", &["douyin", "抖音"]),
    ("微信", &["wechat", "weixin", "微信"]),
    ("企业微信", &["wecom", "wxwork", "企业微信"]),
    ("钉钉", &["dingtalk", "钉钉"]),
    ("飞书", &["feishu", "lark", "飞书"]),
    ("哔哩哔哩", &["bilibili", "b站", "bili", "哔哩哔哩"]),
    ("网易云音乐", &["cloudmusic", "netease", "网易云", "网易云音乐"]),
    ("QQ音乐", &["qqmusic", "qq音乐"]),
    ("记事本", &["notepad", "记事本"]),
    ("计算器", &["calculator", "calc", "计算器"]),
    ("浏览器", &["edge", "chrome", "firefox", "browser"]),
    ("终端", &["terminal", "powershell", "cmd", "终端"]),
    ("设置", &["settings", "设置"]),
    ("资源管理器", &["explorer", "file explorer", "文件资源管理器"]),
];

fn match_score(query: &str, name: &str) -> Option<i32> {
    let q = query.trim();
    if q.is_empty() {
        return None;
    }
    let mut best = search::score(q, name);
    let q_low = q.to_lowercase();
    let n_low = name.to_lowercase();
    if n_low == q_low {
        best = best.max(Some(1200));
    } else if n_low.contains(&q_low) {
        best = best.max(Some(850 - (n_low.len() as i32) / 4));
    }
    for (canonical, group) in ALIASES {
        if group.iter().any(|a| *a == q_low || q_low.contains(a)) || *canonical == q {
            for alias in *group {
                if n_low == *alias {
                    best = best.max(Some(1150));
                } else if n_low.contains(alias) {
                    best = best.max(Some(820 - (n_low.len() as i32) / 4));
                }
            }
        }
    }
    best
}

fn resolve_app<'a>(target: &str, apps: &'a [AppEntry]) -> Option<&'a AppEntry> {
    let target = target.trim();
    if target.is_empty() {
        return None;
    }
    if let Some(exact) = apps.iter().find(|a| a.id.eq_ignore_ascii_case(target) || a.name.eq_ignore_ascii_case(target)) {
        return Some(exact);
    }
    apps.iter().filter_map(|a| match_score(target, &a.name).map(|s| (s, a))).max_by_key(|x| x.0).filter(|(s, _)| *s >= 400).map(|(_, a)| a)
}

fn known_web_url(name: &str) -> Option<&'static str> {
    let low = name.trim().to_lowercase();
    match low.as_str() {
        "抖音" | "douyin" => Some("https://www.douyin.com"),
        "b站" | "bilibili" | "哔哩哔哩" => Some("https://www.bilibili.com"),
        "百度" | "baidu" => Some("https://www.baidu.com"),
        "知乎" | "zhihu" => Some("https://www.zhihu.com"),
        "微博" | "weibo" => Some("https://weibo.com"),
        "淘宝" | "taobao" => Some("https://www.taobao.com"),
        "京东" | "jd" => Some("https://www.jd.com"),
        "github" => Some("https://github.com"),
        "youtube" | "油管" => Some("https://www.youtube.com"),
        "google" | "谷歌" => Some("https://www.google.com"),
        _ => None,
    }
}

fn parse_volume_level(raw: &str) -> Option<u8> {
    let low = raw.to_lowercase();
    if !(low.contains("音量") || low.contains("声音") || low.contains("volume")) {
        return None;
    }
    if low.contains("最大") || low.contains("满") || low.contains("max") {
        return Some(100);
    }
    if low.contains("最小") || low.contains("关掉") || low.contains("关闭") {
        return Some(0);
    }
    let digits: String = raw.chars().skip_while(|c| !c.is_ascii_digit()).take_while(|c| c.is_ascii_digit()).collect();
    let n: u32 = digits.parse().ok()?;
    (n <= 100).then_some(n as u8)
}

fn has_open_verb(s: &str) -> bool {
    let low = s.to_lowercase();
    const VERBS: &[&str] = &["请帮我", "帮我", "麻烦帮我", "给我", "打开", "启动", "运行", "开启", "开一下", "open ", "launch ", "start ", "run "];
    VERBS.iter().any(|p| low.starts_with(p))
}

fn is_complex_utterance(s: &str) -> bool {
    let low = s.to_lowercase();
    const WORDS: &[&str] = &["搜索", "查一下", "查找", "找一个", "找个", "然后", "并且", "顺便", "发消息", "发微信", "天气", "什么", "怎么", "为什么", "多少", "search", "find ", " then ", " and "];
    WORDS.iter().any(|w| low.contains(w))
}

/// High-confidence instant local matcher (<0.1 ms) so simple voice commands like "打开抖音",
/// "静音", "音量调到50", or "倒计时5分钟" execute immediately without waiting for an LLM round-trip.
/// Returns `None` for complex, fuzzy, or conversational requests so the LLM handles them.
pub fn fast_plan(transcript: &str, apps: &[AppEntry]) -> Option<VoicePlan> {
    let raw = transcript.trim().trim_matches(|c: char| matches!(c, '。' | '，' | '！' | '？' | '.' | ',' | '!' | '?')).trim();
    if raw.is_empty() || is_complex_utterance(raw) {
        return None;
    }
    let low = raw.to_lowercase();
    if let Some(secs) = quickadd::timer(raw) {
        return Some(VoicePlan { action: VoiceAction::Timer(secs), reply: raw.to_string() });
    }
    if matches!(low.as_str(), "静音" | "取消静音" | "关闭声音" | "mute" | "unmute") {
        return Some(VoicePlan { action: VoiceAction::Mute, reply: raw.to_string() });
    }
    if let Some(lvl) = parse_volume_level(raw) {
        return Some(VoicePlan { action: VoiceAction::Volume(lvl), reply: format!("{lvl}%") });
    }
    if matches!(low.as_str(), "锁屏" | "锁定" | "锁定屏幕" | "lock" | "lock screen") {
        return Some(VoicePlan { action: VoiceAction::Command(ShellCommand::Lock), reply: raw.to_string() });
    }
    if matches!(low.as_str(), "休眠" | "睡眠" | "sleep") {
        return Some(VoicePlan { action: VoiceAction::Command(ShellCommand::Sleep), reply: raw.to_string() });
    }
    if matches!(low.as_str(), "截图" | "截屏" | "screenshot") {
        return Some(VoicePlan { action: VoiceAction::Command(ShellCommand::Screenshot), reply: raw.to_string() });
    }
    if matches!(low.as_str(), "显示桌面" | "返回桌面" | "回到桌面" | "show desktop") {
        return Some(VoicePlan { action: VoiceAction::Command(ShellCommand::ShowDesktop), reply: raw.to_string() });
    }
    if matches!(low.as_str(), "剪贴板" | "打开剪贴板" | "clipboard") {
        return Some(VoicePlan { action: VoiceAction::Command(ShellCommand::Clipboard), reply: raw.to_string() });
    }
    if matches!(low.as_str(), "专注模式" | "开启专注" | "开始专注" | "focus") {
        return Some(VoicePlan { action: VoiceAction::Command(ShellCommand::Focus), reply: raw.to_string() });
    }
    if matches!(low.as_str(), "打开设置" | "设置" | "settings") {
        return Some(VoicePlan { action: VoiceAction::Command(ShellCommand::Settings), reply: raw.to_string() });
    }
    if matches!(low.as_str(), "暂停" | "暂停播放" | "播放" | "继续播放" | "pause" | "play") {
        return Some(VoicePlan { action: VoiceAction::Media(MediaAction::Toggle), reply: raw.to_string() });
    }
    if matches!(low.as_str(), "下一首" | "切歌" | "下一曲" | "next" | "next track") {
        return Some(VoicePlan { action: VoiceAction::Media(MediaAction::Next), reply: raw.to_string() });
    }
    if matches!(low.as_str(), "上一首" | "上一曲" | "previous" | "prev") {
        return Some(VoicePlan { action: VoiceAction::Media(MediaAction::Prev), reply: raw.to_string() });
    }
    let open = has_open_verb(raw);
    let target = strip_open_prefix(raw);
    if target.is_empty() {
        return None;
    }
    if let Some((score, app)) = apps.iter().filter_map(|a| match_score(&target, &a.name).map(|s| (s, a))).max_by_key(|x| x.0) {
        let exact = app.name.eq_ignore_ascii_case(&target);
        if exact || (open && score >= 800) {
            return Some(VoicePlan { action: VoiceAction::Launch(app.id.clone()), reply: app.name.clone() });
        }
    }
    if open {
        if let Some(url) = known_web_url(&target) {
            return Some(VoicePlan { action: VoiceAction::Url(url.into()), reply: target });
        }
    }
    None
}

/// Fast local command matcher used when no LLM API key is configured.
pub fn fallback_plan(transcript: &str, apps: &[AppEntry]) -> VoicePlan {
    if let Some(p) = fast_plan(transcript, apps) {
        return p;
    }
    let raw = transcript.trim();
    if raw.is_empty() {
        return VoicePlan { action: VoiceAction::None, reply: String::new() };
    }
    let target = strip_open_prefix(raw);
    if let Some(app) = resolve_app(&target, apps) {
        return VoicePlan { action: VoiceAction::Launch(app.id.clone()), reply: app.name.clone() };
    }
    if let Some(url) = known_web_url(&target) {
        return VoicePlan { action: VoiceAction::Url(url.into()), reply: target };
    }
    VoicePlan { action: VoiceAction::Search(target), reply: raw.to_string() }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_apps() -> Vec<AppEntry> {
        vec![
            AppEntry { id: "ByteDance.Douyin!App".into(), name: "抖音".into() },
            AppEntry { id: "Tencent.WeChat".into(), name: "微信".into() },
            AppEntry { id: "Microsoft.WindowsNotepad".into(), name: "Notepad".into() },
            AppEntry { id: "Google.Chrome".into(), name: "Google Chrome".into() },
        ]
    }

    #[test]
    fn normalises_endpoints_and_blocks_remote_http() {
        assert_eq!(endpoint("https://api.deepseek.com").as_deref(), Some("https://api.deepseek.com/v1/chat/completions"));
        assert_eq!(endpoint("https://api.deepseek.com/v1/").as_deref(), Some("https://api.deepseek.com/v1/chat/completions"));
        assert_eq!(endpoint("https://api.deepseek.com/v1/chat/completions").as_deref(), Some("https://api.deepseek.com/v1/chat/completions"));
        assert_eq!(endpoint("https://ark.cn-beijing.volces.com/api/v3").as_deref(), Some("https://ark.cn-beijing.volces.com/api/v3/chat/completions"));
        assert_eq!(endpoint("http://127.0.0.1:11434/v1").as_deref(), Some("http://127.0.0.1:11434/v1/chat/completions"));
        assert_eq!(endpoint("http://localhost:8000").as_deref(), Some("http://localhost:8000/v1/chat/completions"));
        assert_eq!(endpoint("http://example.com/v1"), None);
        assert_eq!(endpoint(""), None);
    }

    #[test]
    fn parses_llm_launch_by_index_and_fenced_json() {
        let apps = sample_apps();
        let body = json!({
            "choices": [{
                "message": {
                    "content": "<think>user wants Douyin</think>\n```json\n{\"action\":\"launch\",\"app\":0,\"reply\":\"正在打开抖音\"}\n```"
                }
            }]
        })
        .to_string();
        let plan = parse_response(&body, &apps).unwrap();
        assert_eq!(plan.action, VoiceAction::Launch("ByteDance.Douyin!App".into()));
        assert_eq!(plan.reply, "正在打开抖音");
    }

    #[test]
    fn parses_llm_launch_by_alias_name() {
        let apps = sample_apps();
        let body = json!({
            "choices": [{
                "message": {
                    "content": "{\"action\":\"launch\",\"app\":\"Douyin\",\"reply\":\"Opening Douyin\"}"
                }
            }]
        })
        .to_string();
        let plan = parse_response(&body, &apps).unwrap();
        assert_eq!(plan.action, VoiceAction::Launch("ByteDance.Douyin!App".into()));
    }

    #[test]
    fn rejects_unsafe_urls_and_reports_api_errors() {
        let apps = sample_apps();
        let bad_url = json!({
            "choices": [{ "message": { "content": "{\"action\":\"url\",\"url\":\"file:///C:/Windows/cmd.exe\",\"reply\":\"nope\"}" } }]
        })
        .to_string();
        assert_eq!(parse_response(&bad_url, &apps).unwrap().action, VoiceAction::None);

        let api_err = json!({ "error": { "message": "Incorrect API key" } }).to_string();
        assert_eq!(parse_response(&api_err, &apps).unwrap_err(), "Incorrect API key");
    }

    #[test]
    fn fallback_opens_douyin_locally_or_falls_back_to_web() {
        let apps = sample_apps();
        let p = fallback_plan("帮我打开抖音软件。", &apps);
        assert_eq!(p.action, VoiceAction::Launch("ByteDance.Douyin!App".into()));

        let without_douyin = vec![AppEntry { id: "Microsoft.WindowsNotepad".into(), name: "Notepad".into() }];
        let p2 = fallback_plan("打开抖音", &without_douyin);
        assert_eq!(p2.action, VoiceAction::Url("https://www.douyin.com".into()));
    }

    #[test]
    fn request_contains_model_and_apps() {
        let apps = sample_apps();
        let req = build_request("deepseek-chat", "打开抖音", &apps);
        let v: Value = serde_json::from_str(&req).unwrap();
        assert_eq!(v["model"], "deepseek-chat");
        let user = v["messages"][1]["content"].as_str().unwrap();
        assert!(user.contains("0:抖音"));
        assert!(user.contains("打开抖音"));
    }

    #[test]
    fn fast_path_handles_simple_commands_and_defers_complex_ones() {
        let apps = sample_apps();
        assert_eq!(fast_plan("打开抖音。", &apps).unwrap().action, VoiceAction::Launch("ByteDance.Douyin!App".into()));
        assert_eq!(fast_plan("音量调到40%", &apps).unwrap().action, VoiceAction::Volume(40));
        assert_eq!(fast_plan("静音", &apps).unwrap().action, VoiceAction::Mute);
        assert!(fast_plan("打开抖音搜索周杰伦", &apps).is_none());
        assert!(fast_plan("帮我找一个修图软件", &apps).is_none());
    }

    #[test]
    fn stt_endpoints_wav_and_response_work() {
        assert_eq!(stt_endpoint("https://api.siliconflow.cn/v1").as_deref(), Some("https://api.siliconflow.cn/v1/audio/transcriptions"));
        assert_eq!(stt_endpoint("https://api.siliconflow.cn").as_deref(), Some("https://api.siliconflow.cn/v1/audio/transcriptions"));
        assert_eq!(stt_endpoint("http://127.0.0.1:8080/v1").as_deref(), Some("http://127.0.0.1:8080/v1/audio/transcriptions"));
        assert_eq!(stt_endpoint("http://example.com/v1"), None);

        // 0.1s quiet sine at 48 kHz -> 1600 samples at 16 kHz, boosted cleanly.
        let src: Vec<f32> = (0..4800).map(|i| (i as f32 * 0.05).sin() * 0.05).collect();
        let wav = encode_wav_16k(&src, 48_000);
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");
        assert_eq!(wav.len(), 44 + 1600 * 2);

        let (ct, body) = build_stt_multipart("FunAudioLLM/SenseVoiceSmall", &wav);
        assert!(ct.starts_with("multipart/form-data; boundary="));
        assert!(body.windows(b"FunAudioLLM/SenseVoiceSmall".len()).any(|w| w == b"FunAudioLLM/SenseVoiceSmall"));

        let parsed = parse_stt_response(r#"{"text":"<|zh|><|NEUTRAL|><|Speech|>打开抖音"}"#).unwrap();
        assert_eq!(parsed, "打开抖音");
        assert_eq!(parse_stt_response(r#"{"message":"Invalid token"}"#).unwrap_err(), "Invalid token");
    }
}
