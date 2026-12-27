//! Windows native speech recognition (WinRT `Windows.Media.SpeechRecognition`).
use crate::Post;
use std::sync::atomic::{AtomicU32, Ordering::SeqCst};
use std::sync::{Arc, Mutex};
use windows::core::*;
use windows::Foundation::{TimeSpan, TypedEventHandler};
use windows::Globalization::Language;
use windows::Media::SpeechRecognition::*;
use windows::Win32::System::WinRT::{RoInitialize, RoUninitialize, RO_INIT_MULTITHREADED};

/// Events emitted by a single speech recognition session.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Event {
    /// Recognizer compiled constraints and is actively listening to the microphone.
    Listening,
    /// Live hypothesis while the user is still speaking.
    Partial(String),
    /// Final recognised utterance.
    Recognized(String),
    /// Recognition was cancelled by the user.
    Cancelled,
    /// Recognition failed with a categorised reason.
    Error(Problem),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Problem {
    /// Windows online speech recognition privacy policy has not been accepted.
    PrivacyPolicy,
    /// Microphone permission denied or no capture device available.
    Microphone,
    /// Speech language pack is not installed on this Windows system.
    LanguagePack,
    /// Timeout or silence with no recognised speech, with diagnostic detail.
    NoSpeech(String),
    /// Other system error.
    Other(String),
}

static GEN: AtomicU32 = AtomicU32::new(0);
static CANCEL: Mutex<Option<Box<dyn FnOnce() + Send>>> = Mutex::new(None);

/// Cancel any active speech recognition session.
pub fn cancel() {
    GEN.fetch_add(1, SeqCst);
    if let Some(stop) = CANCEL.lock().unwrap().take() {
        stop();
    }
}

/// Start one speech recognition turn on a background worker thread.
/// `language` can be `"auto"` / empty (matches UI/system speech language) or a BCP-47 tag like `"zh-CN"`.
pub fn listen(language: String, post: Post<Event>) {
    cancel();
    let id = GEN.fetch_add(1, SeqCst) + 1;
    let fail = post.clone();
    let r = std::thread::Builder::new().name("speech".into()).stack_size(512 * 1024).spawn(move || {
        let ro_ok = unsafe { RoInitialize(RO_INIT_MULTITHREADED) }.is_ok();
        match run(id, &language, &post) {
            Ok(Some(text)) if GEN.load(SeqCst) == id => post(Event::Recognized(text)),
            Ok(None) if GEN.load(SeqCst) == id => post(Event::Cancelled),
            Err(p) if GEN.load(SeqCst) == id => post(Event::Error(p)),
            _ => {}
        }
        if GEN.load(SeqCst) == id {
            *CANCEL.lock().unwrap() = None;
        }
        if ro_ok {
            unsafe { RoUninitialize() };
        }
    });
    if let Err(e) = r {
        fail(Event::Error(Problem::Other(format!("Cannot start speech thread: {e}"))));
    }
}

fn log_line(msg: &str) {
    let path = crate::util::data_dir().join("voice.log");
    let ts = crate::util::local_now();
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
        use std::io::Write;
        let _ = writeln!(f, "[{ts}] {msg}");
    }
}

fn classify(stage: &str, e: &Error) -> Problem {
    let code = e.code().0 as u32;
    log_line(&format!("{stage} HRESULT=0x{code:08X} msg={}", e.message()));
    match code {
        // SPERR_PRIVACY_POLICY_NOT_ACCEPTED
        0x8004_5509 => Problem::PrivacyPolicy,
        // Audio / microphone access denied or unavailable
        0x8007_0005 | 0x8004_55BC | 0x8004_503F => Problem::Microphone,
        // Language / recognizer not installed
        0x8004_5502 | 0x8004_503A | 0x8004_55A6 => Problem::LanguagePack,
        _ => Problem::Other(format!("{stage}: 0x{code:08X} {}", e.message())),
    }
}

fn audio_problem_text(p: SpeechRecognitionAudioProblem) -> &'static str {
    match p {
        SpeechRecognitionAudioProblem::NoSignal => "NoSignal",
        SpeechRecognitionAudioProblem::TooQuiet => "TooQuiet",
        SpeechRecognitionAudioProblem::TooLoud => "TooLoud",
        SpeechRecognitionAudioProblem::TooNoisy => "TooNoisy",
        SpeechRecognitionAudioProblem::TooFast => "TooFast",
        SpeechRecognitionAudioProblem::TooSlow => "TooSlow",
        _ => "",
    }
}

fn run(id: u32, language: &str, post: &Post<Event>) -> std::result::Result<Option<String>, Problem> {
    let recognizer = create_recognizer(language).map_err(|e| classify("create", &e))?;
    let active_lang = recognizer.CurrentLanguage().and_then(|l| l.LanguageTag()).map(|t| t.to_string()).unwrap_or_else(|_| "unknown".into());
    log_line(&format!("start requested={language} active={active_lang}"));

    // Explicitly add a Dictation topic constraint so Windows 11 unpackaged desktop apps compile a dictation grammar.
    if let (Ok(constraints), Ok(dictation)) = (recognizer.Constraints(), SpeechRecognitionTopicConstraint::Create(SpeechRecognitionScenario::Dictation, &HSTRING::from("dictation"))) {
        let _ = constraints.Append(&dictation);
    }

    // Wait up to 8s for speech to start and stop after 1.3s of trailing silence.
    if let Ok(timeouts) = recognizer.Timeouts() {
        let _ = timeouts.SetInitialSilenceTimeout(TimeSpan { Duration: 8 * 10_000_000 });
        let _ = timeouts.SetEndSilenceTimeout(TimeSpan { Duration: 13 * 1_000_000 });
    }

    // Stream live partial results to the pill and retain the latest non-empty hypothesis.
    let last_partial: Arc<Mutex<String>> = Arc::new(Mutex::new(String::new()));
    let partial_buf = last_partial.clone();
    let live = post.clone();
    let hyp_token = recognizer
        .HypothesisGenerated(&TypedEventHandler::<SpeechRecognizer, SpeechRecognitionHypothesisGeneratedEventArgs>::new(move |_, args| {
            if GEN.load(SeqCst) == id {
                if let Some(a) = args.as_ref() {
                    if let Ok(h) = a.Hypothesis() {
                        if let Ok(t) = h.Text() {
                            let s = t.to_string();
                            if !s.trim().is_empty() {
                                *partial_buf.lock().unwrap() = s.clone();
                                live(Event::Partial(s));
                            }
                        }
                    }
                }
            }
            Ok(())
        }))
        .ok();

    let last_quality: Arc<Mutex<String>> = Arc::new(Mutex::new(String::new()));
    let quality_buf = last_quality.clone();
    let qual_token = recognizer
        .RecognitionQualityDegrading(&TypedEventHandler::<SpeechRecognizer, SpeechRecognitionQualityDegradingEventArgs>::new(move |_, args| {
            if GEN.load(SeqCst) == id {
                if let Some(a) = args.as_ref() {
                    if let Ok(p) = a.Problem() {
                        let txt = audio_problem_text(p);
                        if !txt.is_empty() {
                            *quality_buf.lock().unwrap() = txt.into();
                        }
                    }
                }
            }
            Ok(())
        }))
        .ok();

    let mut compiled = recognizer.CompileConstraintsAsync().map_err(|e| classify("compile", &e))?.join().map_err(|e| classify("compile.join", &e))?;
    let mut comp_status = compiled.Status().map_err(|e| classify("compile.status", &e))?;
    if comp_status != SpeechRecognitionResultStatus::Success {
        log_line(&format!("dictation compile status={comp_status:?}, retrying default grammar"));
        if let Ok(constraints) = recognizer.Constraints() {
            let _ = constraints.Clear();
        }
        compiled = recognizer.CompileConstraintsAsync().map_err(|e| classify("compile2", &e))?.join().map_err(|e| classify("compile2.join", &e))?;
        comp_status = compiled.Status().map_err(|e| classify("compile2.status", &e))?;
    }
    if comp_status != SpeechRecognitionResultStatus::Success {
        log_line(&format!("compile failed status={comp_status:?} lang={active_lang}"));
        use SpeechRecognitionResultStatus as S;
        return Err(match comp_status {
            S::TopicLanguageNotSupported | S::GrammarLanguageMismatch | S::GrammarCompilationFailure => Problem::LanguagePack,
            S::NetworkFailure => Problem::Other(format!("Windows Speech network failure ({active_lang})")),
            _ => Problem::Other(format!("Compile failed: {comp_status:?} ({active_lang})")),
        });
    }

    if GEN.load(SeqCst) != id {
        return Ok(None);
    }
    post(Event::Listening);

    let op = recognizer.RecognizeAsync().map_err(|e| classify("recognize", &e))?;
    let cancel_op = op.clone();
    *CANCEL.lock().unwrap() = Some(Box::new(move || {
        let _ = cancel_op.Cancel();
    }));

    let res = op.join();
    if let Some(tok) = hyp_token {
        let _ = recognizer.RemoveHypothesisGenerated(tok);
    }
    if let Some(tok) = qual_token {
        let _ = recognizer.RemoveRecognitionQualityDegrading(tok);
    }
    let _ = recognizer.Close();

    if GEN.load(SeqCst) != id {
        return Ok(None);
    }

    let result = res.map_err(|e| classify("recognize.join", &e))?;
    let status = result.Status().map_err(|e| classify("result.status", &e))?;
    let text = result.Text().map(|t| t.to_string()).unwrap_or_default();
    let conf = result.Confidence().ok();
    let partial = last_partial.lock().unwrap().trim().to_string();
    let quality = last_quality.lock().unwrap().clone();
    log_line(&format!("done lang={active_lang} status={status:?} conf={conf:?} text={text:?} partial={partial:?} quality={quality:?}"));

    let trimmed = text.trim().to_string();
    if status == SpeechRecognitionResultStatus::Success && !trimmed.is_empty() {
        return Ok(Some(trimmed));
    }
    // If Windows emitted a live hypothesis before timing out or returning empty final text, use it.
    if !partial.is_empty() && matches!(status, SpeechRecognitionResultStatus::Success | SpeechRecognitionResultStatus::TimeoutExceeded | SpeechRecognitionResultStatus::PauseLimitExceeded) {
        return Ok(Some(partial));
    }

    let detail = |kind: &str| if quality.is_empty() { format!("{kind} ({active_lang})") } else { format!("{kind}, {quality} ({active_lang})") };

    use SpeechRecognitionResultStatus as S;
    match status {
        S::Success => Err(Problem::NoSpeech(detail("empty result"))),
        S::TimeoutExceeded => Err(Problem::NoSpeech(detail("timeout"))),
        S::PauseLimitExceeded => Err(Problem::NoSpeech(detail("pause limit"))),
        S::UserCanceled => Ok(None),
        S::MicrophoneUnavailable => Err(Problem::Microphone),
        S::TopicLanguageNotSupported | S::GrammarLanguageMismatch | S::GrammarCompilationFailure => Err(Problem::LanguagePack),
        S::NetworkFailure => Err(Problem::Other(format!("NetworkFailure ({active_lang})"))),
        S::AudioQualityFailure => Err(Problem::Other(detail("AudioQualityFailure"))),
        S::Unknown => Err(Problem::Other(detail("Windows Speech Unknown"))),
        other => Err(Problem::Other(format!("{other:?} ({active_lang})"))),
    }
}

fn create_recognizer(language: &str) -> Result<SpeechRecognizer> {
    let requested = language.trim();
    let mut candidates: Vec<String> = vec![];
    if !requested.is_empty() && !requested.eq_ignore_ascii_case("auto") {
        candidates.push(requested.to_string());
    } else {
        // Prefer the active UI language (e.g. zh-CN on Chinese Windows) before falling back to system default.
        let ui = smooth_core::i18n::tag();
        if !ui.is_empty() {
            candidates.push(ui.to_string());
        }
        if let Ok(sys) = SpeechRecognizer::SystemSpeechLanguage() {
            if let Ok(tag) = sys.LanguageTag() {
                candidates.push(tag.to_string());
            }
        }
    }

    let supported: Vec<String> = match SpeechRecognizer::SupportedTopicLanguages() {
        Ok(list) => list.into_iter().filter_map(|l| l.LanguageTag().ok().map(|t| t.to_string())).collect(),
        Err(_) => vec![],
    };
    log_line(&format!("supported_topic_languages={supported:?} candidates={candidates:?}"));

    for tag in &candidates {
        let matched = supported.iter().find(|s| s.eq_ignore_ascii_case(tag)).or_else(|| {
            let prefix = tag.split('-').next().unwrap_or(tag);
            supported.iter().find(|s| s.split('-').next().is_some_and(|p| p.eq_ignore_ascii_case(prefix)))
        });
        let try_tag = matched.map(|s| s.as_str()).unwrap_or(tag.as_str());
        if let Ok(lang) = Language::CreateLanguage(&HSTRING::from(try_tag)) {
            if let Ok(r) = SpeechRecognizer::Create(&lang) {
                return Ok(r);
            }
        }
    }
    SpeechRecognizer::new()
}
