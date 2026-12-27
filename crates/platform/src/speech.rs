//! Windows native speech recognition (WinRT `Windows.Media.SpeechRecognition`).
use crate::Post;
use std::sync::atomic::{AtomicU32, Ordering::SeqCst};
use std::sync::Mutex;
use windows::core::*;
use windows::Foundation::{TimeSpan, TypedEventHandler};
use windows::Globalization::Language;
use windows::Media::SpeechRecognition::*;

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
    /// Timeout or silence with no recognised speech.
    NoSpeech,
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
/// `language` can be `"auto"` / empty (Windows default speech language) or a BCP-47 tag like `"zh-CN"`.
pub fn listen(language: String, post: Post<Event>) {
    cancel();
    let id = GEN.fetch_add(1, SeqCst) + 1;
    crate::util::thread("speech", move || {
        match run(id, &language, &post) {
            Ok(Some(text)) if GEN.load(SeqCst) == id => post(Event::Recognized(text)),
            Ok(None) if GEN.load(SeqCst) == id => post(Event::Error(Problem::NoSpeech)),
            Err(p) if GEN.load(SeqCst) == id => post(Event::Error(p)),
            _ => {}
        }
        if GEN.load(SeqCst) == id {
            *CANCEL.lock().unwrap() = None;
        }
    });
}

fn classify(e: &Error) -> Problem {
    let code = e.code().0 as u32;
    match code {
        // SPERR_PRIVACY_POLICY_NOT_ACCEPTED
        0x8004_5509 => Problem::PrivacyPolicy,
        // Audio / microphone access denied or unavailable
        0x8007_0005 | 0x8004_55BC | 0x8004_503F => Problem::Microphone,
        // Language / recognizer not installed
        0x8004_5502 | 0x8004_503A | 0x8004_55A6 => Problem::LanguagePack,
        _ => Problem::Other(e.message()),
    }
}

fn run(id: u32, language: &str, post: &Post<Event>) -> std::result::Result<Option<String>, Problem> {
    let recognizer = create_recognizer(language).map_err(|e| classify(&e))?;

    // Configure reasonable timeouts: wait up to 6s for speech to start, end after 1.1s of silence.
    if let Ok(timeouts) = recognizer.Timeouts() {
        let _ = timeouts.SetInitialSilenceTimeout(TimeSpan { Duration: 6 * 10_000_000 });
        let _ = timeouts.SetEndSilenceTimeout(TimeSpan { Duration: 11 * 1_000_000 });
    }

    // Stream live partial results to the pill while speaking.
    let live = post.clone();
    let token = recognizer
        .HypothesisGenerated(&TypedEventHandler::<SpeechRecognizer, SpeechRecognitionHypothesisGeneratedEventArgs>::new(
            move |_, args| {
                if GEN.load(SeqCst) == id {
                    if let Some(a) = args.as_ref() {
                        if let Ok(h) = a.Hypothesis() {
                            if let Ok(t) = h.Text() {
                                let s = t.to_string();
                                if !s.trim().is_empty() {
                                    live(Event::Partial(s));
                                }
                            }
                        }
                    }
                }
                Ok(())
            },
        ))
        .ok();

    let compiled = recognizer.CompileConstraintsAsync().map_err(|e| classify(&e))?.join().map_err(|e| classify(&e))?;
    if compiled.Status().map_err(|e| classify(&e))? != SpeechRecognitionResultStatus::Success {
        return Err(Problem::LanguagePack);
    }

    if GEN.load(SeqCst) != id {
        return Ok(None);
    }
    post(Event::Listening);

    let op = recognizer.RecognizeAsync().map_err(|e| classify(&e))?;
    let cancel_op = op.clone();
    *CANCEL.lock().unwrap() = Some(Box::new(move || {
        let _ = cancel_op.Cancel();
    }));

    let res = op.join();
    if let Some(tok) = token {
        let _ = recognizer.RemoveHypothesisGenerated(tok);
    }
    let _ = recognizer.Close();

    if GEN.load(SeqCst) != id {
        return Ok(None);
    }

    let result = res.map_err(|e| classify(&e))?;
    let status = result.Status().map_err(|e| classify(&e))?;
    match status {
        SpeechRecognitionResultStatus::Success => {
            let text = result.Text().map_err(|e| classify(&e))?.to_string();
            let trimmed = text.trim().to_string();
            Ok((!trimmed.is_empty()).then_some(trimmed))
        }
        SpeechRecognitionResultStatus::TimeoutExceeded | SpeechRecognitionResultStatus::PauseLimitExceeded => Ok(None),
        SpeechRecognitionResultStatus::UserCanceled => {
            post(Event::Cancelled);
            Ok(None)
        }
        SpeechRecognitionResultStatus::MicrophoneUnavailable => Err(Problem::Microphone),
        SpeechRecognitionResultStatus::NetworkFailure => Err(Problem::Other("Network error during speech recognition".into())),
        _ => Err(Problem::NoSpeech),
    }
}

fn create_recognizer(language: &str) -> Result<SpeechRecognizer> {
    let tag = language.trim();
    if !tag.is_empty() && !tag.eq_ignore_ascii_case("auto") {
        if let Ok(lang) = Language::CreateLanguage(&HSTRING::from(tag)) {
            if let Ok(r) = SpeechRecognizer::Create(&lang) {
                return Ok(r);
            }
        }
    }
    SpeechRecognizer::new()
}
