//! Japanese IME inference with Zenz v3 GGUF models.
//!
//! Install Zig 0.17.1 on PATH. Cargo builds and statically links the bundled
//! engine for the host platform. Supply your own GGUF model at runtime.
//!
//! ```no_run
//! use zenzinfer::{Context, Engine, Error};
//! let mut engine = Engine::open("models/zenz.gguf", 4, 256)?;
//! println!("{}", engine.convert("きょう", None, 96)?);
//! engine.reset();
//! let ctx = Context::before("川に架かる");
//! let scores = engine.score("はし", &["端", "箸", "橋"], Some(&ctx))?;
//! # Ok::<(), Error>(())
//! ```
use std::ffi::{CStr, CString, c_char, c_void};
use std::{fmt, ptr, slice};

/// Optional context and condition tags for Zenz v3 conversion/scoring.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Context<'a> {
    /// Left context (`U+EE02`).
    pub before: Option<&'a str>,
    /// Right context (`U+EE07`, supported by zenz-v3.2+).
    pub after: Option<&'a str>,
    /// Profile text (`U+EE03`).
    pub profile: Option<&'a str>,
    /// Topic text (`U+EE04`).
    pub topic: Option<&'a str>,
    /// Style text (`U+EE05`).
    pub style: Option<&'a str>,
    /// Preference text (`U+EE06`).
    pub preference: Option<&'a str>,
}

impl<'a> Context<'a> {
    pub const fn before(before: &'a str) -> Self {
        Self {
            before: Some(before),
            after: None,
            profile: None,
            topic: None,
            style: None,
            preference: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConversionResult<'a> {
    pub text: &'a str,
    pub log_probability: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct Score {
    /// Includes EOS. Higher is better.
    pub log_probability: f32,
    /// Greedy prefix length excluding EOS.
    pub matched_tokens: i32,
    /// First disagreement or prediction after the candidate.
    pub next_token: i32,
}

type Str = *const c_char;
type Handle = *mut c_void;
type AbortCallback = extern "C" fn(*mut c_void) -> bool;

#[repr(C)]
struct RawContext {
    before: Str,
    after: Str,
    profile: Str,
    topic: Str,
    style: Str,
    preference: Str,
}

unsafe extern "C" {
    fn zenz_open(path: Str, threads: usize, context: usize, out: *mut Handle) -> Str;
    fn zenz_close(engine: Handle);
    fn zenz_reset(engine: Handle);
    fn zenz_set_abort_callback(
        engine: Handle,
        callback: Option<AbortCallback>,
        user_data: *mut c_void,
    );
    fn zenz_vocab_size(engine: Handle) -> usize;
    fn zenz_context_size(engine: Handle) -> usize;
    fn zenz_convert(
        engine: Handle,
        reading: Str,
        ctx: *const RawContext,
        max_tokens: usize,
        out: *mut Str,
    ) -> Str;
    fn zenz_convert_with_score(
        engine: Handle,
        reading: Str,
        ctx: *const RawContext,
        max_tokens: usize,
        out_text: *mut Str,
        out_log_probability: *mut f32,
    ) -> Str;
    fn zenz_score(
        engine: Handle,
        reading: Str,
        ctx: *const RawContext,
        candidates: *const Str,
        count: usize,
        out: *mut Score,
    ) -> Str;
    fn zenz_tokenize(
        engine: Handle,
        text: Str,
        out_tokens: *mut u16,
        max_tokens: usize,
        out_count: *mut usize,
    ) -> Str;
    fn zenz_piece(engine: Handle, token: u16, out_bytes: *mut Str, out_len: *mut usize) -> Str;
    fn zenz_evaluate(
        engine: Handle,
        tokens: *const u16,
        count: usize,
        out_logits: *mut *const f32,
        out_vocab_size: *mut usize,
    ) -> Str;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Error(pub &'static str);
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.0)
    }
}
impl std::error::Error for Error {}

fn input(text: &str) -> Result<CString, Error> {
    CString::new(text).map_err(|_| Error("EmbeddedNul"))
}

fn opt_input(text: Option<&str>) -> Result<Option<CString>, Error> {
    text.map(input).transpose()
}

struct OwnedContext {
    before: Option<CString>,
    after: Option<CString>,
    profile: Option<CString>,
    topic: Option<CString>,
    style: Option<CString>,
    preference: Option<CString>,
}

impl OwnedContext {
    fn new(ctx: &Context<'_>) -> Result<Self, Error> {
        Ok(Self {
            before: opt_input(ctx.before)?,
            after: opt_input(ctx.after)?,
            profile: opt_input(ctx.profile)?,
            topic: opt_input(ctx.topic)?,
            style: opt_input(ctx.style)?,
            preference: opt_input(ctx.preference)?,
        })
    }

    fn as_raw(&self) -> RawContext {
        let ptr_or_null = |s: &Option<CString>| s.as_ref().map_or(ptr::null(), |c| c.as_ptr());
        RawContext {
            before: ptr_or_null(&self.before),
            after: ptr_or_null(&self.after),
            profile: ptr_or_null(&self.profile),
            topic: ptr_or_null(&self.topic),
            style: ptr_or_null(&self.style),
            preference: ptr_or_null(&self.preference),
        }
    }
}

// Non-null C API errors are static NUL-terminated names.
unsafe fn check(err: Str) -> Result<(), Error> {
    if err.is_null() {
        return Ok(());
    }
    let name = unsafe { CStr::from_ptr(err) };
    Err(Error(name.to_str().unwrap_or("UnknownError")))
}

extern "C" fn rust_abort_trampoline(user_data: *mut c_void) -> bool {
    if user_data.is_null() {
        return false;
    }
    let cb = unsafe { &mut *(user_data as *mut Box<dyn FnMut() -> bool + Send>) };
    cb()
}

pub struct Engine {
    handle: Handle,
    abort_cb: Option<*mut Box<dyn FnMut() -> bool + Send>>,
}

// Engine requires `&mut self` for all mutating operations, and `abort_cb` is `Send`.
unsafe impl Send for Engine {}

impl Engine {
    pub fn open(path: &str, threads: usize, context: usize) -> Result<Self, Error> {
        let path = input(path)?;
        let mut handle = ptr::null_mut();
        unsafe { check(zenz_open(path.as_ptr(), threads, context, &mut handle))? };
        Ok(Self {
            handle,
            abort_cb: None,
        })
    }

    pub fn vocab_size(&self) -> usize {
        unsafe { zenz_vocab_size(self.handle) }
    }

    pub fn context_size(&self) -> usize {
        unsafe { zenz_context_size(self.handle) }
    }

    pub fn reset(&mut self) {
        unsafe { zenz_reset(self.handle) }
    }

    /// Registers an abort callback polled during inference. Returning `true`
    /// aborts the current call with `Error("Cancelled")`.
    pub fn set_abort_callback<F>(&mut self, callback: F)
    where
        F: FnMut() -> bool + Send + 'static,
    {
        self.clear_abort_callback();
        let boxed: Box<Box<dyn FnMut() -> bool + Send>> = Box::new(Box::new(callback));
        let raw = Box::into_raw(boxed);
        self.abort_cb = Some(raw);
        unsafe {
            zenz_set_abort_callback(
                self.handle,
                Some(rust_abort_trampoline),
                raw.cast::<c_void>(),
            );
        }
    }

    /// Clears any previously registered abort callback.
    pub fn clear_abort_callback(&mut self) {
        unsafe { zenz_set_abort_callback(self.handle, None, ptr::null_mut()) };
        if let Some(raw) = self.abort_cb.take() {
            unsafe { drop(Box::from_raw(raw)) };
        }
    }

    /// The returned text borrows the engine's output buffer.
    pub fn convert(
        &mut self,
        reading: &str,
        context: Option<&Context<'_>>,
        max_tokens: usize,
    ) -> Result<&str, Error> {
        let reading = input(reading)?;
        let owned_ctx = context.map(OwnedContext::new).transpose()?;
        let raw_ctx = owned_ctx.as_ref().map(OwnedContext::as_raw);
        let ctx_ptr = raw_ctx.as_ref().map_or(ptr::null(), |c| c as *const _);
        let mut out = ptr::null();
        unsafe {
            check(zenz_convert(
                self.handle,
                reading.as_ptr(),
                ctx_ptr,
                max_tokens,
                &mut out,
            ))?;
            // The exclusive borrow prevents conversion or close while the text is in use.
            CStr::from_ptr(out)
                .to_str()
                .map_err(|_| Error("InvalidUtf8"))
        }
    }

    /// Converts a reading and also returns the cumulative log probability (including EOS).
    pub fn convert_with_score(
        &mut self,
        reading: &str,
        context: Option<&Context<'_>>,
        max_tokens: usize,
    ) -> Result<ConversionResult<'_>, Error> {
        let reading = input(reading)?;
        let owned_ctx = context.map(OwnedContext::new).transpose()?;
        let raw_ctx = owned_ctx.as_ref().map(OwnedContext::as_raw);
        let ctx_ptr = raw_ctx.as_ref().map_or(ptr::null(), |c| c as *const _);
        let mut out = ptr::null();
        let mut log_probability = 0.0f32;
        unsafe {
            check(zenz_convert_with_score(
                self.handle,
                reading.as_ptr(),
                ctx_ptr,
                max_tokens,
                &mut out,
                &mut log_probability,
            ))?;
            let text = CStr::from_ptr(out)
                .to_str()
                .map_err(|_| Error("InvalidUtf8"))?;
            Ok(ConversionResult {
                text,
                log_probability,
            })
        }
    }

    /// Returns one score per candidate in input order.
    pub fn score(
        &mut self,
        reading: &str,
        candidates: &[&str],
        context: Option<&Context<'_>>,
    ) -> Result<Vec<Score>, Error> {
        let reading = input(reading)?;
        let owned_ctx = context.map(OwnedContext::new).transpose()?;
        let raw_ctx = owned_ctx.as_ref().map(OwnedContext::as_raw);
        let ctx_ptr = raw_ctx.as_ref().map_or(ptr::null(), |c| c as *const _);
        let words = candidates
            .iter()
            .map(|s| input(s))
            .collect::<Result<Vec<_>, _>>()?;
        let pointers: Vec<_> = words.iter().map(|s| s.as_ptr()).collect();
        let mut scores = vec![Score::default(); words.len()];
        // Both the strings and their pointer array live through the call.
        unsafe {
            check(zenz_score(
                self.handle,
                reading.as_ptr(),
                ctx_ptr,
                pointers.as_ptr(),
                words.len(),
                scores.as_mut_ptr(),
            ))?
        };
        Ok(scores)
    }

    pub fn tokenize(&self, text: &str, max_tokens: usize) -> Result<Vec<u16>, Error> {
        if text.is_empty() {
            return Ok(Vec::new());
        }
        let text = input(text)?;
        let mut tokens = vec![0u16; max_tokens];
        let mut count = 0usize;
        unsafe {
            check(zenz_tokenize(
                self.handle,
                text.as_ptr(),
                tokens.as_mut_ptr(),
                max_tokens,
                &mut count,
            ))?;
        }
        tokens.truncate(count);
        Ok(tokens)
    }

    pub fn piece(&self, token: u16) -> Result<&[u8], Error> {
        let mut bytes = ptr::null();
        let mut len = 0usize;
        unsafe {
            check(zenz_piece(self.handle, token, &mut bytes, &mut len))?;
            Ok(if bytes.is_null() || len == 0 {
                &[]
            } else {
                slice::from_raw_parts(bytes.cast::<u8>(), len)
            })
        }
    }

    pub fn evaluate(&mut self, tokens: &[u16]) -> Result<&[f32], Error> {
        let mut logits = ptr::null();
        let mut vocab = 0usize;
        unsafe {
            check(zenz_evaluate(
                self.handle,
                tokens.as_ptr(),
                tokens.len(),
                &mut logits,
                &mut vocab,
            ))?;
            Ok(if logits.is_null() || vocab == 0 {
                &[]
            } else {
                slice::from_raw_parts(logits, vocab)
            })
        }
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        unsafe { zenz_close(self.handle) };
        if let Some(raw) = self.abort_cb.take() {
            unsafe { drop(Box::from_raw(raw)) };
        }
    }
}
