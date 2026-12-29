use zenzinfer::{Context, Engine, Error};

#[test]
fn invalid_arguments() {
    assert_eq!(
        Engine::open("missing", 0, 256).err(),
        Some(Error("InvalidThreadCount"))
    );
    assert_eq!(
        Engine::open("path\0x", 1, 256).err(),
        Some(Error("EmbeddedNul"))
    );
}

#[test]
fn convert_reset_and_score() -> Result<(), Error> {
    let path = "models/zenz.gguf";
    if !std::path::Path::new(path).exists() {
        return Ok(());
    }
    let mut engine = Engine::open(path, 4, 256)?;
    assert_eq!(
        engine.convert("きょうはいいてんきです", None, 96)?,
        "今日はいい天気です"
    );
    engine.reset();
    assert!(engine.score("はし", &[], None)?.is_empty());
    assert_eq!(
        engine.score("はし", &["橋\0"], None).unwrap_err(),
        Error("EmbeddedNul")
    );
    let ctx = Context::before("川に架かる");
    let scores = engine.score("はし", &["端", "箸", "橋"], Some(&ctx))?;
    assert_eq!(scores.len(), 3);
    assert!(scores[2].log_probability > scores[0].log_probability);
    assert!(scores[2].log_probability > scores[1].log_probability);
    assert_eq!(scores[2].matched_tokens, 1);
    assert_eq!(scores[2].next_token, 3);

    let scored = engine.convert_with_score("はし", Some(&ctx), 96)?;
    assert_eq!(scored.text, "橋");
    assert!((scored.log_probability - scores[2].log_probability).abs() < 0.02);

    let full_ctx = Context {
        before: Some("川に"),
        after: Some("を渡る"),
        profile: Some("開発者"),
        topic: Some("技術"),
        style: Some("です・ます"),
        preference: Some("簡潔"),
    };
    let _ = engine.convert("はし", Some(&full_ctx), 32)?;

    assert_eq!(engine.vocab_size(), 6000);
    assert_eq!(engine.context_size(), 256);
    let tokens = engine.tokenize("\u{ee00}ハシ\u{ee01}", 64)?;
    assert!(!tokens.is_empty());
    assert_eq!(engine.piece(scores[2].next_token as u16)?, b"</s>");
    let logits = engine.evaluate(&tokens)?;
    assert_eq!(logits.len(), 6000);

    let flag = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true));
    let flag_cb = std::sync::Arc::clone(&flag);
    engine.set_abort_callback(move || flag_cb.load(std::sync::atomic::Ordering::Relaxed));
    assert_eq!(
        engine.convert("きょうはいいてんきです", None, 96),
        Err(Error("Cancelled"))
    );
    engine.clear_abort_callback();
    assert_eq!(engine.convert("きょう", None, 96)?, "今日");
    Ok(())
}
