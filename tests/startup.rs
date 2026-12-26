//! Run the built program without a model. Bad server settings must be reported
//! before any model file is read.
use std::{env, fs, process::Command};

#[test]
fn server_settings_are_checked_before_the_tokenizer() {
    let dir = env::temp_dir().join(format!("nosia-nano-startup-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let serve = |port: &str, name: Option<&str>, bind: &str| {
        let mut command = Command::new(env!("CARGO_BIN_EXE_nosia-nano"));
        // Keep the library path, but not the settings of the calling shell.
        for (key, _) in env::vars_os() {
            if key.to_string_lossy().starts_with("NANO_") {
                command.env_remove(key);
            }
        }
        if let Some(name) = name {
            command.env("NANO_SERVED_NAME", name);
        }
        let output = command
            .env("NANO_BIND", bind)
            .arg(&dir)
            .args(["serve", port])
            .output()
            .unwrap();
        assert!(!output.status.success());
        String::from_utf8(output.stderr).unwrap()
    };
    // The tokenizer is missing first, then corrupt.
    for corrupt in [false, true] {
        if corrupt {
            fs::write(dir.join("tekken.json"), "{").unwrap();
        }
        for (port, name, bind, expected) in [
            ("8888", Some("two words"), "127.0.0.1", "NANO_SERVED_NAME"),
            ("8888", Some(""), "127.0.0.1", "NANO_SERVED_NAME"),
            ("8888", None, "nowhere", "NANO_BIND"),
            ("0", None, "127.0.0.1", "serve PORT"),
        ] {
            let error = serve(port, name, bind);
            assert!(error.contains(expected), "{error}");
        }
        // Valid settings get as far as the tokenizer.
        let error = serve("8888", Some("nano"), "127.0.0.1");
        assert!(!error.contains("NANO_"), "{error}");
        assert_eq!(error.contains("tekken.json"), !corrupt, "{error}");
    }
    fs::remove_dir_all(&dir).unwrap();
}
