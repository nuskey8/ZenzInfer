use std::{env, path::PathBuf, process::Command};

fn main() {
    println!("cargo::rerun-if-env-changed=DOCS_RS");
    if env::var_os("DOCS_RS").is_some() {
        return;
    }
    for path in ["build.zig", "build.zig.zon", "src", "include/zenzinfer.h"] {
        println!("cargo::rerun-if-changed={path}");
    }
    assert_eq!(
        env::var_os("HOST"),
        env::var_os("TARGET"),
        "native builds only"
    );
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let mut cmd = Command::new("zig");
    cmd.args(["build", "static", "-Doptimize=ReleaseFast"]);
    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows")
        && env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc")
    {
        let arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap();
        cmd.arg(format!("-Dtarget={arch}-windows-msvc"));
    }
    let status = cmd
        .arg("--cache-dir")
        .arg(out.join("zig-cache"))
        .arg("-p")
        .arg(&out)
        .status()
        .expect("Zig is required to build ZenzInfer");
    assert!(status.success(), "zig build static failed");
    println!(
        "cargo::rustc-link-search=native={}",
        out.join("lib").display()
    );
    println!("cargo::rustc-link-lib=static=zenzinfer");
}
