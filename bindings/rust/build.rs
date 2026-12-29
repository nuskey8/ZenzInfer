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
    let status = Command::new("zig")
        .args(["build", "static", "-Doptimize=ReleaseFast", "--cache-dir"])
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
