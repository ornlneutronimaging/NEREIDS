mod citation;

use std::path::Path;

fn asset(name: &str) -> String {
    let root = format!("../../{name}");
    let path = if Path::new(env!("CARGO_MANIFEST_DIR")).ends_with("apps/gui")
        && Path::new(&root).is_file()
    {
        root
    } else {
        name.to_owned()
    };
    println!("cargo:rerun-if-changed={path}");
    path
}

fn main() {
    // The wheel container sees the checkout but may lack the runner's environment.
    println!("cargo:rerun-if-changed=build-id");
    let file = std::fs::read_to_string("build-id").ok();
    let build = file
        .as_deref()
        .map(str::trim)
        .or_else(|| option_env!("GITHUB_REF").and_then(|r| r.strip_prefix("refs/tags/")))
        .or(option_env!("GITHUB_SHA"))
        .map_or_else(|| "local build".to_owned(), |id| format!("Build {id}"));
    println!("cargo:rustc-env=NEREIDS_BUILD={build}");
    let path = asset("CITATION.cff");
    let citation = match std::fs::read_to_string(&path) {
        Ok(text) => citation::format(&text)
            .unwrap_or_else(|| panic!("Invalid or unsupported citation in {path}")),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => String::new(),
        Err(error) => panic!("Cannot read {path}: {error}"),
    };
    println!("cargo:rustc-env=NEREIDS_CITATION={citation}");
    println!("cargo:rustc-env=NEREIDS_LOGO={}", asset("nereids-logo.svg"));
}
