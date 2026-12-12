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
    let citation = std::fs::read_to_string(asset("CITATION.cff"))
        .ok()
        .and_then(|text| citation::format(&text))
        .unwrap_or_default();
    println!("cargo:rustc-env=NEREIDS_CITATION={citation}");
    println!("cargo:rustc-env=NEREIDS_LOGO={}", asset("nereids-logo.svg"));
}
