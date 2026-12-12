fn main() {
    const CFF: &str = include_str!("../../CITATION.cff");
    println!("cargo:rerun-if-changed=../../CITATION.cff");
    let fields = |prefix: &'static str| {
        CFF.lines()
            .filter_map(move |line| line.strip_prefix(prefix))
            .map(|v| v.trim_matches('"'))
    };
    let mut family = fields("    family-names: ");
    let authors = fields("  - given-names: ")
        .map(|first| {
            let last = family.next().expect("family name");
            format!("{first} {last}")
        })
        .collect::<Vec<_>>()
        .join(", ");
    assert!(!authors.is_empty() && family.next().is_none());
    let title = fields("title: ").next().expect("title");
    let year = &fields("date-released: ").next().expect("date")[..4];
    let doi = fields("doi: ").next().expect("DOI");
    println!("cargo:rustc-env=NEREIDS_CITATION={authors} ({year}). {title}. https://doi.org/{doi}");
}
