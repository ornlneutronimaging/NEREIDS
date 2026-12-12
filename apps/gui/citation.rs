use std::collections::BTreeMap;

type Fields<'a> = BTreeMap<&'a str, &'a str>;

// Only top-level scalars and the authors and identifiers lists belong to the software citation.
pub(crate) fn format(cff: &str) -> Option<String> {
    let mut root = Fields::new();
    let mut authors = Vec::new();
    let mut identifiers = Vec::new();
    let mut section = "";
    for line in cff.lines() {
        let trimmed = line.trim_start();
        if trimmed.starts_with('#') {
            continue;
        }
        let item = trimmed.strip_prefix("- ");
        let Some((key, value)) = item.unwrap_or(trimmed).split_once(':') else {
            continue;
        };
        let value = value.trim().trim_matches(['"', '\'']);
        if line == trimmed && item.is_none() {
            section = key;
            if !value.is_empty() {
                root.insert(key, value);
            }
            continue;
        }
        let list = match section {
            "authors" => &mut authors,
            "identifiers" => &mut identifiers,
            _ => continue,
        };
        if item.is_some() {
            list.push(Fields::new());
        }
        if let Some(fields) = list.last_mut() {
            fields.insert(key, value);
        }
    }

    let names = authors
        .iter()
        .map(|author| {
            if let Some(name) = author.get("name") {
                return Some(name.to_string());
            }
            Some(format!(
                "{} {}",
                author.get("given-names")?,
                author.get("family-names")?
            ))
        })
        .collect::<Option<Vec<_>>>()?
        .join(", ");
    if names.is_empty() {
        return None;
    }
    let year = root.get("date-released")?.get(..4)?;
    let title = root.get("title")?;
    let mut primary = root.get("doi").copied();
    let mut concept = root.get("concept-doi").copied();
    for id in identifiers {
        if !id
            .get("type")
            .is_some_and(|t| t.eq_ignore_ascii_case("doi"))
        {
            continue;
        }
        let Some(&value) = id.get("value") else {
            continue;
        };
        let description = id
            .get("description")
            .copied()
            .unwrap_or_default()
            .to_lowercase();
        if description.contains("concept")
            || description.contains("all versions")
            || description.contains("all releases")
        {
            concept = Some(value);
        } else {
            if (description.contains("version") || description.contains("release"))
                && let Some(&top) = root.get("doi")
                && top != value
            {
                concept.get_or_insert(top);
            }
            primary.get_or_insert(value);
        }
    }
    let doi = concept.or(primary)?.trim_start_matches("https://doi.org/");
    let mut citation = format!("{names} ({year}). {title}. https://doi.org/{doi}");
    if concept.is_some()
        && let Some(version) = root.get("version")
    {
        citation.push_str(&format!(" (version {version})"));
    }
    Some(citation)
}
