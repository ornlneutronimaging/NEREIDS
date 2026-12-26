use std::collections::BTreeMap;

type Fields<'a> = BTreeMap<&'a str, &'a str>;

fn scalar(raw: &str) -> Option<&str> {
    let text = raw.trim();
    let first = text.chars().next()?;
    if matches!(first, '"' | '\'') {
        let (quoted, suffix) = text[1..].split_once(first)?;
        return (!quoted.is_empty()
            && !quoted.contains('\\')
            && (suffix.is_empty() || suffix.trim_start().starts_with('#')))
        .then_some(quoted);
    }
    let value = text
        .split_once(" #")
        .map_or(text, |(value, _)| value.trim_end());
    (!value.contains(": ") && !value.starts_with(['[', '{', '|', '>', '!', '&', '*', '#']))
        .then_some(value)
}

// The software citation uses top-level scalars and block lists of flat records.
pub(crate) fn format(cff: &str) -> Option<String> {
    let mut root = Fields::new();
    let mut authors = Vec::new();
    let mut identifiers = Vec::new();
    let mut section = "";
    for line in cff.lines() {
        let trimmed = line.trim_start();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let item = trimmed.strip_prefix("- ");
        let (key, raw) = item.unwrap_or(trimmed).split_once(':')?;
        if line == trimmed && item.is_none() {
            section = key;
            // Unknown keys could hide a misspelled release date.
            match key {
                "authors" | "identifiers"
                    if raw.trim().is_empty() || raw.trim().starts_with('#') => {}
                "cff-version" | "title" | "message" | "type" | "license" | "version"
                | "date-released" | "doi" | "concept-doi" | "url" | "repository-code" => {
                    if root.insert(key, scalar(raw)?).is_some() {
                        return None;
                    }
                }
                _ => return None,
            }
            continue;
        }
        let list = match (section, key) {
            ("authors", "name" | "given-names" | "family-names" | "orcid" | "affiliation") => {
                &mut authors
            }
            ("identifiers", "type" | "description" | "value") => &mut identifiers,
            _ => return None,
        };
        if item.is_some() {
            list.push(Fields::new());
        }
        if list.last_mut()?.insert(key, scalar(raw)?).is_some() {
            return None;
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
    let year = if let Some(date) = root.get("date-released") {
        let format = time::macros::format_description!("[year]-[month]-[day]");
        if date.len() != 10 || time::Date::parse(date, format).ok()?.year() <= 0 {
            return None;
        }
        &date[..4]
    } else {
        "unreleased"
    };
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
    if !doi.starts_with("10.") || !doi.contains('/') || doi.contains(char::is_whitespace) {
        return None;
    }
    let mut citation = format!("{names} ({year}). {title}. https://doi.org/{doi}");
    if concept.is_some()
        && let Some(version) = root.get("version")
    {
        citation.push_str(&format!(" (version {version})"));
    }
    Some(citation)
}
