use super::*;

pub fn check_version(version: &str) -> Result<(), IoError> {
    if current_layout(version) || matches!(version, "1.0" | "2.0") {
        return Ok(());
    }
    let parse = |v: &str| {
        v.split_once('.')
            .and_then(|(a, b)| Some((a.parse::<u32>().ok()?, b.parse::<u32>().ok()?)))
    };
    let Some(found) = parse(version) else {
        return Err(hdf5_err("invalid schema version", version));
    };
    if parse(PROJECT_SCHEMA_VERSION).is_some_and(|latest| found > latest) {
        return Err(IoError::Schema(format!(
            "A newer NEREIDS wrote schema {version}. This build supports up to {PROJECT_SCHEMA_VERSION}. Open it with the NEREIDS version that wrote it or a later one."
        )));
    }
    Err(IoError::Schema(format!(
        "Unsupported schema {version}. Open it with the NEREIDS version that wrote it."
    )))
}

pub fn check_replacement(path: &Path, replacement: &Path) -> Result<(), IoError> {
    let error = |e| hdf5_err("check destination", e);
    match path.metadata() {
        Ok(meta) if meta.len() == 0 => return Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(hdf5_err("check destination", e)),
        _ => {}
    }
    let old = hdf5::File::open(path).map_err(error)?;
    read_meta(&old)?;
    let new = hdf5::File::open(replacement).map_err(error)?;
    let mut missing = Vec::new();
    removed(&old, &new, &mut missing).map_err(error)?;
    let omitted = |root: &str| missing.iter().any(|key| key.starts_with(root));
    let (config, results) = (omitted("/config/"), omitted("/results/"));
    if config || results {
        let snap = read_header(&old, FitSettings::empty, false).map_err(|e| {
            IoError::Schema(format!(
                "Cannot check keys {}. Save a separate project. {e}",
                missing.join(", ")
            ))
        })?;
        let scratch =
            tempfile::NamedTempFile::new_in(replacement.parent().unwrap_or(Path::new(".")))
                .map_err(|e| hdf5_err("check settings", e))?;
        let canonical = hdf5::File::create(scratch.path()).map_err(error)?;
        if config {
            write_config(&canonical, &snap)?;
            canonical.create_group("data").map_err(error)?;
            settings::write_analysis(&canonical, &snap)?;
            if !canonical.link_exists("config/unconfirmed_inputs") {
                fields::write(
                    &canonical,
                    "config/unconfirmed_inputs",
                    &settings::UnconfirmedInputs::default(),
                )?;
            }
        }
        if results {
            canonical.create_group("results").map_err(error)?;
            reports::save(&canonical, &reports::load(&old, &mut None))?;
        }
        for name in ["config", "results"]
            .into_iter()
            .filter(|k| canonical.link_exists(k))
        {
            let root = format!("/{name}/");
            let mut unknown = Vec::new();
            removed(
                &old.group(name).map_err(error)?,
                &canonical.group(name).map_err(error)?,
                &mut unknown,
            )
            .map_err(error)?;
            missing
                .retain(|key| !key.starts_with(&root) || unknown.iter().any(|u| overlaps(key, u)));
        }
    }
    if !missing.is_empty() {
        return Err(IoError::Schema(format!(
            "Saving would discard keys {}. Save as a new project to keep the original.",
            missing.join(", ")
        )));
    }
    Ok(())
}

fn overlaps(a: &str, b: &str) -> bool {
    a.strip_prefix(b)
        .or_else(|| b.strip_prefix(a))
        .is_some_and(|rest| rest.is_empty() || rest.starts_with(['/', '@']))
}

fn removed(old: &hdf5::Group, new: &hdf5::Group, missing: &mut Vec<String>) -> hdf5::Result<()> {
    attributes(old, new, missing)?;
    for key in old.member_names()? {
        if !new.link_exists(&key) || old.loc_type_by_name(&key)? != new.loc_type_by_name(&key)? {
            missing.push(format!("{}/{}", old.name().trim_end_matches('/'), key));
        } else if new.loc_type_by_name(&key)? == hdf5::LocationType::Group {
            removed(&old.group(&key)?, &new.group(&key)?, missing)?;
        } else {
            attributes(&*old.dataset(&key)?, &*new.dataset(&key)?, missing)?;
        }
    }
    Ok(())
}

fn attributes(
    old: &hdf5::Location,
    new: &hdf5::Location,
    missing: &mut Vec<String>,
) -> hdf5::Result<()> {
    let keys = new.attr_names()?;
    for key in old.attr_names()? {
        if !keys.contains(&key) {
            missing.push(format!("{}@{key}", old.name()));
        }
    }
    Ok(())
}
