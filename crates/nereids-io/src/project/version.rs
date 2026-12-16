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

pub fn check_replacement(path: &Path) -> Result<(), IoError> {
    let error = |e| hdf5_err("check destination", e);
    match path.metadata() {
        Ok(meta) if meta.len() == 0 => return Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(hdf5_err("check destination", e)),
        _ => {}
    }
    let old = hdf5::File::open(path).map_err(error)?;
    read_meta(&old)?;
    Ok(())
}
