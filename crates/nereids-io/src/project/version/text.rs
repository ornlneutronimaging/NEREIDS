use hdf5::{
    Container, Result,
    types::{
        FixedAscii, FixedUnicode, IntSize, TypeDescriptor as Type, VarLenAscii, VarLenUnicode,
    },
};
use serde_json::Value;

fn strings(c: &Container) -> Result<Vec<String>> {
    fn read<T: hdf5::H5Type + ToString>(c: &Container) -> Result<Vec<String>> {
        Ok(c.read_raw::<T>()?.iter().map(ToString::to_string).collect())
    }
    match c.dtype()?.to_descriptor()? {
        Type::VarLenUnicode => read::<VarLenUnicode>(c),
        Type::VarLenAscii => read::<VarLenAscii>(c),
        Type::FixedAscii(n) if n <= 4096 => read::<FixedAscii<4096>>(c),
        Type::FixedUnicode(n) if n <= 4096 => read::<FixedUnicode<4096>>(c),
        Type::FixedAscii(_) | Type::FixedUnicode(_) => {
            Err("Cannot compare a long fixed string. Save under a new name.".into())
        }
        Type::Unsigned(IntSize::U1) if c.ndim() > 0 => {
            let bytes = c.read_raw::<u8>()?;
            if bytes
                .iter()
                .any(|b| b.is_ascii_control() && !b.is_ascii_whitespace())
            {
                return Ok(Vec::new());
            }
            Ok(String::from_utf8(bytes).into_iter().collect())
        }
        _ => Ok(Vec::new()),
    }
}

pub(super) fn compare(
    path: &str,
    old: &Container,
    new: Option<&Container>,
    editable: bool,
    missing: &mut Vec<String>,
) -> Result<()> {
    let original = strings(old)?;
    if original.is_empty() {
        return Ok(());
    }
    let next = new.map(strings).transpose()?.unwrap_or_default();
    for (i, text) in original.iter().enumerate() {
        let saved = next.get(i);
        if saved == Some(text) {
            continue;
        }
        let key = if original.len() == 1 {
            path.to_owned()
        } else {
            format!("{path}/{i}")
        };
        match serde_json::from_str::<Value>(text) {
            Ok(value @ (Value::Object(_) | Value::Array(_))) => {
                if let Some(other) = saved.and_then(|s| serde_json::from_str(s).ok()) {
                    super::unknown_keys(&key, &value, &other, missing);
                } else {
                    missing.push(key);
                }
            }
            _ if !editable => missing.push(key),
            _ => {}
        }
    }
    Ok(())
}
