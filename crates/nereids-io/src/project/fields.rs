use super::{
    IoError, hdf5_err, read_attr, read_bool_attr, read_str_attr, write_attr, write_bool_attr,
    write_str_attr,
};
use hdf5::{Group, H5Type};
use serde::{Serialize, de::DeserializeOwned};
use serde_value::Value;

/// Store each document field at its schema path, omitting absent top-level records.
pub(super) fn write_document(file: &hdf5::File, document: &impl Serialize) -> Result<(), IoError> {
    let Value::Map(records) =
        serde_value::to_value(document).map_err(|e| hdf5_err("project", e))?
    else {
        return Err(hdf5_err("project", "expected named records"));
    };
    for (path, value) in records {
        let Value::String(path) = path else {
            return Err(hdf5_err("project", "expected a record name"));
        };
        if !matches!(value, Value::Option(None)) {
            write_value(file, &path, &value)?;
        }
    }
    Ok(())
}

pub(super) fn read<T: DeserializeOwned>(parent: &Group, name: &str) -> Result<T, IoError> {
    read_value(parent, name)?
        .deserialize_into()
        .map_err(|e| hdf5_err(name, e))
}

pub(super) fn strings(g: &Group, name: &str) -> Result<Vec<String>, IoError> {
    Ok(data::<super::VarLenUnicode>(g, name)?
        .iter()
        .map(|s| s.as_str().into())
        .collect())
}

pub(super) fn write_strings<'a>(
    g: &Group,
    name: &str,
    items: impl Iterator<Item = &'a String>,
    context: &str,
) -> Result<(), IoError> {
    let strings: Vec<super::VarLenUnicode> = items
        .map(|s| s.parse().map_err(|e| hdf5_err(context, e)))
        .collect::<Result<_, _>>()?;
    values(g, name, &strings)
}

fn unsigned(v: &Value) -> Option<u64> {
    match v {
        Value::U8(v) => Some((*v).into()),
        Value::U16(v) => Some((*v).into()),
        Value::U32(v) => Some((*v).into()),
        Value::U64(v) => Some(*v),
        _ => None,
    }
}

pub(super) fn values<T: H5Type>(g: &Group, name: &str, data: &[T]) -> Result<(), IoError> {
    g.new_dataset_builder()
        .with_data(data)
        .create(name)
        .map_err(|e| hdf5_err(&format!("{}/{name}", g.name()), e))?;
    Ok(())
}

pub(super) fn data<T: H5Type>(g: &Group, name: &str) -> Result<Vec<T>, IoError> {
    let ds = g.dataset(name).map_err(|e| hdf5_err(name, e))?;
    ds.read_raw().map_err(|e| match name {
        "values" | "present" => hdf5_err(name, e),
        _ => hdf5_err(&ds.name(), e),
    })
}

fn write_seq(g: &Group, seq: &[Value]) -> Result<&'static str, IoError> {
    if let Some(data) = seq
        .iter()
        .map(|v| match v {
            Value::F64(n) => Some(*n),
            _ => None,
        })
        .collect::<Option<Vec<_>>>()
    {
        values(g, "values", &data)?;
        Ok("floats")
    } else if let Some(data) = seq.iter().map(unsigned).collect::<Option<Vec<_>>>() {
        values(g, "values", &data)?;
        Ok("uints")
    } else if seq.iter().all(|v| matches!(v, Value::Bool(_))) {
        values(
            g,
            "values",
            &seq.iter()
                .map(|v| u8::from(*v == Value::Bool(true)))
                .collect::<Vec<_>>(),
        )?;
        Ok("bits")
    } else if seq.iter().all(|v| {
        matches!(v, Value::Option(None))
            || matches!(v,Value::Option(Some(x)) if matches!(**x,Value::F64(_)))
    }) {
        let (data, present): (Vec<_>, Vec<_>) = seq
            .iter()
            .map(|v| match v {
                Value::Option(Some(x)) if let Value::F64(n) = **x => (n, 1u8),
                _ => (0., 0u8),
            })
            .unzip();
        values(g, "values", &data)?;
        values(g, "present", &present)?;
        Ok("optional_floats")
    } else {
        for (i, v) in seq.iter().enumerate() {
            write_value(g, &i.to_string(), v)?;
        }
        Ok("array")
    }
}

fn write_value(parent: &Group, name: &str, v: &Value) -> Result<(), IoError> {
    if let Value::Option(Some(inner)) | Value::Newtype(inner) = v {
        return write_value(parent, name, inner);
    }
    let g = parent.create_group(name).map_err(|e| hdf5_err(name, e))?;
    let kind = match v {
        Value::Map(fields) => {
            for (key, v) in fields {
                let Value::String(key) = key else {
                    return Err(hdf5_err(name, "expected a named field"));
                };
                write_value(&g, key, v)?;
            }
            "object"
        }
        Value::Seq(seq) => write_seq(&g, seq)?,
        Value::Unit | Value::Option(None) => "null",
        Value::Bool(b) => {
            write_bool_attr(&g, "value", *b)?;
            "bool"
        }
        Value::String(s) => {
            write_str_attr(&g, "value", s)?;
            "string"
        }
        Value::F64(n) => {
            write_attr::<f64>(&g, "value", *n)?;
            "number"
        }
        v if let Some(n) = unsigned(v) => {
            write_attr::<u64>(&g, "value", n)?;
            "uint"
        }
        _ => return Err(hdf5_err(name, "unsupported project field type")),
    };
    write_str_attr(&g, "kind", kind)
}

fn read_value(parent: &Group, name: &str) -> Result<Value, IoError> {
    let g = parent.group(name).map_err(|e| hdf5_err(name, e))?;
    Ok(match read_str_attr(&g, "kind")?.as_str() {
        "object" => Value::Map(
            g.member_names()
                .map_err(|e| hdf5_err(name, e))?
                .into_iter()
                .map(|field| {
                    let value = read_value(&g, &field)?;
                    Ok((Value::String(field), value))
                })
                .collect::<Result<_, IoError>>()?,
        ),
        "array" => Value::Seq(
            (0..g.len())
                .map(|i| read_value(&g, &i.to_string()))
                .collect::<Result<_, _>>()?,
        ),
        "floats" => Value::Seq(data(&g, "values")?.into_iter().map(Value::F64).collect()),
        "uints" => Value::Seq(data(&g, "values")?.into_iter().map(Value::U64).collect()),
        "bits" => Value::Seq(
            data::<u8>(&g, "values")?
                .into_iter()
                .map(|v| Value::Bool(v != 0))
                .collect(),
        ),
        "optional_floats" => {
            let nums = data::<f64>(&g, "values")?;
            let presence = data::<u8>(&g, "present")?;
            if nums.len() != presence.len() || presence.iter().any(|&flag| flag > 1) {
                return Err(hdf5_err(name, "invalid presence flags"));
            }
            Value::Seq(
                nums.into_iter()
                    .zip(presence)
                    .map(|(n, p)| Value::Option((p == 1).then(|| Box::new(Value::F64(n)))))
                    .collect(),
            )
        }
        "null" => Value::Option(None),
        "bool" => Value::Bool(read_bool_attr(&g, "value")?),
        "string" => Value::String(read_str_attr(&g, "value")?),
        "uint" => Value::U64(read_attr::<u64>(&g, "value")?),
        "number" => Value::F64(read_attr::<f64>(&g, "value")?),
        _ => return Err(hdf5_err(name, "unknown project field type")),
    })
}
