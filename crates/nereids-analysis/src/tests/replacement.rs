use hdf5::{Container, File, Group, Location, types::VarLenUnicode};
use nereids_io::project::{check_replacement, save_project};
use serde_json::Value;

#[derive(Debug)]
struct Record {
    path: String,
    attr: Option<String>,
    index: usize,
    json: Value,
}

fn collect(c: &Container, path: &str, attr: Option<String>, records: &mut Vec<Record>) {
    let strings = if c.dtype().unwrap().is::<VarLenUnicode>() {
        c.read_raw::<VarLenUnicode>()
            .unwrap()
            .into_iter()
            .map(|s| s.to_string())
            .collect()
    } else if c.ndim() == 1 && c.dtype().unwrap().is::<u8>() {
        String::from_utf8(c.read_raw().unwrap())
            .into_iter()
            .collect::<Vec<_>>()
    } else {
        return;
    };
    for (index, text) in strings.iter().enumerate() {
        if let Ok(json @ (Value::Object(_) | Value::Array(_))) = serde_json::from_str(text) {
            records.push(Record {
                path: path.into(),
                attr: attr.clone(),
                index,
                json,
            });
        }
    }
}

fn attrs(loc: &Location, records: &mut Vec<Record>) {
    for key in loc.attr_names().unwrap() {
        collect(&loc.attr(&key).unwrap(), &loc.name(), Some(key), records);
    }
}

fn walk(group: &Group, records: &mut Vec<Record>) {
    attrs(group, records);
    for child in group.groups().unwrap() {
        walk(&child, records);
    }
    for d in group.datasets().unwrap() {
        attrs(&d, records);
        collect(&d, &d.name(), None, records);
    }
}

fn inject(file: &File, rec: &Record) {
    let mut value = rec.json.clone();
    let addition = serde_json::json!({"nested":[{"extension":1}]});
    if let Some(pixel) = value.get_mut("0").filter(|v| v.is_object()) {
        pixel["foreign"] = addition;
    } else if let Some(array) = value.as_array_mut() {
        if let Some(object) = array.iter_mut().find(|v| v.is_object()) {
            object["foreign"] = addition;
        } else {
            array.push(addition);
        }
    } else {
        value["foreign"] = addition;
    }
    let replace = |c: &Container| {
        let mut items = c.read_raw::<VarLenUnicode>().unwrap();
        items[rec.index] = value.to_string().parse().unwrap();
        c.write_raw(&items).unwrap();
    };
    if let Some(key) = &rec.attr {
        let loc = file
            .group(&rec.path)
            .map(|g| g.attr(key))
            .or_else(|_| file.dataset(&rec.path).map(|d| d.attr(key)))
            .unwrap()
            .unwrap();
        replace(&loc);
    } else {
        let d = file.dataset(&rec.path).unwrap();
        if d.dtype().unwrap().is::<u8>() {
            file.unlink(&rec.path).unwrap();
            file.new_dataset_builder()
                .with_data(value.to_string().as_bytes())
                .create(rec.path.as_str())
                .unwrap();
        } else {
            replace(&d);
        }
    }
}

#[test]
#[ignore = "slow: rewrite every JSON record of a fitted project separately"]
fn saved_json_fields() {
    super::embedded_project(|path| {
        let mut records = Vec::new();
        walk(&File::open(path).unwrap(), &mut records);
        assert!(
            records
                .iter()
                .any(|r| r.path.ends_with("/pixel_checks") && r.json["0"].is_object())
        );
        assert!(records.iter().any(|r| r.attr.is_some()));
        let old = path.with_extension("old.h5");
        let next = path.with_extension("next.h5");
        let snap = super::load_project(path).unwrap();
        save_project(&next, &snap).unwrap();
        check_replacement(path, &next).unwrap();
        records.sort_by_key(|r| !r.path.ends_with("/pixel_checks"));
        for record in records {
            std::fs::copy(path, &old).unwrap();
            inject(&File::open_rw(&old).unwrap(), &record);
            let original = std::fs::read(&old).unwrap();
            let err = save_project(&old, &snap).expect_err(&record.path);
            assert!(err.summary().contains("new name"), "{record:?} {err}");
            assert!(std::fs::read(&old).unwrap() == original, "{}", record.path);
            eprintln!(
                "Protected {} {:?} [{}]",
                record.path, record.attr, record.index
            );
        }
    });
}
