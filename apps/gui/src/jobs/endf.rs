use super::{Fetch, start};
use crate::state::{AppState, EndfFetchResult, EndfStatus, FetchTarget, GuidedStep};
use std::sync::{Arc, mpsc};

pub(crate) fn receive(s: &mut AppState, f: EndfFetchResult) {
    let (entries, groups) = match f.target {
        FetchTarget::Configure => (&mut s.isotope_entries, &mut s.isotope_groups),
        FetchTarget::ForwardModel => (&mut s.fm_isotope_entries, &mut s.fm_groups),
        FetchTarget::DetectMatrix | FetchTarget::DetectTrace => {
            (&mut s.detect_matrix_entries, &mut s.detect_groups)
        }
    };
    let status = if f.result.is_ok() {
        EndfStatus::Loaded
    } else {
        EndfStatus::Failed
    };
    if f.target == FetchTarget::DetectTrace {
        for t in &mut s.detect_trace_entries {
            if (t.z, t.a) == (f.z, f.a) {
                t.endf_status = status;
                t.resonance_data = f.result.clone().ok().map(Arc::new);
            }
        }
    } else {
        crate::guided::tool_groups::receive(groups, &f);
        for e in entries {
            if (e.z, e.a) == (f.z, f.a) {
                e.endf_status = status;
                e.resonance_data = f.result.clone().ok().map(Arc::new);
            }
        }
    }
    if f.result.is_ok() {
        match f.target {
            FetchTarget::Configure => {}
            FetchTarget::ForwardModel => s.fm_stale = true,
            FetchTarget::DetectMatrix | FetchTarget::DetectTrace => s.detect_stale = true,
        }
        s.notices.info(format!("Loaded {}", f.symbol));
    }
}

pub(crate) fn fetch(
    s: &mut AppState,
    work: Vec<crate::widgets::design::EndfWorkItem>,
    mut missing: Vec<String>,
) {
    let target = s.guided_step;
    let (entries, groups) = match target {
        GuidedStep::ForwardModel => (&s.fm_isotope_entries, &s.fm_groups),
        GuidedStep::Detectability => (&s.detect_matrix_entries, &s.detect_groups),
        _ => (&s.isotope_entries, &s.isotope_groups),
    };
    let loaded = entries
        .iter()
        .any(|e| e.enabled && e.endf_status == EndfStatus::Loaded)
        || groups
            .iter()
            .any(|g| g.enabled && g.overall_status() == EndfStatus::Loaded);
    missing.sort();
    missing.dedup();
    let unavailable = missing
        .iter()
        .map(|symbol| {
            nereids_core::types::Isotope::parse(symbol).map_or_else(
                || format!("Invalid isotope {symbol}."),
                |iso| nereids_io::endf::unavailable(&iso, s.endf_library).to_string(),
            )
        })
        .collect::<Vec<_>>()
        .join(" ");
    if work.is_empty() {
        if !missing.is_empty() {
            s.notices.unavailable(&unavailable, loaded, None);
        }
        return;
    }
    start(s, Fetch, move |w| {
        let (tx, rx) = mpsc::channel();
        let warnings = crate::widgets::design::endf_fetch_worker(work, w.progress.clone(), tx);
        let mut detail = vec![];
        let mut partial = loaded;
        for f in rx {
            match &f.result {
                Err(error) => {
                    missing.push(f.symbol.clone());
                    detail.push(error.clone());
                }
                Ok(_) => partial = true,
            }
            receive(w, f);
        }
        w.notices.endf_warnings(&warnings);
        if !missing.is_empty() {
            if detail.is_empty() {
                w.notices.unavailable(&unavailable, partial, None);
            } else {
                if !unavailable.is_empty() {
                    detail.insert(0, unavailable);
                }
                w.notices
                    .unavailable(&missing.join(", "), partial, Some(detail.join("\n")));
            }
        }
    });
}
