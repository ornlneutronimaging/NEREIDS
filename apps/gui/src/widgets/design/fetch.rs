use super::*;

/// Work item for the ENDF fetch worker.
///
/// `target` identifies which list the result should be routed to:
/// Configure, ForwardModel, DetectMatrix, or DetectTrace.
pub(crate) struct EndfWorkItem {
    pub(crate) z: u32,
    pub(crate) a: u32,
    pub(crate) target: FetchTarget,
    pub(crate) isotope: Isotope,
    pub(crate) symbol: String,
    pub(crate) library: EndfLibrary,
}

/// Fetch requested isotope data and send each result to the caller.
pub(crate) fn endf_fetch_worker(
    work: Vec<EndfWorkItem>,
    progress: crate::jobs::Progress,
    tx: mpsc::Sender<EndfFetchResult>,
) -> Vec<String> {
    let retriever = nereids_io::endf::EndfRetriever::new();
    let mut warnings = Vec::new();
    for (idx, item) in work.iter().enumerate() {
        progress.update(idx, work.len());
        if progress.stopped() {
            break;
        }
        let mut messages = Vec::new();
        let result = match retriever
            .load_with_warnings(&item.isotope, item.library, None, |w| messages.push(w))
        {
            Ok(data) => {
                warnings.extend(messages);
                Ok(data)
            }
            Err(e) => {
                let blocked = e.is_remote_access_blocked();
                let msg = format!("Fetch error for {}: {e}", item.symbol);
                if blocked {
                    let _ = tx.send(EndfFetchResult {
                        z: item.z,
                        a: item.a,
                        target: item.target,
                        symbol: item.symbol.clone(),
                        result: Err(msg.clone()),
                    });
                    for skipped in &work[idx + 1..] {
                        if progress.stopped() {
                            break;
                        }
                        let _ = tx.send(EndfFetchResult {
                            z: skipped.z,
                            a: skipped.a,
                            target: skipped.target,
                            symbol: skipped.symbol.clone(),
                            result: Err(format!(
                                "Skipped {} because the upstream ENDF server blocked this batch; retry later.",
                                skipped.symbol
                            )),
                        });
                    }
                    break;
                }
                Err(msg)
            }
        };
        if progress.stopped() {
            break;
        }
        let _ = tx.send(EndfFetchResult {
            z: item.z,
            a: item.a,
            target: item.target,
            symbol: item.symbol.clone(),
            result,
        });
    }
    warnings
}
