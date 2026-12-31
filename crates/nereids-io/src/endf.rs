use nereids_core::types::Isotope;
use nereids_endf::{
    parser::{parse_endf, parse_endf_with_warnings},
    resonance::ResonanceData,
};
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

const IAEA_BASE_URL: &str = "https://www-nds.iaea.org/public/download-endf";
const NNDC_ENDF_BASE_URL: &str = "https://www.nndc.bnl.gov/endf-data/ENDF";
const ENDF_USER_AGENT: &str = concat!(
    "NEREIDS/",
    env!("CARGO_PKG_VERSION"),
    " (https://github.com/ornlneutronimaging/NEREIDS)",
);
const IAEA_MIN_REQUEST_INTERVAL: Duration = Duration::from_secs(3);

static LAST_IAEA_REQUEST: OnceLock<Mutex<Option<Instant>>> = OnceLock::new();

/// Evaluated neutron data libraries.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum EndfLibrary {
    /// ENDF/B-VIII.0.
    EndfB8_0,
    /// ENDF/B-VIII.1.
    EndfB8_1,
    /// Joint Evaluated Fission and Fusion File 3.3.
    Jeff3_3,
    /// Japanese Evaluated Nuclear Data Library 5.
    #[default]
    Jendl5,
    /// TALYS-based Evaluated Nuclear Data Library 2023.
    Tendl2023,
    /// Chinese Evaluated Nuclear Data Library 3.2.
    Cendl3_2,
}

impl EndfLibrary {
    pub const ALL: [Self; 6] = [
        Self::EndfB8_1,
        Self::EndfB8_0,
        Self::Jeff3_3,
        Self::Jendl5,
        Self::Tendl2023,
        Self::Cendl3_2,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::EndfB8_0 => "ENDF/B-VIII.0",
            Self::EndfB8_1 => "ENDF/B-VIII.1",
            _ => self.cache_dir_name(),
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "endf8.0" | "endf/b-viii.0" => Some(Self::EndfB8_0),
            "endf8.1" | "endf/b-viii.1" => Some(Self::EndfB8_1),
            "jeff3.3" | "jeff-3.3" => Some(Self::Jeff3_3),
            "jendl5" | "jendl-5" => Some(Self::Jendl5),
            "tendl2023" | "tendl-2023" => Some(Self::Tendl2023),
            "cendl3.2" | "cendl-3.2" => Some(Self::Cendl3_2),
            _ => None,
        }
    }

    fn url_path(&self) -> &'static str {
        match self {
            Self::EndfB8_0 => "ENDF-B-VIII.0/n",
            Self::EndfB8_1 => "ENDF-B-VIII.1/n",
            Self::Jeff3_3 => "JEFF-3.3/n",
            Self::Jendl5 => "JENDL-5/n",
            Self::Tendl2023 => "TENDL-2023/n",
            Self::Cendl3_2 => "CENDL-3.2/n",
        }
    }

    fn cache_dir_name(&self) -> &'static str {
        match self {
            Self::EndfB8_0 => "ENDF-B-VIII.0",
            Self::EndfB8_1 => "ENDF-B-VIII.1",
            Self::Jeff3_3 => "JEFF-3.3",
            Self::Jendl5 => "JENDL-5",
            Self::Tendl2023 => "TENDL-2023",
            Self::Cendl3_2 => "CENDL-3.2",
        }
    }

    fn zip_filename(&self, isotope: &Isotope, mat: u32) -> String {
        let sym = isotope.element_symbol().unwrap_or("X");
        let z = isotope.z();
        let a = isotope.a();
        match self {
            Self::EndfB8_0 | Self::Jeff3_3 => {
                format!("n_{mat:04}_{z}-{sym}-{a}.zip")
            }
            Self::EndfB8_1 | Self::Jendl5 | Self::Tendl2023 | Self::Cendl3_2 => {
                if z == 0 && a == 1 && *self == Self::EndfB8_1 {
                    return format!("n_NDS148,1_{mat:04}.zip");
                }
                let zip_sym = if z == 0 && a == 1 { "nn" } else { sym };
                format!("n_{z:03}-{zip_sym}-{a}_{mat:04}.zip")
            }
        }
    }
}

fn default_cache_dir(library: EndfLibrary) -> PathBuf {
    default_cache_root().join(library.cache_dir_name())
}

/// Return the cache path for the isotope and library.
pub fn default_cache_file_path(isotope: &Isotope, library: EndfLibrary) -> PathBuf {
    let sym = isotope.element_symbol().unwrap_or("X");
    default_cache_dir(library).join(format!("{}-{}.endf", sym, isotope.a()))
}

fn default_cache_root() -> PathBuf {
    dirs::cache_dir()
        .unwrap_or_else(|| PathBuf::from(".cache"))
        .join("nereids")
        .join("endf")
}

/// Retrieve ENDF text through the system cache.
pub struct EndfRetriever {
    cache_root: PathBuf,
}

impl EndfRetriever {
    /// Use the platform cache directory for ENDF data.
    pub fn new() -> Self {
        Self {
            cache_root: default_cache_root(),
        }
    }

    fn cache_dir(&self, library: EndfLibrary) -> PathBuf {
        self.cache_root.join(library.cache_dir_name())
    }

    fn cache_file_path(&self, isotope: &Isotope, library: EndfLibrary) -> PathBuf {
        let sym = isotope.element_symbol().unwrap_or("X");
        let filename = format!("{}-{}.endf", sym, isotope.a());
        self.cache_dir(library).join(filename)
    }

    /// Read ENDF text from the cache or download it from the selected library.
    ///
    /// # Arguments
    /// * `isotope` — Ground-state isotope.
    /// * `library` — Evaluated data library.
    pub fn get(
        &self,
        isotope: &Isotope,
        library: EndfLibrary,
    ) -> Result<String, EndfRetrievalError> {
        self.with_text(isotope, library, None, |text| {
            parse_for_isotope(text, isotope)?;
            Ok(text.to_owned())
        })
    }

    fn with_text<T>(
        &self,
        isotope: &Isotope,
        library: EndfLibrary,
        mat: Option<u32>,
        read: impl FnOnce(&str) -> Result<T, EndfRetrievalError>,
    ) -> Result<T, EndfRetrievalError> {
        let listed = mat_number(isotope, library).ok_or_else(|| unavailable(isotope, library))?;
        let path = self.cache_file_path(isotope, library);
        match fs::read_to_string(&path) {
            Ok(text) => read(&text).map_err(|source| EndfRetrievalError::InvalidCache {
                path: path.clone(),
                source: Box::new(source),
            }),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                let mat = mat.unwrap_or(listed);
                let text = self.download_endf(isotope, library, mat)?;
                let result = read(&text)?;
                self.write_cache(isotope, library, &text)?;
                Ok(result)
            }
            Err(err) => Err(io_at(&path, err)),
        }
    }

    fn download_endf(
        &self,
        isotope: &Isotope,
        library: EndfLibrary,
        mat: u32,
    ) -> Result<String, EndfRetrievalError> {
        if let Some(url) = nndc_endf_url(isotope, library) {
            match self.fetch_text(&url, false) {
                Err(e) if !e.is_remote_access_blocked() => {}
                result => return result,
            }
        }
        let zip_filename = library.zip_filename(isotope, mat);
        let url = format!("{IAEA_BASE_URL}/{}/{}", library.url_path(), zip_filename);
        let bytes = self
            .fetch_bytes(&url, true)
            .map_err(|err| err.into_retrieval_error(isotope, library))
            .or_else(|err| {
                if library != EndfLibrary::Jendl5 || !err.is_remote_access_blocked() {
                    return Err(err);
                }
                // Keep the refusal so a failed mirror stops the remaining batch.
                self.fetch_bytes(&jendl_mirror_url(isotope, mat), false)
                    .map_err(|_| err)
            })?;
        extract_endf_from_zip(&bytes)
    }

    fn fetch_bytes(&self, url: &str, pace_iaea: bool) -> Result<Vec<u8>, DownloadError> {
        if pace_iaea {
            wait_for_iaea_slot();
        }
        static HTTP: OnceLock<Result<reqwest::blocking::Client, String>> = OnceLock::new();
        let client = HTTP
            .get_or_init(build_http_client)
            .as_ref()
            .map_err(|message| DownloadError::Transport {
                url: url.to_owned(),
                message: message.clone(),
            })?;
        let response = client
            .get(url)
            .send()
            .map_err(|e| DownloadError::Transport {
                url: url.to_string(),
                message: format_error_chain(&e),
            })?;

        let status = response.status();
        let cloudflare_challenge = has_cloudflare_challenge(&response);
        if cloudflare_challenge || !status.is_success() {
            return Err(DownloadError::Http {
                url: url.to_string(),
                status,
                cloudflare_challenge,
            });
        }

        response
            .bytes()
            .map(|bytes| bytes.to_vec())
            .map_err(|e| DownloadError::Transport {
                url: url.to_string(),
                message: format!("Failed to read response body: {}", format_error_chain(&e)),
            })
    }

    fn fetch_text(&self, url: &str, pace_iaea: bool) -> Result<String, EndfRetrievalError> {
        let bytes = self
            .fetch_bytes(url, pace_iaea)
            .map_err(|err| err.into_retrieval_error_for_url())?;
        String::from_utf8(bytes)
            .map_err(|e| EndfRetrievalError::Parse(format!("Invalid UTF-8 ENDF response: {e}")))
    }

    /// Read an ENDF text file or ZIP archive and return its evaluation and decoded text.
    pub fn read_local(source: &Path) -> Result<(ResonanceData, String), EndfRetrievalError> {
        Self::read_local_with_warnings(source, |message| eprintln!("Warning: {message}"))
    }

    /// Read a local evaluation and report omitted reaction sections.
    pub fn read_local_with_warnings(
        source: &Path,
        warn: impl FnMut(String),
    ) -> Result<(ResonanceData, String), EndfRetrievalError> {
        let raw = fs::read(source).map_err(|err| io_at(source, err))?;
        let endf_text = if looks_like_zip(source, &raw) {
            extract_endf_from_zip(&raw)?
        } else {
            String::from_utf8(raw).map_err(|e| {
                EndfRetrievalError::Parse(format!("ENDF file is not valid UTF-8: {e}"))
            })?
        };
        let mut parsed = parse_endf_with_warnings(&endf_text, warn)
            .map_err(|e| EndfRetrievalError::Parse(format!("{}: {e}", source.display())))?;
        parsed.evaluation.source = nereids_core::records::EvaluationSource::Local;
        Ok((parsed, endf_text))
    }

    /// Load a library evaluation and report omitted reaction sections.
    pub fn load_with_warnings(
        &self,
        isotope: &Isotope,
        library: EndfLibrary,
        mat: Option<u32>,
        warn: impl FnMut(String),
    ) -> Result<ResonanceData, EndfRetrievalError> {
        self.with_text(isotope, library, mat, |text| {
            let mut data = verify_isotope(parse_endf_with_warnings(text, warn)?, isotope)?;
            data.evaluation.source = nereids_core::records::EvaluationSource::Library;
            data.evaluation.library = Some(library.name().into());
            Ok(data)
        })
    }

    /// Verify the isotope, install the evaluation in the library cache, and return its path.
    pub fn install_endf_text(
        &self,
        isotope: &Isotope,
        library: EndfLibrary,
        text: &str,
    ) -> Result<PathBuf, EndfRetrievalError> {
        parse_for_isotope(text, isotope)?;
        self.write_cache(isotope, library, text)
    }

    fn write_cache(
        &self,
        isotope: &Isotope,
        library: EndfLibrary,
        text: &str,
    ) -> Result<PathBuf, EndfRetrievalError> {
        let dir = self.cache_dir(library);
        fs::create_dir_all(&dir)?;
        let cache_path = self.cache_file_path(isotope, library);
        let mut file = tempfile::NamedTempFile::new_in(dir)?;
        file.write_all(text.as_bytes())?;
        file.persist(&cache_path).map_err(|e| e.error)?;
        Ok(cache_path)
    }
}

/// Load the selected library evaluation and verify its isotope.
pub fn load_endf(
    isotope: &Isotope,
    library: EndfLibrary,
) -> Result<ResonanceData, EndfRetrievalError> {
    EndfRetriever::new().load_with_warnings(isotope, library, None, |w| eprintln!("Warning: {w}"))
}

/// Load an evaluation with an explicit material number for the IAEA archive lookup.
///
/// Cache keys and NNDC requests identify a ground-state isotope by Z and A. The archive number cannot select an isomer.
pub fn load_endf_with_mat(
    isotope: &Isotope,
    library: EndfLibrary,
    mat: u32,
) -> Result<ResonanceData, EndfRetrievalError> {
    EndfRetriever::new()
        .load_with_warnings(isotope, library, Some(mat), |w| eprintln!("Warning: {w}"))
}

fn parse_for_isotope(text: &str, isotope: &Isotope) -> Result<ResonanceData, EndfRetrievalError> {
    verify_isotope(parse_endf(text)?, isotope)
}

fn verify_isotope(
    data: ResonanceData,
    isotope: &Isotope,
) -> Result<ResonanceData, EndfRetrievalError> {
    if data.isotope != *isotope {
        return Err(EndfRetrievalError::IsotopeMismatch {
            expected: isotope_label(isotope),
            found: isotope_label(&data.isotope),
        });
    }
    Ok(data)
}

impl Default for EndfRetriever {
    fn default() -> Self {
        Self::new()
    }
}

fn table(library: EndfLibrary) -> &'static [(u32, u32, u32)] {
    match library {
        EndfLibrary::Tendl2023 => endf_mat::TENDL_2023_MAT_TABLE,
        EndfLibrary::Cendl3_2 => endf_mat::CENDL_3_2_MAT_TABLE,
        EndfLibrary::EndfB8_0 => endf_mat::ENDF_MAT_TABLE,
        EndfLibrary::EndfB8_1 => endf_mat::ENDFB81,
        EndfLibrary::Jeff3_3 => endf_mat::JEFF33,
        EndfLibrary::Jendl5 => endf_mat::JENDL5,
    }
}

pub fn unavailable(isotope: &Isotope, library: EndfLibrary) -> EndfRetrievalError {
    let others = EndfLibrary::ALL
        .into_iter()
        .filter(|&lib| lib != library && mat_number(isotope, lib).is_some())
        .map(EndfLibrary::name)
        .collect::<Vec<_>>();
    let suggestion = if others.is_empty() {
        " Load a local evaluation or remove the isotope.".to_owned()
    } else {
        format!(" Choose a library that lists it ({}).", others.join(", "))
    };
    EndfRetrievalError::NotInLibrary {
        isotope: isotope_label(isotope),
        library: library.name().to_owned(),
        suggestion,
    }
}

/// Return the ground-state material number in the selected library.
pub fn mat_number(isotope: &Isotope, library: EndfLibrary) -> Option<u32> {
    endf_mat::lookup(table(library), isotope.z(), isotope.a())
}

/// Return mass numbers with a listed evaluation for this element and library.
pub fn known_isotopes_for(z: u32, library: EndfLibrary) -> Vec<u32> {
    endf_mat::masses(table(library), z)
}

/// Check whether the library lists this isotope.
pub fn has_endf_evaluation_for(z: u32, a: u32, library: EndfLibrary) -> bool {
    endf_mat::lookup(table(library), z, a).is_some()
}

/// Errors from ENDF access, decoding, or isotope validation.
#[derive(Debug, thiserror::Error)]
pub enum EndfRetrievalError {
    #[error("Invalid cached evaluation at {path}: {source}")]
    InvalidCache {
        path: PathBuf,
        source: Box<EndfRetrievalError>,
    },
    #[error("ENDF parse error: {0}")]
    Evaluation(#[from] nereids_endf::parser::EndfParseError),
    #[error("Network error: {0}")]
    NetworkError(String),

    #[error("Remote access blocked: HTTP {status} for {url}. {message}")]
    RemoteAccessBlocked {
        status: u16,
        url: String,
        message: String,
    },

    #[error("{isotope} is not available in {library}.{suggestion}")]
    NotInLibrary {
        isotope: String,
        library: String,
        suggestion: String,
    },

    #[error("ENDF file is for {found}, but expected {expected}")]
    IsotopeMismatch { expected: String, found: String },

    #[error("Parse error: {0}")]
    Parse(String),

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

impl EndfRetrievalError {
    /// Identify upstream access or transport failures.
    pub fn is_unavailable(&self) -> bool {
        matches!(
            self,
            Self::RemoteAccessBlocked { .. } | Self::NetworkError(_)
        )
    }

    /// Identify a server response that denies automated retrieval.
    pub fn is_remote_access_blocked(&self) -> bool {
        matches!(self, Self::RemoteAccessBlocked { .. })
    }
}

#[derive(Debug)]
enum DownloadError {
    Http {
        url: String,
        status: reqwest::StatusCode,
        cloudflare_challenge: bool,
    },
    Transport {
        url: String,
        message: String,
    },
}

impl DownloadError {
    fn into_retrieval_error(self, isotope: &Isotope, library: EndfLibrary) -> EndfRetrievalError {
        match self {
            Self::Http {
                status: reqwest::StatusCode::NOT_FOUND,
                cloudflare_challenge: false,
                ..
            } => unavailable(isotope, library),
            other => other.into_retrieval_error_for_url(),
        }
    }

    fn into_retrieval_error_for_url(self) -> EndfRetrievalError {
        match self {
            Self::Http {
                url,
                status,
                cloudflare_challenge,
            } if cloudflare_challenge || is_access_block_status(status) => {
                EndfRetrievalError::RemoteAccessBlocked {
                    status: status.as_u16(),
                    url,
                    message: format!(
                        "{} Choose a library with a cached evaluation or retry later.",
                        if cloudflare_challenge {
                            "Cloudflare requested a browser check."
                        } else {
                            "The server denied automated access."
                        }
                    ),
                }
            }
            Self::Http { url, status, .. } => {
                EndfRetrievalError::NetworkError(format!("HTTP {status} for {url}"))
            }
            Self::Transport { url, message } => {
                EndfRetrievalError::NetworkError(format!("Failed to fetch {url}: {message}"))
            }
        }
    }
}

fn extract_endf_from_zip(zip_bytes: &[u8]) -> Result<String, EndfRetrievalError> {
    let cursor = std::io::Cursor::new(zip_bytes);
    let mut archive = zip::ZipArchive::new(cursor)
        .map_err(|e| EndfRetrievalError::Parse(format!("Invalid ZIP archive: {}", e)))?;

    if archive.is_empty() {
        return Err(EndfRetrievalError::Parse(
            "No ENDF data file found in ZIP archive".to_string(),
        ));
    }

    let mut index = 0;
    for (i, name) in archive.file_names().enumerate() {
        let name = name
            .map_err(|e| EndfRetrievalError::Parse(format!("Invalid ZIP entry name: {e}")))?
            .to_lowercase();
        if name.ends_with(".endf") || name.ends_with(".dat") || name.ends_with(".txt") {
            index = i;
            break;
        }
    }

    let entry_error = |e| EndfRetrievalError::Parse(format!("Failed to read ZIP entry: {e}"));
    let method = archive
        .by_index_data(index)
        .map_err(entry_error)?
        .compression();
    if !matches!(
        method,
        zip::CompressionMethod::Stored | zip::CompressionMethod::Deflated
    ) {
        let id = u16::from(method.into_compression());
        return Err(EndfRetrievalError::Parse(format!(
            "Unsupported ZIP compression method {method} ({id})"
        )));
    }
    let mut file = archive.by_index(index).map_err(entry_error)?;
    let mut contents = String::new();
    file.read_to_string(&mut contents)
        .map_err(|e| EndfRetrievalError::Parse(format!("Failed to read ENDF content: {e}")))?;
    Ok(contents)
}

fn looks_like_zip(source: &Path, raw: &[u8]) -> bool {
    let by_ext = source
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("zip"));
    let by_magic = raw.len() >= 4 && &raw[..4] == b"PK\x03\x04";
    by_ext || by_magic
}

fn build_http_client() -> Result<reqwest::blocking::Client, String> {
    reqwest::blocking::Client::builder()
        .user_agent(ENDF_USER_AGENT)
        .connect_timeout(Duration::from_secs(15))
        .timeout(Duration::from_secs(60))
        .build()
        .map_err(|err| format_error_chain(&err))
}

fn wait_for_iaea_slot() {
    let mut last_request = LAST_IAEA_REQUEST
        .get_or_init(|| Mutex::new(None))
        .lock()
        .expect("IAEA request throttle mutex poisoned");
    if let Some(last) = *last_request {
        let elapsed = last.elapsed();
        if elapsed < IAEA_MIN_REQUEST_INTERVAL {
            std::thread::sleep(IAEA_MIN_REQUEST_INTERVAL - elapsed);
        }
    }
    *last_request = Some(Instant::now());
}

fn nndc_endf_url(isotope: &Isotope, library: EndfLibrary) -> Option<String> {
    let version = match library {
        EndfLibrary::EndfB8_0 => "ENDF-B-VIII.0",
        EndfLibrary::EndfB8_1 => "ENDF-B-VIII.1",
        _ => return None,
    };
    let sym = isotope.element_symbol()?;
    Some(format!(
        "{NNDC_ENDF_BASE_URL}/{version}/n-{z:03}_{sym}_{a:03}.endf",
        z = isotope.z(),
        a = isotope.a()
    ))
}

fn jendl_mirror_url(isotope: &Isotope, mat: u32) -> String {
    const BASE: &str = "https://raw.githubusercontent.com/IAEA-NRDCNetwork/ENDF-PENDF-File/4d1efecd8fa94a174a55a364b182f3aeb4080d4b/JENDL-5/n";
    let sym = isotope.element_symbol().unwrap_or("X");
    format!("{BASE}/n-{sym}{}-{mat:04}.enf.zip", isotope.a())
}

fn is_access_block_status(status: reqwest::StatusCode) -> bool {
    status == reqwest::StatusCode::FORBIDDEN || status == reqwest::StatusCode::TOO_MANY_REQUESTS
}

fn has_cloudflare_challenge(response: &reqwest::blocking::Response) -> bool {
    response
        .headers()
        .get("cf-mitigated")
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| value.eq_ignore_ascii_case("challenge"))
}

fn isotope_label(isotope: &Isotope) -> String {
    format!(
        "{}-{}",
        isotope.element_symbol().unwrap_or("?"),
        isotope.a()
    )
}

fn io_at(path: &Path, error: std::io::Error) -> EndfRetrievalError {
    std::io::Error::new(error.kind(), format!("{}: {error}", path.display())).into()
}

fn format_error_chain(err: &dyn std::error::Error) -> String {
    let mut out = err.to_string();
    let mut cur = err.source();
    while let Some(s) = cur {
        out.push_str(": ");
        out.push_str(&s.to_string());
        cur = s.source();
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn read_local_archive() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/data/endf/parameters");
        let (data, text) = EndfRetriever::read_local(&root.join("Fe-56.zip")).unwrap();
        assert_eq!(data.isotope, Isotope::new(26, 56).unwrap());
        assert_eq!(text, fs::read_to_string(root.join("Fe-56.endf")).unwrap());
        let error = EndfRetriever::read_local(&root.join("bzip2.zip")).unwrap_err();
        assert!(matches!(error, EndfRetrievalError::Parse(message)
            if message == "Unsupported ZIP compression method Bzip2 (12)"));
    }

    #[test]
    fn cached_material_identity_and_io_errors() {
        let cache = tempfile::tempdir().unwrap();
        let retriever = EndfRetriever {
            cache_root: cache.path().to_path_buf(),
        };
        let lib = EndfLibrary::EndfB8_0;
        let fe = Isotope::new(26, 56).unwrap();
        let u = Isotope::new(92, 238).unwrap();
        let source = include_str!("../../../tests/data/endf/parameters/Fe-56.endf");
        let path = retriever.install_endf_text(&fe, lib, source).unwrap();
        assert_eq!(retriever.get(&fe, lib).unwrap(), source);
        assert!(matches!(
            retriever.install_endf_text(&u, lib, source),
            Err(EndfRetrievalError::IsotopeMismatch { .. })
        ));
        let wrong_path = retriever.cache_file_path(&u, lib);
        fs::rename(path, &wrong_path).unwrap();
        let err = retriever.get(&u, lib).unwrap_err();
        assert!(
            matches!(&err, EndfRetrievalError::InvalidCache { path, source }
            if path == &wrong_path && matches!(source.as_ref(), EndfRetrievalError::IsotopeMismatch { .. }))
        );
        fs::create_dir(retriever.cache_file_path(&fe, lib)).unwrap();
        let error = retriever.get(&fe, lib).unwrap_err();
        assert!(matches!(error, EndfRetrievalError::Io(_)));
        assert!(!error.is_unavailable());
        for (status, cloudflare_challenge, blocked) in [
            (200, true, true),
            (403, false, true),
            (503, true, true),
            (503, false, false),
        ] {
            let error = DownloadError::Http {
                url: "evaluation".into(),
                status: reqwest::StatusCode::from_u16(status).unwrap(),
                cloudflare_challenge,
            }
            .into_retrieval_error(&fe, lib);
            assert!(error.is_unavailable());
            assert_eq!(error.is_remote_access_blocked(), blocked);
            assert_eq!(error.to_string().contains("cached"), blocked);
        }
    }

    #[test]
    fn fe56_distribution_names() {
        let fe = Isotope::new(26, 56).unwrap();
        let lib = EndfLibrary::EndfB8_0;
        use EndfLibrary::*;
        let fe60 = Isotope::new(26, 60).unwrap();
        for (library, listed) in [
            (EndfB8_0, false),
            (EndfB8_1, false),
            (Jeff3_3, true),
            (Jendl5, true),
            (Tendl2023, true),
            (Cendl3_2, false),
        ] {
            assert_eq!(mat_number(&fe60, library), listed.then_some(2643));
            assert_eq!(known_isotopes_for(26, library).contains(&60), listed);
            assert_eq!(has_endf_evaluation_for(26, 60, library), listed);
        }
        for (library, table, count) in [
            (EndfB8_1, endf_mat::ENDFB81, 535),
            (Jeff3_3, endf_mat::JEFF33, 545),
            (Jendl5, endf_mat::JENDL5, 725),
        ] {
            assert_eq!(table.len(), count);
            for &(z, a, mat) in table {
                let isotope = Isotope::new(z, a).unwrap();
                assert_eq!(mat_number(&isotope, library), Some(mat));
            }
        }
        assert!(!has_endf_evaluation_for(73, 180, Jeff3_3));
        assert!(has_endf_evaluation_for(4, 10, Jendl5));
        assert!(!has_endf_evaluation_for(4, 10, EndfB8_1));
        let url = nndc_endf_url(&fe, lib).unwrap();
        assert_eq!(url.rsplit('/').next(), Some("n-026_Fe_056.endf"));
        let h = Isotope::new(1, 1).unwrap();
        assert!(jendl_mirror_url(&h, 125).ends_with("/JENDL-5/n/n-H1-0125.enf.zip"));
        assert_eq!(
            lib.zip_filename(&fe, mat_number(&fe, lib).unwrap()),
            "n_2631_26-Fe-56.zip"
        );
    }
}
