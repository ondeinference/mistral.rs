//! Hugging Face Hub access for the fork, on hf-hub 0.4.3.
//!
//! Upstream moved to hf-hub 1.x (#2536). The fork stays on 0.4.3 because 1.x
//! - restarts an interrupted download from zero (huggingface/hf-hub#170);
//! - keeps Xet data in memory for a long time before writing it, so progress read from disk stays at 0;
//! - verifies TLS through rustls-platform-verifier, which panics on Android without JNI setup.
//!
//! Everything version-specific is in this file. The rest of the crate uses upstream's code as is.

use std::path::{Path, PathBuf};

use hf_hub::{
    api::{
        sync::{Api, ApiBuilder, ApiError},
        tokio::{
            ApiBuilder as AsyncApiBuilder, ApiError as AsyncApiError, ApiRepo as AsyncApiRepo,
        },
        RepoInfo,
    },
    Repo, RepoType,
};

use super::{is_hf_hub_offline, resolve_hf_cache, snapshot_path};
use crate::{pipeline::TokenSource, utils::tokens::get_token};

const DEFAULT_ENDPOINT: &str = "https://huggingface.co";

#[derive(Debug, thiserror::Error)]
pub enum HubError {
    /// Not in the local cache, and `HF_HUB_OFFLINE` forbids fetching it.
    #[error("File not found in local cache: {path}")]
    LocalEntryNotFound { path: String },
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Sync(#[from] ApiError),
    #[error(transparent)]
    Async(#[from] AsyncApiError),
}

impl HubError {
    pub(crate) fn status_code(&self) -> Option<u16> {
        fn sync_status(err: &ApiError) -> Option<u16> {
            match err {
                // ureq is not a direct dependency, and its message is "<url>: status code <code>".
                ApiError::RequestError(err) => {
                    let message = err.to_string();
                    let (_, code) = message.rsplit_once("status code ")?;
                    code.trim().parse().ok()
                }
                ApiError::TooManyRetries(inner) => sync_status(inner),
                _ => None,
            }
        }
        fn async_status(err: &AsyncApiError) -> Option<u16> {
            match err {
                AsyncApiError::RequestError(err) => err.status().map(|status| status.as_u16()),
                AsyncApiError::TooManyRetries(inner) => async_status(inner),
                _ => None,
            }
        }
        match self {
            Self::Sync(err) => sync_status(err),
            Self::Async(err) => async_status(err),
            Self::LocalEntryNotFound { .. } | Self::Io(_) => None,
        }
    }
}

#[derive(Clone)]
pub struct HubClient {
    inner: Api,
    cache: PathBuf,
}

#[derive(Clone)]
pub struct HubRepo {
    inner: Api,
    repo: Repo,
    cache: PathBuf,
}

pub(crate) struct AsyncHubRepo {
    inner: AsyncApiRepo,
    repo: Repo,
    cache: PathBuf,
}

pub(crate) fn env_flag(name: &str) -> bool {
    std::env::var(name).is_ok_and(|value| {
        matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        )
    })
}

fn endpoint() -> String {
    std::env::var("HF_ENDPOINT").unwrap_or_else(|_| DEFAULT_ENDPOINT.to_string())
}

fn model_repo(model_id: impl Into<String>, revision: impl Into<String>) -> Repo {
    Repo::with_revision(model_id.into(), RepoType::Model, revision.into())
}

/// `Some` when the lookup ends at the cache: the file is there, or the process is offline.
fn cached_file(repo: &Repo, cache: &Path, file: &str) -> Option<Result<PathBuf, HubError>> {
    let path = match snapshot_path(Path::new(&repo.url()), repo.revision(), cache) {
        Ok(snapshot) => snapshot.join(file),
        Err(err) => return Some(Err(err.into())),
    };
    if path.is_file() {
        return Some(Ok(path));
    }
    is_hf_hub_offline().then(|| {
        Err(HubError::LocalEntryNotFound {
            path: file.to_string(),
        })
    })
}

fn cached_files(repo: &Repo, cache: &Path) -> Result<Vec<String>, HubError> {
    Ok(super::offline_snapshot_files_at(
        Path::new(&repo.url()),
        repo.revision(),
        cache,
    )?)
}

fn file_names(info: RepoInfo) -> Vec<String> {
    info.siblings
        .into_iter()
        .map(|file| file.rfilename)
        .collect()
}

impl HubClient {
    pub(super) fn new(
        token_source: &TokenSource,
        progress: bool,
        cache: Option<PathBuf>,
    ) -> anyhow::Result<Self> {
        let cache = resolve_hf_cache(cache);
        // `with_token` always runs: without it hf-hub would use the saved login even for `TokenSource::None`.
        let inner = ApiBuilder::from_cache(hf_hub::Cache::new(cache.clone()))
            .with_endpoint(endpoint())
            .with_token(get_token(token_source)?)
            .with_progress(progress)
            .build()?;
        Ok(Self { inner, cache })
    }

    pub fn repo(&self, model_id: impl Into<String>, revision: impl Into<String>) -> HubRepo {
        HubRepo {
            inner: self.inner.clone(),
            repo: model_repo(model_id, revision),
            cache: self.cache.clone(),
        }
    }
}

impl HubRepo {
    pub fn get(&self, file: &str) -> Result<PathBuf, HubError> {
        if let Some(cached) = cached_file(&self.repo, &self.cache, file) {
            return cached;
        }
        Ok(self.inner.repo(self.repo.clone()).download(file)?)
    }

    pub fn files(&self) -> Result<Vec<String>, HubError> {
        if is_hf_hub_offline() {
            return cached_files(&self.repo, &self.cache);
        }
        Ok(file_names(self.inner.repo(self.repo.clone()).info()?))
    }
}

impl AsyncHubRepo {
    pub(super) fn new(
        token_source: &TokenSource,
        cache: Option<PathBuf>,
        model_id: &str,
        revision: &str,
    ) -> anyhow::Result<Self> {
        let cache = resolve_hf_cache(cache);
        let repo = model_repo(model_id, revision);
        let api = AsyncApiBuilder::from_cache(hf_hub::Cache::new(cache.clone()))
            .with_endpoint(endpoint())
            .with_token(get_token(token_source)?)
            .with_progress(false)
            .build()?;
        Ok(Self {
            inner: api.repo(repo.clone()),
            repo,
            cache,
        })
    }

    pub(super) async fn get(&self, file: &str) -> Result<PathBuf, HubError> {
        if let Some(cached) = cached_file(&self.repo, &self.cache, file) {
            return cached;
        }
        Ok(self.inner.download(file).await?)
    }

    pub(super) async fn files(&self) -> Result<Vec<String>, HubError> {
        if is_hf_hub_offline() {
            return cached_files(&self.repo, &self.cache);
        }
        Ok(file_names(self.inner.info().await?))
    }
}

#[cfg(test)]
mod tests;
