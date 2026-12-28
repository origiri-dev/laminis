use thiserror::Error;

#[derive(Error, Debug)]
pub enum ProjectError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("ZIP archive error: {0}")]
    Zip(#[from] zip::result::ZipError),

    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("Image encoding/decoding error: {0}")]
    Image(#[from] image::ImageError),

    #[error("PSD error: {0}")]
    Psd(#[from] laminis_psd::PsdError),

    #[error("Invalid OpenRaster format: {0}")]
    InvalidOra(String),

    #[error("Invalid Laminis project format: {0}")]
    InvalidProject(String),
}

pub type Result<T> = std::result::Result<T, ProjectError>;
