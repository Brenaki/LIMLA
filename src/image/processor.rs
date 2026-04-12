use rayon::prelude::*;
use std::path::PathBuf;

use crate::config::CompressionContext;
use crate::image::compressor::compress_image;

/// Compresses all images in a class to the flat output structure.
/// Split assignment is handled separately by the manifest builder.
pub fn process_class(
    images: &[PathBuf],
    class: &str,
    ctx: &CompressionContext,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    images.par_iter().try_for_each(|img_path| {
        compress_image(img_path, class, ctx)?;
        Ok::<(), Box<dyn std::error::Error + Send + Sync>>(())
    })?;

    Ok(())
}
