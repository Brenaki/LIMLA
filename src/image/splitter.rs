use rand::rng;
use rand::seq::SliceRandom;
use rayon::prelude::*;
use std::path::PathBuf;

use crate::config::{CompressionContext, SplitConfig};
use crate::image::compressor::compress_image;

pub fn split_and_compress_class(
    class_name: &str,
    mut images: Vec<PathBuf>,
    config: &SplitConfig,
    ctx: &CompressionContext,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let mut rng = rng();
    images.as_mut_slice().shuffle(&mut rng);

    let total = images.len();
    let train_count = (total as f32 * config.train) as usize;
    let val_count = (total as f32 * config.val) as usize;

    let train_imgs = &images[0..train_count];
    let val_imgs = &images[train_count..train_count + val_count];
    let test_imgs = &images[train_count + val_count..];

    process_split(train_imgs, "train", class_name, ctx)?;
    process_split(val_imgs, "val", class_name, ctx)?;
    process_split(test_imgs, "test", class_name, ctx)?;

    Ok(())
}

pub fn process_split(
    images: &[PathBuf],
    split: &str,
    class: &str,
    ctx: &CompressionContext,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    images.par_iter().try_for_each(|img_path| {
        compress_image(img_path, split, class, ctx)?;
        Ok::<(), Box<dyn std::error::Error + Send + Sync>>(())
    })?;

    Ok(())
}
