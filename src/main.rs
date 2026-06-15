/*
* author: Victor Cerqueira
* start: 09-04-2025
* last-update: 12-04-2026
*/

mod cli;
mod config;
mod image;
mod manifest;
mod training;

use clap::Parser;
use indicatif::ProgressBar;

use cli::{Args, CnnCommand};
use config::{CompressionContext, SplitConfig, parse_quality_levels};
use image::collector::collect_images_by_class;
use image::processor::process_class;
use image::transform::{GrayscaleTransform, SaturationTransform};
use manifest::builder::{ManifestBuilder, build_quality_manifest};
use manifest::writer::write_manifest;
use training::train_cnn;

fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let args = Args::parse();

    let split_config = if args.train + args.val + args.test == 1.0 {
        SplitConfig {
            train: args.train,
            val: args.val,
            test: args.test,
        }
    } else {
        SplitConfig::default()
    };

    println!(
        "Split configuration: train={:.0}%, val={:.0}%, test={:.0}%",
        split_config.train * 100.0,
        split_config.val * 100.0,
        split_config.test * 100.0
    );

    let quality_selection = parse_quality_levels(&args.quality)?;
    println!("Quality selection: {:?}", quality_selection);

    let images_by_class = collect_images_by_class(&args.path)?;

    if images_by_class.is_empty() {
        eprintln!("No images found in {}", args.path);
        std::process::exit(1);
    }

    println!("Found {} classes", images_by_class.len());
    for (class, images) in &images_by_class {
        println!(" - {}: {} images", class, images.len());
    }

    let total_images = images_by_class.values().map(|v| v.len()).sum::<usize>();
    let bar = ProgressBar::new((total_images * quality_selection.len()) as u64);

    let mut transforms: Vec<Box<dyn image::transform::ImageTransform + Send + Sync>> = Vec::new();
    if args.grayscale {
        transforms.push(Box::new(GrayscaleTransform));
    }
    if args.saturation {
        transforms.push(Box::new(SaturationTransform));
    }

    let ctx = CompressionContext {
        output: &args.output,
        include_original: quality_selection.include_original,
        quality_levels: &quality_selection.jpeg_levels,
        bar: &bar,
        transforms,
    };

    for (class_name, images) in &images_by_class {
        process_class(images, class_name, &ctx)?;
    }

    bar.finish_with_message("Compression complete!");

    // Build manifest with N independent random splits and write to output dir
    let manifest = ManifestBuilder::new(&images_by_class, &split_config, args.runs).build();
    let manifest_qualities = build_quality_manifest(&quality_selection);
    let manifest_path = std::path::Path::new(&args.output).join("manifest.vls");
    write_manifest(&manifest, &manifest_qualities, &manifest_path)?;
    println!("Manifest written to: {}", manifest_path.display());

    if let Some(CnnCommand::Run(cnn_args)) = args.cnn {
        train_cnn(&args.output, &quality_selection.jpeg_levels, &cnn_args)?;
    }

    Ok(())
}
