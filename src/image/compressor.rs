use image::DynamicImage;
use rayon::prelude::*;
use std::fs;
use std::path::Path;

use crate::config::CompressionContext;

pub fn save_original(
    img: &DynamicImage,
    output_path: &Path,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    img.save_with_format(output_path, image::ImageFormat::Png)?;
    Ok(())
}

pub fn compress_jpeg(
    img: &DynamicImage,
    output_path: &str,
    quality: u8,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    use std::fs::File;
    use std::io::BufWriter;

    let file = File::create(output_path)?;
    let mut writer = BufWriter::new(file);
    let mut encoder = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut writer, quality);
    encoder.encode_image(img)?;

    Ok(())
}

pub fn compress_image(
    img_path: &Path,
    class: &str,
    ctx: &CompressionContext,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let mut img = image::open(img_path)?;

    for transform in &ctx.transforms {
        img = transform.apply(img);
    }

    let file_name = img_path
        .file_stem()
        .ok_or("Invalid file name")?
        .to_string_lossy()
        .to_string();

    if ctx.include_original {
        let out_dir = Path::new(ctx.output).join("original").join(class);
        fs::create_dir_all(&out_dir)?;

        let output_path = out_dir.join(format!("{}.png", file_name));
        save_original(&img, &output_path)?;
        ctx.bar.inc(1);
    }

    ctx.quality_levels.par_iter().try_for_each(
        |&quality| -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
            let out_dir = format!("{}/q{}/{}", ctx.output, quality, class);
            fs::create_dir_all(&out_dir)?;

            let output_path = format!("{}/{}.jpg", out_dir, file_name);
            compress_jpeg(&img, &output_path, quality)?;

            ctx.bar.inc(1);

            Ok(())
        },
    )?;

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::CompressionContext;
    use crate::image::transform::ImageTransform;
    use image::GenericImageView;
    use indicatif::ProgressBar;
    use std::fs;
    use std::path::Path;
    use tempfile::tempdir;

    struct ResizeTransform;

    impl ImageTransform for ResizeTransform {
        fn apply(&self, img: DynamicImage) -> DynamicImage {
            img.resize_exact(8, 6, image::imageops::FilterType::Nearest)
        }
    }

    #[test]
    fn test_compress_jpeg() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        let test_image = image::RgbImage::from_fn(100, 100, |_, _| image::Rgb([255, 0, 0]));
        let dynamic_image = image::DynamicImage::ImageRgb8(test_image);
        let output_path = "test_compressed.jpg";

        let result = compress_jpeg(&dynamic_image, output_path, 50);
        assert!(result.is_ok(), "Compression should succeed");
        assert!(
            Path::new(output_path).exists(),
            "Output file should be created"
        );

        let metadata = fs::metadata(output_path)?;
        assert!(metadata.len() > 0, "Compressed file should not be empty");

        fs::remove_file(output_path)?;
        Ok(())
    }

    #[test]
    fn test_compress_jpeg_different_qualities(
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        let test_image =
            image::RgbImage::from_fn(200, 200, |x, y| image::Rgb([x as u8, y as u8, 128]));
        let dynamic_image = image::DynamicImage::ImageRgb8(test_image);

        let qualities = vec![10, 50, 90];
        let mut file_sizes = Vec::new();

        for (i, quality) in qualities.iter().enumerate() {
            let output_path = format!("test_compressed_{}.jpg", i);
            let result = compress_jpeg(&dynamic_image, &output_path, *quality);
            assert!(
                result.is_ok(),
                "Compression with quality {} should succeed",
                quality
            );

            let metadata = fs::metadata(&output_path)?;
            file_sizes.push(metadata.len());
            fs::remove_file(output_path)?;
        }

        assert!(
            file_sizes[0] < file_sizes[1],
            "Quality 10 should produce smaller file than quality 50"
        );
        assert!(
            file_sizes[1] < file_sizes[2],
            "Quality 50 should produce smaller file than quality 90"
        );

        Ok(())
    }

    #[test]
    fn test_compress_jpeg_invalid_path() {
        let test_image = image::RgbImage::from_fn(50, 50, |_, _| image::Rgb([255, 255, 255]));
        let dynamic_image = image::DynamicImage::ImageRgb8(test_image);

        let result = compress_jpeg(&dynamic_image, "/nonexistent/path/test.jpg", 50);
        assert!(result.is_err(), "Compression with invalid path should fail");
    }

    #[test]
    fn test_original_reuses_transform_and_is_saved_losslessly(
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        let tmp = tempdir()?;
        let input_path = tmp.path().join("sample.jpg");
        let source =
            image::RgbImage::from_fn(16, 12, |x, y| image::Rgb([x as u8, y as u8, (x + y) as u8]));
        source.save(&input_path)?;

        let output = tmp.path().join("compressed");
        let output_string = output.to_string_lossy().to_string();
        let bar = ProgressBar::hidden();
        let quality_levels = [10];
        let ctx = CompressionContext {
            output: &output_string,
            include_original: true,
            quality_levels: &quality_levels,
            bar: &bar,
            transforms: vec![Box::new(ResizeTransform)],
        };

        compress_image(&input_path, "class-a", &ctx)?;

        let original_path = output.join("original/class-a/sample.png");
        let jpeg_path = output.join("q10/class-a/sample.jpg");
        let original = image::open(&original_path)?;
        let jpeg = image::open(&jpeg_path)?;

        assert_eq!(original.dimensions(), (8, 6));
        assert_eq!(jpeg.dimensions(), (8, 6));
        assert_eq!(
            original_path.extension().and_then(|ext| ext.to_str()),
            Some("png")
        );

        Ok(())
    }
}
