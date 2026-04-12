use image::DynamicImage;
use rayon::prelude::*;
use std::fs;
use std::path::Path;

use crate::config::CompressionContext;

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
    split: &str,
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

    ctx.quality_levels.par_iter().try_for_each(
        |&quality| -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
            let out_dir = format!("{}/q{}/{}/{}", ctx.output, quality, split, class);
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
    use std::fs;
    use std::path::Path;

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
}
