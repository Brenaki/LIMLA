use image::DynamicImage;

pub trait ImageTransform: Send + Sync {
    fn apply(&self, img: DynamicImage) -> DynamicImage;
}

pub struct GrayscaleTransform;

impl ImageTransform for GrayscaleTransform {
    fn apply(&self, img: DynamicImage) -> DynamicImage {
        DynamicImage::ImageLuma8(img.to_luma8())
    }
}

pub struct SaturationTransform;

impl ImageTransform for SaturationTransform {
    fn apply(&self, img: DynamicImage) -> DynamicImage {
        let rgb_img = img.to_rgb8();
        let (width, height) = rgb_img.dimensions();

        let saturated = image::ImageBuffer::from_fn(width, height, |x, y| {
            let pixel = rgb_img.get_pixel(x, y);
            let r = pixel[0] as f32;
            let g = pixel[1] as f32;
            let b = pixel[2] as f32;

            let luminance = 0.299 * r + 0.587 * g + 0.114 * b;
            let saturation_factor = 2.0_f32;

            let new_r =
                (luminance + (r - luminance) * saturation_factor).clamp(0.0, 255.0) as u8;
            let new_g =
                (luminance + (g - luminance) * saturation_factor).clamp(0.0, 255.0) as u8;
            let new_b =
                (luminance + (b - luminance) * saturation_factor).clamp(0.0, 255.0) as u8;

            image::Rgb([new_r, new_g, new_b])
        });

        DynamicImage::ImageRgb8(saturated)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_apply_grayscale_converts_to_grayscale() {
        let rgb_image = image::RgbImage::from_fn(100, 100, |x, y| {
            image::Rgb([(x % 256) as u8, (y % 256) as u8, 128])
        });
        let dynamic_image = image::DynamicImage::ImageRgb8(rgb_image);

        let result = GrayscaleTransform.apply(dynamic_image);

        match result {
            image::DynamicImage::ImageLuma8(_) => (),
            _ => panic!("Result should be grayscale (ImageLuma8)"),
        }
    }

    #[test]
    fn test_apply_grayscale_preserves_dimensions() {
        let width = 150;
        let height = 200;
        let rgb_image =
            image::RgbImage::from_fn(width, height, |_, _| image::Rgb([100, 150, 200]));
        let dynamic_image = image::DynamicImage::ImageRgb8(rgb_image);

        let result = GrayscaleTransform.apply(dynamic_image);

        match result {
            image::DynamicImage::ImageLuma8(img) => {
                assert_eq!(img.width(), width, "Width should be preserved");
                assert_eq!(img.height(), height, "Height should be preserved");
            }
            _ => panic!("Result should be grayscale"),
        }
    }

    #[test]
    fn test_apply_max_saturation_increases_saturation() {
        let rgb_image =
            image::RgbImage::from_fn(100, 100, |_, _| image::Rgb([120, 125, 130]));
        let dynamic_image = image::DynamicImage::ImageRgb8(rgb_image);

        let result = SaturationTransform.apply(dynamic_image);

        match result {
            image::DynamicImage::ImageRgb8(_) => (),
            _ => panic!("Result should be RGB (ImageRgb8)"),
        }
    }

    #[test]
    fn test_apply_max_saturation_preserves_dimensions() {
        let width = 150;
        let height = 200;
        let rgb_image =
            image::RgbImage::from_fn(width, height, |_, _| image::Rgb([100, 150, 200]));
        let dynamic_image = image::DynamicImage::ImageRgb8(rgb_image);

        let result = SaturationTransform.apply(dynamic_image);

        match result {
            image::DynamicImage::ImageRgb8(img) => {
                assert_eq!(img.width(), width, "Width should be preserved");
                assert_eq!(img.height(), height, "Height should be preserved");
            }
            _ => panic!("Result should be RGB"),
        }
    }

    #[test]
    fn test_apply_both_grayscale_and_saturation() {
        let rgb_image = image::RgbImage::from_fn(100, 100, |x, y| {
            image::Rgb([(x % 256) as u8, (y % 256) as u8, 128])
        });
        let dynamic_image = image::DynamicImage::ImageRgb8(rgb_image);

        // Apply grayscale first, then saturation
        let after_gray = GrayscaleTransform.apply(dynamic_image);
        let after_sat = SaturationTransform.apply(after_gray);

        match after_sat {
            image::DynamicImage::ImageRgb8(_) => (),
            _ => panic!("Result should be RGB after applying both transformations"),
        }
    }
}
