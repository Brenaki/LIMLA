use indicatif::ProgressBar;

use crate::image::transform::ImageTransform;

pub struct SplitConfig {
    pub train: f32,
    pub val: f32,
    pub test: f32,
}

impl Default for SplitConfig {
    fn default() -> Self {
        SplitConfig {
            train: 0.8,
            val: 0.1,
            test: 0.1,
        }
    }
}

pub fn parse_quality_levels(
    quality_str: &str,
) -> Result<Vec<u8>, Box<dyn std::error::Error + Send + Sync>> {
    quality_str
        .split(',')
        .map(|s| {
            s.trim()
                .parse::<u8>()
                .map_err(|e| format!("Invalid quality level '{}': {}", s, e).into())
        })
        .collect()
}

/// Bundles all parameters needed during compression, replacing the long parameter lists
/// that previously appeared on `compress_image_to_split` and `process_split`.
pub struct CompressionContext<'a> {
    pub output: &'a str,
    pub quality_levels: &'a [u8],
    pub bar: &'a ProgressBar,
    pub transforms: Vec<Box<dyn ImageTransform + Send + Sync>>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_split_config_default() {
        let config = SplitConfig::default();
        assert_eq!(config.train, 0.8);
        assert_eq!(config.val, 0.1);
        assert_eq!(config.test, 0.1);
    }
}
